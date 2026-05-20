from __future__ import annotations

"""
第二阶段真实数据集构建入口 / Stage 2 real-data ACD-SSRNet dataset builder.

该脚本属于第二阶段，用于把真实长语音、第一阶段产出的 CD-RoBERTa 以及其他本地预训练模型整合为训练脚本可直接读取的格式：

Input:
- data/huilongguan_zisha/*/*.wav           长热线语音 / long hotline recordings
- data/merged_cleaned_data.csv             长语音级标签 / call-level labels
- data/renzhiwaiqu/*.tsv                   认知歪曲文本数据 / cognitive-distortion text data
- pretrained_model/wavlm-large             WavLM 通用语音特征 / general speech model
- pretrained_model/roberta-large           RoBERTa 通用文本特征 / general text model
- pretrained_model/emotion2vec_plus_large  Emotion2Vec 情感特征 / affective model

Output:
- real_dataset/manifest.jsonl
- real_dataset/samples/*.npz
- real_dataset/samples/*.segments.json
- real_dataset/build_report.json

注意 / Important:
`huilongguan_zisha` 目录中的 `segment.csv` 是外部片段文件，本项目正式流程会忽略它们，
只递归读取真实音频文件。标签来自 `merged_cleaned_data.csv` 的 `工单号` 与
`有自杀行为` 列，其中 `工单号` 对应音频父目录名，`有自杀行为` 映射为二分类标签。

The `segment.csv` files inside `huilongguan_zisha` are ignored by the formal
pipeline; only real audio files are collected recursively. Labels are read from
`merged_cleaned_data.csv`: `工单号` is matched to the audio parent directory and
`有自杀行为` is mapped to the binary target.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from acd_ssrnet.feature_extraction import (
    FeatureBuildConfig,
    MultimodalFeatureBuilder,
    collect_audio_files,
    load_cognitive_tsv,
    make_relative,
    read_table_records,
)
from acd_ssrnet.utils import require_existing_path

SAVED_FEATURE_KEYS = ("speech_general", "text_general", "emotion", "cognitive", "emotion_labels", "cd_labels")
DATA_LAYOUT_HINT = "See ../data/README.md for the expected public-repository data layout."
PRETRAINED_MODEL_HINT = "See ../pretrained_model/README.md for the expected local pretrained-model layout."
STAGE1_MODEL_HINT = "Train Stage 1 first or place its outputs under ACD_SSRNet_Code/cd_roberta/ as documented in cd_roberta/README.md."


def parse_args() -> argparse.Namespace:
    """解析命令行参数 / Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Build the Stage 2 real-data ACD-SSRNet dataset from audio and TSV files / 构建第二阶段真实数据特征数据集。")
    parser.add_argument("--audio-dir", type=str, default="../data/huilongguan_zisha", help="Directory containing hotline WAV files.")
    parser.add_argument("--metadata", type=str, default="../data/merged_cleaned_data.csv", help="CSV/TSV/JSONL with real call-level labels.")
    parser.add_argument("--cognitive-train", type=str, default="../data/renzhiwaiqu/cognitive_distortion_train.tsv", help="Stage 1 cognitive-distortion training TSV reused by Stage 2 / 第二阶段复用的第一阶段认知歪曲训练 TSV。")
    parser.add_argument("--cognitive-val", type=str, default="../data/renzhiwaiqu/cognitive_distortion_val.tsv", help="Stage 1 cognitive-distortion validation TSV reused by Stage 2 / 第二阶段复用的第一阶段认知歪曲验证 TSV。")
    parser.add_argument("--pretrained-root", type=str, default="../pretrained_model", help="Root directory of pretrained models.")
    parser.add_argument("--asr-model-dir", type=str, default="../pretrained_model/SenseVoiceSmall", help="Local ASR model directory.")
    parser.add_argument("--qwen-caller-model-dir", type=str, default="../pretrained_model/Qwen3-0___6B", help="Local Qwen3 model directory for caller speaker selection.")
    parser.add_argument(
        "--diarization-model-dir",
        type=str,
        default="../pretrained_model/speaker-diarization-community-1",
        help="Local speaker diarization model directory.",
    )
    parser.add_argument("--caller-speaker", type=str, default=None, help="Optional manual diarization speaker id. If omitted, local Qwen3 selects the caller after ASR.")
    parser.add_argument("--disable-diarization", action="store_true", help="Use fixed-window segmentation instead of diarization.")
    parser.add_argument("--cd-roberta-dir", type=str, default=None, help="Stage 1 CD-RoBERTa directory required by Stage 2 / 第二阶段依赖的第一阶段 CD-RoBERTa 目录。")
    parser.add_argument("--out-dir", type=str, default="real_dataset", help="Output dataset directory.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Target audio sampling rate.")
    parser.add_argument("--segment-seconds", type=float, default=30.0, help="Segment length in seconds.")
    parser.add_argument("--hop-seconds", type=float, default=None, help="Optional hop length in seconds.")
    parser.add_argument("--max-segments", type=int, default=256, help="Maximum segments per call.")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda for feature extraction.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing sample outputs under --out-dir when both .npz and .segments.json exist / 若样本输出已存在则跳过并继续构建剩余样本。")
    parser.add_argument("--dry-run", action="store_true", help="Validate metadata/audio matching without loading models or writing features.")
    return parser.parse_args()


def resolve_from_script(path: str | Path) -> Path:
    """
    解析脚本相对路径 / Resolve a path relative to this script.

    默认参数使用 ../data 和 ../pretrained_model，因为脚本位于 ACD_SSRNet_Code。
    Defaults use ../data and ../pretrained_model because this script lives in
    ACD_SSRNet_Code.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(__file__).resolve().parent / p).resolve()


def load_cognitive_examples(train_path: Path, val_path: Path) -> list[Any]:
    """读取认知歪曲训练/验证 TSV / Load cognitive train/validation TSV files."""
    examples: list[Any] = []
    for path in (train_path, val_path):
        if path.exists():
            examples.extend(load_cognitive_tsv(path))
    return examples


def first_non_empty(row: dict[str, str], names: list[str]) -> str:
    """
    按别名顺序取第一个非空字段 / Return the first non-empty value by aliases.

    中文数据表和通用英文 metadata 使用不同列名。统一通过该函数读取，避免把
    列名判断散落到主流程。

    Chinese label files and generic English metadata use different column names.
    This helper keeps alias handling in one place.
    """
    for name in names:
        value = str(row.get(name, "")).strip()
        if value:
            return value
    return ""


def parse_optional_float(value: str) -> float | None:
    """解析可选浮点数 / Parse an optional float value."""
    value = str(value).strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_binary_label(value: str, metadata_path: Path, row_number: int) -> int:
    """
    解析二分类标签 / Parse a binary label.

    `merged_cleaned_data.csv` 中 `有自杀行为` 以 0.0/1.0 保存；这里显式转换为
    0/1，避免训练阶段收到浮点字符串。

    `有自杀行为` in `merged_cleaned_data.csv` is stored as 0.0/1.0; it is
    explicitly converted to 0/1 for training.
    """
    if not str(value).strip():
        raise ValueError(f"{metadata_path}: row {row_number} is missing label/有自杀行为.")
    try:
        label = int(float(value))
    except ValueError as exc:
        raise ValueError(f"{metadata_path}: row {row_number} has invalid label value {value!r}.") from exc
    if label not in {0, 1}:
        raise ValueError(f"{metadata_path}: row {row_number} label must be 0 or 1, got {value!r}.")
    return label


def find_audio_by_order_id(audio_root: Path, order_id: str, metadata_path: Path, row_number: int) -> Path:
    """
    根据工单号定位唯一音频 / Locate the unique audio file by work-order ID.

    当前真实数据组织为 `huilongguan_zisha/<工单号>/*.wav`。目录内的 `segment.csv`
    明确忽略，只允许真实音频文件参与构建。

    The current real dataset is organized as `huilongguan_zisha/<order_id>/*.wav`.
    `segment.csv` files are deliberately ignored; only audio files are eligible.
    """
    order_dir = audio_root / order_id
    if not order_dir.exists():
        raise FileNotFoundError(f"{metadata_path}: row {row_number} order_id {order_id!r} has no audio directory: {order_dir}")
    matches = collect_audio_files(order_dir)
    if not matches:
        raise FileNotFoundError(f"{metadata_path}: row {row_number} order_id {order_id!r} has no audio file under {order_dir}")
    if len(matches) > 1:
        listed = ", ".join(str(p) for p in matches[:5])
        raise ValueError(
            f"{metadata_path}: row {row_number} order_id {order_id!r} maps to {len(matches)} audio files. "
            f"Please provide an explicit audio_path. First files: {listed}"
        )
    return matches[0].resolve()


def normalize_metadata_records(metadata_path: Path, audio_root: Path) -> list[dict[str, Any]]:
    """
    标准化元数据字段 / Normalize metadata records.

    支持字段别名：
    - 工单号/order_id/work_order_id/id/sample_id/call_id
    - audio_path/wav_path/path
    - transcript/text/asr_text
    - label/有自杀行为
    - subject_id
    - 性别/年龄/危险得分

    Supported field aliases:
    - 工单号/order_id/work_order_id/id/sample_id/call_id
    - audio_path/wav_path/path
    - transcript/text/asr_text
    - label/有自杀行为
    - subject_id
    - 性别/年龄/危险得分
    """
    rows = read_table_records(metadata_path)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        row_number = idx + 1
        order_id = first_non_empty(row, ["工单号", "order_id", "work_order_id", "case_id", "case_no"])
        audio_value = first_non_empty(row, ["audio_path", "wav_path", "path", "file"])
        if audio_value:
            audio_path = Path(audio_value)
            if not audio_path.is_absolute():
                candidate = (metadata_path.parent / audio_path).resolve()
                audio_path = candidate if candidate.exists() else (audio_root / audio_path).resolve()
        elif order_id:
            audio_path = find_audio_by_order_id(audio_root, order_id, metadata_path, row_number)
        else:
            raise ValueError(f"{metadata_path}: row {row_number} is missing audio_path/wav_path/path or 工单号/order_id.")

        sample_id = first_non_empty(row, ["id", "sample_id", "call_id"]) or order_id or audio_path.parent.name
        transcript = first_non_empty(row, ["transcript", "text", "asr_text"])
        label_value = first_non_empty(row, ["label", "有自杀行为", "suicide_label", "target"])
        label = parse_binary_label(label_value, metadata_path, row_number)
        subject_id = first_non_empty(row, ["subject_id", "speaker_id", "person_id"]) or order_id or sample_id
        gender = parse_optional_float(first_non_empty(row, ["性别", "gender", "sex"]))
        age = parse_optional_float(first_non_empty(row, ["年龄", "age"]))
        risk_score = parse_optional_float(first_non_empty(row, ["危险得分", "risk_score", "risk"]))
        records.append(
            {
                "id": str(sample_id),
                "order_id": str(order_id or audio_path.parent.name),
                "subject_id": str(subject_id),
                "label": label,
                "audio_path": str(audio_path),
                "transcript": transcript,
                "gender": gender,
                "age": age,
                "risk_score": risk_score,
            }
        )
    return records


def write_json(path: Path, payload: Any) -> None:
    """写 JSON / Write JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    """读 JSON / Read JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_safe_sample_id(sample_id: Any) -> str:
    """生成稳定文件名 / Build a stable file-friendly sample id."""
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(sample_id))


def build_segments_payload(record: dict[str, Any], audio_path: Path, features: dict[str, Any]) -> dict[str, Any]:
    """
    构造片段审计 JSON / Build the segment-audit JSON payload.

    中文：该文件保存完整上游处理痕迹，包括原始分割时间戳、ASR 文本、大模型修正前后
    说话人、最终来电者片段，以及进入模型的 emotion/cognitive 标签。

    English: The file stores the full upstream trace: raw diarization timestamps,
    ASR text, speaker IDs before/after LLM verification, final caller segments,
    and emotion/cognitive labels used by the model.
    """
    model_segments = [dict(item) for item in features.get("model_segments", [])]
    emotion_labels = np.asarray(features.get("emotion_labels", []), dtype=np.int64)
    cd_labels = np.asarray(features.get("cd_labels", []), dtype=np.int64)
    for i, item in enumerate(model_segments):
        if i < len(emotion_labels):
            item["emotion_label"] = int(emotion_labels[i])
        if i < len(cd_labels):
            item["cd_label"] = int(cd_labels[i])
    return {
        "id": str(record["id"]),
        "order_id": str(record.get("order_id", record["id"])),
        "subject_id": str(record.get("subject_id", record["id"])),
        "label": int(record["label"]),
        "audio_path": str(audio_path),
        "asr_source": str(features.get("asr_source", "")),
        "segmentation_report": features.get("segmentation_report", {}),
        "raw_segments": features.get("raw_segments", []),
        "corrected_segments": features.get("corrected_segments", []),
        "model_segments": model_segments,
        # 中文：保留旧字段名，兼容可解释性脚本和已有读取逻辑。
        # English: Keep the legacy key for interpretability scripts and older readers.
        "segments": model_segments,
    }


def build_manifest_record(
    record: dict[str, Any],
    audio_path: Path,
    sample_path: Path,
    transcript_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """构造 manifest 记录 / Build one manifest record."""
    manifest_record = {
        "id": str(record["id"]),
        "order_id": str(record.get("order_id", record["id"])),
        "subject_id": str(record.get("subject_id", record["id"])),
        "label": int(record["label"]),
        "npz_path": make_relative(sample_path, out_dir),
        "segments_path": make_relative(transcript_path, out_dir),
        "source_audio": str(audio_path),
    }
    for key in ("gender", "age", "risk_score"):
        if record.get(key) is not None:
            manifest_record[key] = record[key]
    return manifest_record


def build_sample_report(
    record: dict[str, Any],
    audio_path: Path,
    speech_general: np.ndarray,
    text_general: np.ndarray,
    emotion_labels: np.ndarray,
    cd_labels: np.ndarray,
    segment_payload: dict[str, Any],
    action: str,
) -> dict[str, Any]:
    """构造每条样本的构建报告 / Build a per-sample report entry."""
    speech_general = np.asarray(speech_general)
    text_general = np.asarray(text_general)
    emotion_labels = np.asarray(emotion_labels, dtype=np.int64)
    cd_labels = np.asarray(cd_labels, dtype=np.int64)
    model_segments = segment_payload.get("model_segments") or segment_payload.get("segments") or []
    if not isinstance(model_segments, list):
        model_segments = []
    segment_texts = [str(item.get("text", "")) for item in model_segments if isinstance(item, dict)]
    return {
        "id": str(record["id"]),
        "order_id": str(record.get("order_id", record["id"])),
        "audio_path": str(audio_path),
        "num_segments": int(speech_general.shape[0]) if speech_general.ndim >= 1 else 0,
        "speech_dim": int(speech_general.shape[1]) if speech_general.ndim >= 2 else 0,
        "text_dim": int(text_general.shape[1]) if text_general.ndim >= 2 else 0,
        "label": int(record["label"]),
        "has_transcript": bool(str(record.get("transcript", "")).strip()),
        "asr_source": str(segment_payload.get("asr_source", "")),
        "segmentation": segment_payload.get("segmentation_report", {}),
        "non_empty_asr_segments": int(sum(bool(text.strip()) for text in segment_texts)),
        "emotion_label_counts": {str(k): int(v) for k, v in zip(*np.unique(emotion_labels, return_counts=True))},
        "cd_positive_segments": int(cd_labels.sum()),
        "build_action": action,
    }


def try_resume_sample(
    record: dict[str, Any],
    audio_path: Path,
    sample_path: Path,
    transcript_path: Path,
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """
    尝试复用已有样本输出 / Try to reuse existing sample outputs.

    只有当 `.npz` 和 `.segments.json` 都存在且结构可读时，才视为可恢复；否则返回
    None 让主流程重新构建该样本。
    """
    if not sample_path.exists() or not transcript_path.exists():
        return None
    try:
        with np.load(sample_path, allow_pickle=False) as saved:
            missing_keys = [key for key in SAVED_FEATURE_KEYS if key not in saved]
            if missing_keys:
                raise KeyError(f"missing keys: {missing_keys}")
            speech_general = np.asarray(saved["speech_general"])
            text_general = np.asarray(saved["text_general"])
            emotion_labels = np.asarray(saved["emotion_labels"], dtype=np.int64)
            cd_labels = np.asarray(saved["cd_labels"], dtype=np.int64)
        segment_payload = read_json(transcript_path)
        if not isinstance(segment_payload, dict):
            raise ValueError("segments payload must be a JSON object")
    except Exception as exc:
        print(f"[Stage 2][resume] existing outputs for {audio_path.name} are invalid ({exc}); rebuilding.")
        return None
    return (
        build_manifest_record(record, audio_path, sample_path, transcript_path, out_dir),
        build_sample_report(
            record=record,
            audio_path=audio_path,
            speech_general=speech_general,
            text_general=text_general,
            emotion_labels=emotion_labels,
            cd_labels=cd_labels,
            segment_payload=segment_payload,
            action="reused",
        ),
    )


def main() -> None:
    """主入口 / Main entrypoint."""
    args = parse_args()
    audio_dir = resolve_from_script(args.audio_dir)
    out_dir = resolve_from_script(args.out_dir)
    samples_dir = out_dir / "samples"
    pretrained_root = resolve_from_script(args.pretrained_root)
    cognitive_train = resolve_from_script(args.cognitive_train)
    cognitive_val = resolve_from_script(args.cognitive_val)
    metadata_path = resolve_from_script(args.metadata)
    asr_model_dir = resolve_from_script(args.asr_model_dir) if args.asr_model_dir else None
    qwen_caller_model_dir = resolve_from_script(args.qwen_caller_model_dir) if args.qwen_caller_model_dir else None
    diarization_model_dir = resolve_from_script(args.diarization_model_dir) if args.diarization_model_dir else None
    cd_roberta_dir = resolve_from_script(args.cd_roberta_dir) if args.cd_roberta_dir else None

    audio_dir = require_existing_path(audio_dir, "Stage 2 audio directory", DATA_LAYOUT_HINT)
    metadata_path = require_existing_path(metadata_path, "Stage 2 metadata file", DATA_LAYOUT_HINT)
    pretrained_root = require_existing_path(pretrained_root, "pretrained model root", PRETRAINED_MODEL_HINT)
    require_existing_path(pretrained_root / "wavlm-large", "wavlm-large directory", PRETRAINED_MODEL_HINT)
    require_existing_path(pretrained_root / "roberta-large", "roberta-large directory", PRETRAINED_MODEL_HINT)
    require_existing_path(pretrained_root / "emotion2vec_plus_large", "emotion2vec_plus_large directory", PRETRAINED_MODEL_HINT)
    if asr_model_dir is None:
        raise ValueError("Stage 2 feature building requires --asr-model-dir.")
    asr_model_dir = require_existing_path(asr_model_dir, "ASR model directory", PRETRAINED_MODEL_HINT)
    if not args.disable_diarization:
        if diarization_model_dir is None:
            raise ValueError("Stage 2 feature building requires --diarization-model-dir unless --disable-diarization is used.")
        diarization_model_dir = require_existing_path(diarization_model_dir, "speaker diarization model directory", PRETRAINED_MODEL_HINT)
    if not args.caller_speaker:
        if qwen_caller_model_dir is None:
            raise ValueError("Stage 2 feature building requires --qwen-caller-model-dir when --caller-speaker is not provided.")
        qwen_caller_model_dir = require_existing_path(qwen_caller_model_dir, "Qwen caller selection model directory", PRETRAINED_MODEL_HINT)

    records = normalize_metadata_records(metadata_path, audio_dir)

    if not records:
        raise ValueError(f"No audio records found under {audio_dir}.")

    labels = [int(r["label"]) for r in records]
    audio_paths = [Path(r["audio_path"]).resolve() for r in records]
    missing_audio = [str(path) for path in audio_paths if not path.exists()]
    if missing_audio:
        raise FileNotFoundError(f"Missing audio files, first one: {missing_audio[0]}")
    matching_summary = {
        "audio_dir": str(audio_dir),
        "metadata": str(metadata_path) if metadata_path else "",
        "num_records": len(records),
        "num_audio_files_under_audio_dir": len(collect_audio_files(audio_dir)),
        "label_counts": {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
        "uses_order_id_matching": bool(records and records[0].get("order_id")),
        "ignored_non_audio_files": "segment.csv and other non-audio files are ignored by collect_audio_files.",
    }
    if args.dry_run:
        print(json.dumps(matching_summary, ensure_ascii=False, indent=2))
        print("Dry run finished: metadata/audio matching is valid; no model was loaded and no feature file was written.")
        return

    if cd_roberta_dir is None:
        raise ValueError("Stage 2 feature building requires the Stage 1 CD-RoBERTa directory. Provide --cd-roberta-dir.")
    cd_roberta_dir = require_existing_path(cd_roberta_dir, "Stage 1 CD-RoBERTa directory", STAGE1_MODEL_HINT)

    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        print("[Stage 2] resume mode enabled: existing .npz + .segments.json pairs will be reused when valid.")

    cognitive_examples = load_cognitive_examples(cognitive_train, cognitive_val)
    if not cognitive_examples:
        print("[Stage 2] WARNING: no cognitive-distortion TSV examples were loaded. The build can still run, but make sure ../data/renzhiwaiqu is prepared as documented in data/README.md.")
    builder: MultimodalFeatureBuilder | None = None
    backend_report: dict[str, Any] = {}

    def get_builder() -> MultimodalFeatureBuilder:
        nonlocal builder, backend_report
        if builder is None:
            cfg = FeatureBuildConfig(
                wavlm_dir=pretrained_root / "wavlm-large",
                roberta_dir=pretrained_root / "roberta-large",
                emotion2vec_dir=pretrained_root / "emotion2vec_plus_large",
                asr_model_dir=asr_model_dir,
                diarization_model_dir=diarization_model_dir,
                cd_roberta_dir=cd_roberta_dir,
                caller_speaker=args.caller_speaker,
                qwen_caller_model_dir=qwen_caller_model_dir,
                disable_diarization=bool(args.disable_diarization),
                sample_rate=int(args.sample_rate),
                segment_seconds=float(args.segment_seconds),
                hop_seconds=args.hop_seconds,
                max_segments=int(args.max_segments),
                force_fallback=False,
                strict=True,
                device=str(args.device),
            )
            builder = MultimodalFeatureBuilder(cfg, cognitive_examples=cognitive_examples)
            backend_report = dict(builder.backend_report())
            backend_report["builder_initialized"] = True
        return builder

    manifest_records: list[dict[str, Any]] = []
    sample_reports: list[dict[str, Any]] = []
    num_reused_samples = 0
    num_built_samples = 0
    for idx, record in enumerate(records, start=1):
        audio_path = Path(record["audio_path"]).resolve()
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

        safe_id = make_safe_sample_id(record["id"])
        sample_name = f"{safe_id}.npz"
        sample_path = samples_dir / sample_name
        transcript_name = f"{safe_id}.segments.json"
        transcript_path = samples_dir / transcript_name

        resumed = try_resume_sample(record, audio_path, sample_path, transcript_path, out_dir) if args.resume else None
        if resumed is not None:
            print(f"[Stage 2][{idx}/{len(records)}] reusing existing features for {audio_path.name}")
            manifest_record, sample_report = resumed
            manifest_records.append(manifest_record)
            sample_reports.append(sample_report)
            num_reused_samples += 1
            continue

        print(f"[Stage 2][{idx}/{len(records)}] building features for {audio_path.name}")
        features = get_builder().build_from_audio(audio_path, transcript=str(record.get("transcript", "")))

        model_features = {key: features[key] for key in SAVED_FEATURE_KEYS}
        np.savez_compressed(sample_path, **model_features)

        segment_payload = build_segments_payload(record, audio_path, features)
        write_json(transcript_path, segment_payload)

        manifest_records.append(build_manifest_record(record, audio_path, sample_path, transcript_path, out_dir))
        sample_reports.append(
            build_sample_report(
                record=record,
                audio_path=audio_path,
                speech_general=features["speech_general"],
                text_general=features["text_general"],
                emotion_labels=features["emotion_labels"],
                cd_labels=features["cd_labels"],
                segment_payload=segment_payload,
                action="built",
            )
        )
        num_built_samples += 1

    if builder is None:
        backend_report = {
            "builder_initialized": False,
            "resume_only": bool(args.resume),
            "note": "All samples were reused from existing outputs; feature backends were not initialized.",
        }

    manifest_path = out_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for record in manifest_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = {
        "stage": "stage2_real_feature_building",
        "dataset_dir": str(out_dir),
        "manifest": str(manifest_path),
        "num_samples": len(manifest_records),
        "resume_enabled": bool(args.resume),
        "num_reused_samples": int(num_reused_samples),
        "num_built_samples": int(num_built_samples),
        "label_counts": {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
        "matching_summary": matching_summary,
        "backend_report": backend_report,
        "cognitive_tsv_examples": len(cognitive_examples),
        "warning": (
            "This dataset contains only one class; do not use it for formal evaluation."
            if len(set(labels)) < 2
            else ""
        ),
        "samples": sample_reports,
    }
    write_json(out_dir / "build_report.json", report)

    print(f"Wrote manifest: {manifest_path}")
    print(f"Wrote report: {out_dir / 'build_report.json'}")
    if report["warning"]:
        print(f"WARNING: {report['warning']}")


if __name__ == "__main__":
    main()
