from __future__ import annotations

"""
第二阶段从原始语音直接预测入口 / Stage 2 raw-audio inference entrypoint.

流程 / Pipeline:
1. 读取并重采样语音 / load and resample audio
2. 固定时长切分 / split into segments
3. ASR 逐片段转写 / transcribe each segment
4. 抽取四路 ACD-SSRNet 特征 / extract four ACD-SSRNet feature streams
5. 输出整通电话风险概率 / output call-level suicide-risk probability
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from acd_ssrnet import SegmentFeatureDataset, pad_collate_fn
from acd_ssrnet.engine import load_model_from_checkpoint
from acd_ssrnet.feature_extraction import (
    FeatureBuildConfig,
    MultimodalFeatureBuilder,
    load_cognitive_tsv,
)
from acd_ssrnet.utils import require_existing_path, to_device

DATA_LAYOUT_HINT = "See ../data/README.md for the expected public-repository data layout."
PRETRAINED_MODEL_HINT = "See ../pretrained_model/README.md for the expected local pretrained-model layout."
STAGE1_MODEL_HINT = "Train Stage 1 first or see ACD_SSRNet_Code/cd_roberta/README.md for the expected output layout."
STAGE2_OUTPUT_HINT = "Train the Stage 2 model first or see real_outputs/README.md for the expected checkpoint layout."


def parse_args() -> argparse.Namespace:
    """解析命令行参数 / Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Stage 2 prediction directly from one raw audio file / 对单条原始语音执行第二阶段预测。")
    parser.add_argument("--checkpoint", type=str, required=True, help="ACD-SSRNet checkpoint.")
    parser.add_argument("--audio", type=str, required=True, help="Input WAV/FLAC/MP3 file.")
    parser.add_argument("--pretrained-root", type=str, default="../pretrained_model", help="Root of pretrained models.")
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
    parser.add_argument("--cognitive-train", type=str, default="../data/renzhiwaiqu/cognitive_distortion_train.tsv", help="Stage 1 cognitive-distortion training TSV reused by Stage 2 / 第二阶段复用的第一阶段认知歪曲训练 TSV。")
    parser.add_argument("--cognitive-val", type=str, default="../data/renzhiwaiqu/cognitive_distortion_val.tsv", help="Stage 1 cognitive-distortion validation TSV reused by Stage 2 / 第二阶段复用的第一阶段认知歪曲验证 TSV。")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--segment-seconds", type=float, default=30.0)
    parser.add_argument("--max-segments", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-features", type=str, default=None, help="Optional path to save generated .npz features.")
    parser.add_argument("--save-segments", type=str, default=None, help="Optional path to save ASR segment JSON.")
    parser.add_argument("--print-segments", action="store_true", help="Print all segment-level details to stdout.")
    return parser.parse_args()


def resolve_from_script(path: str | Path | None) -> Path | None:
    """解析相对脚本路径 / Resolve path relative to this script."""
    if path is None:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(__file__).resolve().parent / p).resolve()


def resolve_device(name: str) -> torch.device:
    """解析运行设备 / Resolve runtime device."""
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_cognitive_examples(train_path: Path | None, val_path: Path | None) -> list[Any]:
    """读取认知歪曲 TSV / Load cognitive-distortion TSV files."""
    examples: list[Any] = []
    for path in (train_path, val_path):
        if path and path.exists():
            examples.extend(load_cognitive_tsv(path))
    return examples


def write_json(path: str | Path, payload: Any) -> None:
    """写 JSON / Write JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def build_segments_payload(audio_path: Path, features: dict[str, Any], model_features: dict[str, np.ndarray]) -> dict[str, Any]:
    """
    构造单音频片段审计 JSON / Build segment-audit JSON for one audio file.

    中文：保存原始分割、ASR 文本、大模型修正前后说话人、最终进入模型的来电者片段。
    English: Save raw diarization, ASR text, speakers before/after LLM
    verification, and final caller segments used by the model.
    """
    model_segments = [dict(item) for item in features.get("model_segments", [])]
    emotion_labels = np.asarray(model_features.get("emotion_labels", []), dtype=np.int64)
    cd_labels = np.asarray(model_features.get("cd_labels", []), dtype=np.int64)
    for i, item in enumerate(model_segments):
        if i < len(emotion_labels):
            item["emotion_label"] = int(emotion_labels[i])
        if i < len(cd_labels):
            item["cd_label"] = int(cd_labels[i])
    return {
        "audio": str(audio_path),
        "asr_source": str(features.get("asr_source", "")),
        "segmentation_report": features.get("segmentation_report", {}),
        "raw_segments": features.get("raw_segments", []),
        "corrected_segments": features.get("corrected_segments", []),
        "model_segments": model_segments,
        # 中文：兼容旧版字段名 / English: Backward-compatible field name.
        "segments": model_segments,
    }


def main() -> None:
    """主入口 / Main entrypoint."""
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint_path = require_existing_path(args.checkpoint, "Stage 2 checkpoint", STAGE2_OUTPUT_HINT)
    pretrained_root = require_existing_path(resolve_from_script(args.pretrained_root), "pretrained model root", PRETRAINED_MODEL_HINT)
    asr_model_dir = require_existing_path(resolve_from_script(args.asr_model_dir), "ASR model directory", PRETRAINED_MODEL_HINT)
    qwen_caller_model_dir = resolve_from_script(args.qwen_caller_model_dir)
    diarization_model_dir = resolve_from_script(args.diarization_model_dir)
    cd_roberta_dir = resolve_from_script(args.cd_roberta_dir)
    cognitive_train = resolve_from_script(args.cognitive_train)
    cognitive_val = resolve_from_script(args.cognitive_val)
    audio_path = require_existing_path(Path(args.audio).resolve(), "input audio", DATA_LAYOUT_HINT)

    require_existing_path(pretrained_root / "wavlm-large", "wavlm-large directory", PRETRAINED_MODEL_HINT)
    require_existing_path(pretrained_root / "roberta-large", "roberta-large directory", PRETRAINED_MODEL_HINT)
    require_existing_path(pretrained_root / "emotion2vec_plus_large", "emotion2vec_plus_large directory", PRETRAINED_MODEL_HINT)

    if cd_roberta_dir is None:
        raise ValueError("Stage 2 raw-audio inference requires the Stage 1 CD-RoBERTa directory. Provide --cd-roberta-dir.")
    cd_roberta_dir = require_existing_path(cd_roberta_dir, "Stage 1 CD-RoBERTa directory", STAGE1_MODEL_HINT)
    if not args.disable_diarization:
        diarization_model_dir = require_existing_path(diarization_model_dir, "speaker diarization model directory", PRETRAINED_MODEL_HINT)
    if not args.caller_speaker:
        qwen_caller_model_dir = require_existing_path(qwen_caller_model_dir, "Qwen caller selection model directory", PRETRAINED_MODEL_HINT)

    cfg = FeatureBuildConfig(
        wavlm_dir=pretrained_root / "wavlm-large" if pretrained_root else None,
        roberta_dir=pretrained_root / "roberta-large" if pretrained_root else None,
        emotion2vec_dir=pretrained_root / "emotion2vec_plus_large" if pretrained_root else None,
        asr_model_dir=asr_model_dir,
        diarization_model_dir=diarization_model_dir,
        cd_roberta_dir=cd_roberta_dir,
        caller_speaker=args.caller_speaker,
        qwen_caller_model_dir=qwen_caller_model_dir,
        disable_diarization=bool(args.disable_diarization),
        sample_rate=int(args.sample_rate),
        segment_seconds=float(args.segment_seconds),
        max_segments=int(args.max_segments),
        force_fallback=False,
        strict=True,
        device=str(device),
    )
    cognitive_examples = load_cognitive_examples(cognitive_train, cognitive_val)
    if not cognitive_examples:
        print("[Stage 2] WARNING: no cognitive-distortion TSV examples were loaded. Make sure ../data/renzhiwaiqu is prepared as documented in data/README.md.")
    builder = MultimodalFeatureBuilder(cfg, cognitive_examples=cognitive_examples)
    features = builder.build_from_audio(audio_path)

    model_features = {
        key: features[key]
        for key in ("speech_general", "text_general", "emotion", "cognitive", "emotion_labels", "cd_labels")
    }
    segment_payload = build_segments_payload(audio_path, features, model_features)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        npz_path = tmpdir_path / "sample.npz"
        manifest_path = tmpdir_path / "manifest.jsonl"
        np.savez_compressed(npz_path, **model_features)
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": audio_path.stem, "subject_id": audio_path.stem, "label": 0, "npz_path": npz_path.name}) + "\n")

        dataset = SegmentFeatureDataset(manifest_path=manifest_path, max_segments=int(args.max_segments))
        loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=pad_collate_fn)
        batch = to_device(next(iter(loader)), device)

        model = load_model_from_checkpoint(str(checkpoint_path), device)
        with torch.no_grad():
            out = model(
                batch["speech_general"],
                batch["text_general"],
                batch["emotion"],
                batch["cognitive"],
                batch["emotion_labels"],
                batch["cd_labels"],
                batch["mask"],
                labels=None,
            )

    prob = float(out["probs"].squeeze().detach().cpu())
    result = {
        "stage": "stage2_raw_audio_inference",
        "audio": str(audio_path),
        "probability": prob,
        "prediction": int(prob >= float(args.threshold)),
        "threshold": float(args.threshold),
        "num_segments": int(model_features["speech_general"].shape[0]),
        "asr_source": str(features.get("asr_source", "")),
        "segmentation_report": features.get("segmentation_report", {}),
        "backend_report": builder.backend_report(),
        "raw_segments": segment_payload["raw_segments"],
        "corrected_segments": segment_payload["corrected_segments"],
        "model_segments": segment_payload["model_segments"],
        "segments": segment_payload["segments"],
    }

    if args.save_features:
        save_path = Path(args.save_features).resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **model_features)
    if args.save_segments:
        write_json(Path(args.save_segments).resolve(), result)

    printable = result if args.print_segments else {k: v for k, v in result.items() if k != "segments"}
    if not args.print_segments:
        printable["segments_preview"] = result["segments"][:5]
        printable["segments_omitted"] = max(0, len(result["segments"]) - 5)
    text = json.dumps(printable, ensure_ascii=False, indent=2)
    try:
        print(text)
    except UnicodeEncodeError:
        safe_text = json.dumps(printable, ensure_ascii=True, indent=2)
        sys.stdout.write(safe_text + "\n")


if __name__ == "__main__":
    main()
