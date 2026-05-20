from __future__ import annotations

"""Detailed efficiency analysis for feature extraction, Stage 1, and Stage 2."""

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from acd_ssrnet import ACDSSRNet, SegmentFeatureDataset, build_folds, infer_feature_dims, load_manifest, pad_collate_fn
from acd_ssrnet.engine import load_model_from_checkpoint, make_autocast_context
from acd_ssrnet.feature_extraction import (
    CognitiveDistortionExtractor,
    EmotionFeatureExtractor,
    FeatureBuildConfig,
    MultimodalFeatureBuilder,
    TextFeatureExtractor,
    WavLMFeatureExtractor,
    load_audio_mono,
    load_cognitive_tsv,
)
from acd_ssrnet.utils import to_device
from train import make_loader as build_stage2_loader
from train_cd_roberta import build_loader as build_stage1_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze feature-model parameters, feature extraction timing, Stage 1 training time, and Stage 2 efficiency.")
    parser.add_argument("--stage1-dir", type=str, default="cd_roberta")
    parser.add_argument("--stage2-checkpoint", type=str, default="real_outputs/fold_00/best_model.pt")
    parser.add_argument("--stage2-manifest", type=str, default="real_dataset/manifest.jsonl")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--run-all", action="store_true", help="Run the formal efficiency analysis for four feature models, Stage 1 training time, and Stage 2 efficiency.")
    parser.add_argument("--measure-feature-extraction", action="store_true")
    parser.add_argument("--measure-stage1-train-batches", action="store_true")
    parser.add_argument("--measure-stage2-train-batches", action="store_true")
    parser.add_argument("--measure-stage1-inference", action="store_true")
    parser.add_argument("--measure-stage2-inference", action="store_true")
    parser.add_argument("--measure-end-to-end", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage1-text", type=str, default=None)
    parser.add_argument("--stage1-tsv", type=str, default=None)
    parser.add_argument("--audio", type=str, default=None)
    parser.add_argument("--pretrained-root", type=str, default="../pretrained_model")
    parser.add_argument("--asr-model-dir", type=str, default="../pretrained_model/SenseVoiceSmall")
    parser.add_argument("--qwen-caller-model-dir", type=str, default="../pretrained_model/Qwen3-0___6B")
    parser.add_argument("--diarization-model-dir", type=str, default="../pretrained_model/speaker-diarization-community-1")
    parser.add_argument("--cognitive-train", type=str, default="../data/renzhiwaiqu/cognitive_distortion_train.tsv")
    parser.add_argument("--cognitive-val", type=str, default="../data/renzhiwaiqu/cognitive_distortion_val.tsv")
    parser.add_argument("--caller-speaker", type=str, default=None)
    parser.add_argument("--disable-diarization", action="store_true")
    parser.add_argument("--segment-seconds", type=float, default=30.0)
    parser.add_argument("--max-segments", type=int, default=256)
    parser.add_argument("--num-warmup", type=int, default=5)
    parser.add_argument("--num-runs", type=int, default=20)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--feature-sample-index", type=int, default=None)
    parser.add_argument("--max-feature-samples", type=int, default=1)
    parser.add_argument("--stage1-inference-split", type=str, choices=("train", "val", "test"), default="test")
    parser.add_argument("--stage2-inference-split", type=str, choices=("train", "val"), default="val")
    parser.add_argument("--max-stage1-train-batches", type=int, default=0)
    parser.add_argument("--max-stage2-train-batches", type=int, default=0)
    parser.add_argument("--max-stage1-inference-samples", type=int, default=0)
    parser.add_argument("--max-stage2-inference-samples", type=int, default=0)
    parser.add_argument("--save-dir", type=str, default="efficiency_reports")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--markdown", type=str, default=None)
    return parser.parse_args()


def resolve_from_script(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(__file__).resolve().parent / p).resolve()


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def count_parameters(module: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "frozen": int(total - trainable)}


def estimate_storage_from_params(param_count: int) -> dict[str, float]:
    return {
        "fp32_mib": float(param_count * 4 / 1024.0 / 1024.0),
        "fp16_mib": float(param_count * 2 / 1024.0 / 1024.0),
        "int8_mib": float(param_count / 1024.0 / 1024.0),
    }


def summarize_named_children(module: torch.nn.Module) -> list[dict[str, Any]]:
    total = max(1, sum(p.numel() for p in module.parameters()))
    rows: list[dict[str, Any]] = []
    for name, child in module.named_children():
        params = sum(p.numel() for p in child.parameters())
        rows.append({"name": name, "params": int(params), "share_percent": float(params / total * 100.0)})
    rows.sort(key=lambda item: item["params"], reverse=True)
    return rows


def file_size_info(path: Path) -> dict[str, Any]:
    size_bytes = path.stat().st_size
    return {"path": str(path), "bytes": int(size_bytes), "size_mib": float(size_bytes / 1024.0 / 1024.0)}


def parse_log_time(line: str | None) -> datetime | None:
    if not line:
        return None
    prefix = line.split("|", 1)[0].strip()
    try:
        return datetime.strptime(prefix, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        print("CUDA requested but not available. Falling back to CPU.")
    return torch.device("cpu")


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_iterations(num_warmup: int, num_runs: int, fn: Callable[[], None], device: torch.device) -> list[float]:
    synchronize_if_needed(device)
    for _ in range(max(0, num_warmup)):
        fn()
    synchronize_if_needed(device)
    latencies_ms: list[float] = []
    for _ in range(max(1, num_runs)):
        synchronize_if_needed(device)
        start = time.perf_counter()
        fn()
        synchronize_if_needed(device)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    return latencies_ms


def summarize_latency(latencies_ms: list[float], device: torch.device, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    if not latencies_ms:
        payload: dict[str, Any] = {
            "device": str(device),
            "num_runs": 0,
            "mean_latency_ms": None,
            "median_latency_ms": None,
            "std_latency_ms": None,
            "throughput_samples_per_sec": None,
        }
        if extra:
            payload.update(extra)
        return payload
    mean_ms = float(statistics.mean(latencies_ms))
    payload = {
        "device": str(device),
        "num_runs": int(len(latencies_ms)),
        "mean_latency_ms": mean_ms,
        "median_latency_ms": float(statistics.median(latencies_ms)),
        "std_latency_ms": float(statistics.pstdev(latencies_ms)) if len(latencies_ms) > 1 else 0.0,
        "throughput_samples_per_sec": float(1000.0 / mean_ms) if mean_ms > 0 else None,
    }
    if extra:
        payload.update(extra)
    return payload


def summarize_distribution(values: list[float], prefix: str) -> dict[str, Any]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        f"num_{prefix}": int(arr.size),
        f"mean_{prefix}_ms": float(arr.mean()),
        f"median_{prefix}_ms": float(np.median(arr)),
        f"std_{prefix}_ms": float(arr.std()),
        f"min_{prefix}_ms": float(arr.min()),
        f"max_{prefix}_ms": float(arr.max()),
        f"p95_{prefix}_ms": float(np.percentile(arr, 95.0)),
    }


def limit_items(items: list[Any], max_items: int) -> list[Any]:
    if int(max_items) <= 0:
        return list(items)
    return list(items[: int(max_items)])


def load_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    return load_manifest(manifest_path)


def load_stage1_resolved_config(stage1_dir: Path) -> dict[str, Any]:
    cfg_path = stage1_dir / "resolved_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Stage 1 resolved config not found: {cfg_path}")
    return load_json(cfg_path)


def load_stage1_split_examples(stage1_dir: Path, split: str) -> tuple[list[Any], dict[str, Any]]:
    cfg = load_stage1_resolved_config(stage1_dir)
    data_cfg = cfg.get("data", {})
    split_key = {"train": "train_tsv", "val": "val_tsv", "test": "test_tsv"}[split]
    raw_path = data_cfg.get(split_key)
    if split == "test" and not raw_path:
        raw_path = data_cfg.get("val_tsv")
    if not raw_path:
        raise ValueError(f"No Stage 1 split path configured for split={split}.")
    split_path = resolve_from_script(raw_path)
    if split_path is None or not split_path.exists():
        raise FileNotFoundError(f"Stage 1 split path does not exist: {split_path}")
    examples = load_cognitive_tsv(split_path)
    return examples, {"split": split, "tsv_path": str(split_path)}


def load_stage2_resolved_config(stage2_checkpoint: Path) -> dict[str, Any]:
    cfg_path = stage2_checkpoint.parent.parent / "resolved_config.json"
    if cfg_path.exists():
        return load_json(cfg_path)
    ckpt = torch.load(stage2_checkpoint, map_location="cpu")
    cfg = ckpt.get("config")
    if isinstance(cfg, dict):
        return cfg
    raise FileNotFoundError(f"Stage 2 resolved config not found near {stage2_checkpoint}")


def infer_stage2_fold_index(stage2_checkpoint: Path) -> int:
    parent_name = stage2_checkpoint.parent.name
    if parent_name.startswith("fold_"):
        try:
            return int(parent_name.split("_", 1)[1])
        except ValueError:
            return 0
    return 0


def load_stage2_split_records(manifest_path: Path, stage2_checkpoint: Path, split: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = load_stage2_resolved_config(stage2_checkpoint)
    records = load_manifest(manifest_path)
    num_folds = int(cfg.get("training", {}).get("num_folds", 1))
    seed = int(cfg.get("seed", 42))
    folds = build_folds(records, num_folds=num_folds, seed=seed)
    fold_index = infer_stage2_fold_index(stage2_checkpoint)
    if fold_index >= len(folds):
        raise IndexError(f"Stage 2 fold index {fold_index} out of range for {len(folds)} folds.")
    train_idx, val_idx = folds[fold_index]
    selected_idx = train_idx if split == "train" else val_idx
    selected_records = [records[int(i)] for i in selected_idx]
    return selected_records, {"split": split, "fold_index": fold_index, "num_folds": len(folds), "manifest_size": len(records)}


def build_stage2_model(checkpoint_path: Path, manifest_path: Path) -> ACDSSRNet:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = dict(ckpt["model_config"])
    dims = infer_feature_dims(manifest_path)
    model_cfg["speech_dim"] = dims["speech_dim"]
    model_cfg["text_dim"] = dims["text_dim"]
    model = ACDSSRNet(**model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def build_stage2_batch_from_features(features: dict[str, np.ndarray], device: torch.device) -> dict[str, Any]:
    speech = torch.from_numpy(np.asarray(features["speech_general"], dtype=np.float32)).unsqueeze(0)
    text = torch.from_numpy(np.asarray(features["text_general"], dtype=np.float32)).unsqueeze(0)
    emotion = torch.from_numpy(np.asarray(features["emotion"], dtype=np.float32)).unsqueeze(0)
    cognitive = torch.from_numpy(np.asarray(features["cognitive"], dtype=np.float32)).unsqueeze(0)
    emotion_labels = torch.from_numpy(np.asarray(features["emotion_labels"], dtype=np.int64)).unsqueeze(0)
    cd_labels = torch.from_numpy(np.asarray(features["cd_labels"], dtype=np.int64)).unsqueeze(0)
    mask = torch.ones((1, speech.shape[1]), dtype=torch.bool)
    return {
        "speech_general": speech.to(device),
        "text_general": text.to(device),
        "emotion": emotion.to(device),
        "cognitive": cognitive.to(device),
        "emotion_labels": emotion_labels.to(device),
        "cd_labels": cd_labels.to(device),
        "mask": mask.to(device),
    }


def pick_audio_for_end_to_end(audio_arg: str | None, manifest_path: Path, sample_index: int) -> Path:
    if audio_arg:
        path = resolve_from_script(audio_arg)
        if path is None or not path.exists():
            raise FileNotFoundError(f"Audio path does not exist: {path}")
        return path
    records = load_manifest_records(manifest_path)
    if sample_index < 0 or sample_index >= len(records):
        raise IndexError(f"sample_index out of range: {sample_index}, manifest size={len(records)}")
    source_audio = records[sample_index].get("source_audio")
    if not source_audio:
        raise ValueError(f"Manifest record {sample_index} does not contain source_audio.")
    path = Path(source_audio).resolve()
    if not path.exists():
        raise FileNotFoundError(f"source_audio does not exist: {path}")
    return path


def load_cognitive_examples_for_e2e(train_path: Path | None, val_path: Path | None) -> list[Any]:
    examples: list[Any] = []
    for path in (train_path, val_path):
        if path and path.exists():
            examples.extend(load_cognitive_tsv(path))
    return examples


def build_feature_extractors(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    pretrained_root = resolve_from_script(args.pretrained_root)
    stage1_dir = resolve_from_script(args.stage1_dir)
    cognitive_train = resolve_from_script(args.cognitive_train)
    cognitive_val = resolve_from_script(args.cognitive_val)
    examples = load_cognitive_examples_for_e2e(cognitive_train, cognitive_val)
    speech_extractor = WavLMFeatureExtractor(
        (pretrained_root / "wavlm-large") if pretrained_root else None,
        device=str(device),
        force_fallback=False,
    )
    text_extractor = TextFeatureExtractor(
        (pretrained_root / "roberta-large") if pretrained_root else None,
        device=str(device),
        force_fallback=False,
    )
    emotion_extractor = EmotionFeatureExtractor(
        (pretrained_root / "emotion2vec_plus_large") if pretrained_root else None,
        device=str(device),
        fallback_dim=speech_extractor.output_dim,
        force_fallback=False,
    )
    cognitive_extractor = CognitiveDistortionExtractor(
        stage1_dir,
        base_text_extractor=text_extractor,
        cognitive_examples=examples,
        device=str(device),
        force_fallback=False,
    )
    return {
        "speech": speech_extractor,
        "text": text_extractor,
        "emotion": emotion_extractor,
        "cognitive": cognitive_extractor,
    }


def resolve_parameter_module(model_like: Any) -> tuple[Any | None, str | None]:
    if torch is None or model_like is None:
        return None, None
    if isinstance(model_like, torch.nn.Module):
        return model_like, "self"
    for attr in ("model", "module", "encoder", "predictor", "llm"):
        submodule = getattr(model_like, attr, None)
        if isinstance(submodule, torch.nn.Module):
            return submodule, attr
    if hasattr(model_like, "parameters"):
        return model_like, "parameters"
    return None, None


def analyze_feature_models(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    extractors = build_feature_extractors(args, device)
    rows: list[dict[str, Any]] = []
    for key, display_name in (
        ("speech", "speech_general"),
        ("text", "text_general"),
        ("emotion", "emotion"),
        ("cognitive", "cognitive"),
    ):
        extractor = extractors[key]
        raw_model = getattr(extractor, "model", None)
        module, parameter_source = resolve_parameter_module(raw_model)
        parameters = count_parameters(module) if module is not None else None
        total_params = int(parameters["total"]) if isinstance(parameters, dict) and parameters.get("total") is not None else None
        row: dict[str, Any] = {
            "feature": key,
            "display_name": display_name,
            "available": bool(getattr(extractor, "available", False)),
            "extractor_class": type(extractor).__name__,
            "model_class": type(module).__name__ if module is not None else (type(raw_model).__name__ if raw_model is not None else None),
            "parameter_source": parameter_source,
            "parameters": parameters,
            "model_dir": str(getattr(extractor, "model_dir", "") or ""),
            "error": getattr(extractor, "error", None),
        }
        if total_params is not None:
            row["parameter_storage_estimate"] = estimate_storage_from_params(total_params)
        rows.append(row)
    return {"device": str(device), "features": rows}


def build_end_to_end_builder(args: argparse.Namespace, device: torch.device) -> MultimodalFeatureBuilder:
    pretrained_root = resolve_from_script(args.pretrained_root)
    asr_model_dir = resolve_from_script(args.asr_model_dir)
    qwen_caller_model_dir = resolve_from_script(args.qwen_caller_model_dir)
    diarization_model_dir = resolve_from_script(args.diarization_model_dir)
    stage1_dir = resolve_from_script(args.stage1_dir)
    cognitive_train = resolve_from_script(args.cognitive_train)
    cognitive_val = resolve_from_script(args.cognitive_val)
    cfg = FeatureBuildConfig(
        wavlm_dir=(pretrained_root / "wavlm-large") if pretrained_root else None,
        roberta_dir=(pretrained_root / "roberta-large") if pretrained_root else None,
        emotion2vec_dir=(pretrained_root / "emotion2vec_plus_large") if pretrained_root else None,
        asr_model_dir=asr_model_dir,
        diarization_model_dir=diarization_model_dir,
        cd_roberta_dir=stage1_dir,
        caller_speaker=args.caller_speaker,
        qwen_caller_model_dir=qwen_caller_model_dir,
        disable_diarization=bool(args.disable_diarization),
        sample_rate=16000,
        segment_seconds=float(args.segment_seconds),
        max_segments=int(args.max_segments),
        force_fallback=False,
        strict=True,
        device=str(device),
    )
    examples = load_cognitive_examples_for_e2e(cognitive_train, cognitive_val)
    return MultimodalFeatureBuilder(cfg, cognitive_examples=examples)


def pick_feature_extraction_records(manifest_path: Path, feature_sample_index: int | None, max_feature_samples: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = load_manifest_records(manifest_path)
    if not records:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    if feature_sample_index is not None:
        if feature_sample_index < 0 or feature_sample_index >= len(records):
            raise IndexError(f"feature_sample_index out of range: {feature_sample_index}, manifest size={len(records)}")
        return [records[feature_sample_index]], {"selection": "explicit_index", "selected_indices": [int(feature_sample_index)]}

    max_items = max(1, int(max_feature_samples))
    try:
        import soundfile as sf  # type: ignore

        ranked: list[tuple[float, int, dict[str, Any]]] = []
        for idx, record in enumerate(records):
            source_audio = record.get("source_audio")
            if not source_audio:
                continue
            audio_path = Path(source_audio).resolve()
            if not audio_path.exists():
                continue
            try:
                info = sf.info(str(audio_path))
                duration_seconds = float(info.frames / max(1, info.samplerate))
            except Exception:
                continue
            ranked.append((duration_seconds, idx, record))
        if ranked:
            ranked.sort(key=lambda item: item[0])
            selected = ranked[:max_items]
            return [item[2] for item in selected], {
                "selection": "shortest_audio_duration",
                "selected_indices": [int(item[1]) for item in selected],
                "selected_durations_seconds": [float(item[0]) for item in selected],
            }
    except Exception:
        pass

    selected = records[:max_items]
    return selected, {"selection": "manifest_head", "selected_indices": list(range(len(selected)))}


def prepare_feature_extraction_context(builder: MultimodalFeatureBuilder, audio_path: Path) -> dict[str, Any]:
    cfg = builder.config
    audio, sample_rate = load_audio_mono(audio_path, target_sr=cfg.sample_rate)
    audio_segments, segmentation_report = builder.segmenter.segment(
        audio_path,
        audio,
        sample_rate,
        segment_seconds=cfg.segment_seconds,
        hop_seconds=cfg.hop_seconds,
        max_segments=cfg.max_segments,
    )
    segments = [item.audio for item in audio_segments]
    texts = builder.transcriber.transcribe_many(segments, sample_rate)
    return {
        "sample_rate": sample_rate,
        "segments": segments,
        "texts": texts,
        "num_segments": len(segments),
        "segmentation_report": segmentation_report,
        "asr_backend": builder.transcriber.backend,
        "backend_report": builder.backend_report(),
    }


def analyze_stage1(stage1_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"model_dir": str(stage1_dir)}
    summary_path = stage1_dir / "stage1_summary.json"
    if summary_path.exists():
        summary = load_json(summary_path)
        result["training_summary"] = {
            "num_train_examples": summary.get("num_train_examples"),
            "num_val_examples": summary.get("num_val_examples"),
            "num_test_examples": summary.get("num_test_examples"),
            "epochs": summary.get("epochs"),
            "batch_size": summary.get("batch_size"),
            "eval_batch_size": summary.get("eval_batch_size"),
            "monitor": summary.get("monitor"),
            "best_monitor_value": summary.get("best_monitor_value"),
        }
    log_path = stage1_dir / "logs" / "stage1_train.log"
    if log_path.exists():
        start_line = None
        end_line = None
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if "Stage 1 run started." in line and start_line is None:
                    start_line = line.strip()
                if "Stage 1 run finished." in line:
                    end_line = line.strip()
        start_dt = parse_log_time(start_line)
        end_dt = parse_log_time(end_line)
        duration_seconds = float((end_dt - start_dt).total_seconds()) if start_dt and end_dt else None
        result["training_log"] = {
            "log_path": str(log_path),
            "start_line": start_line,
            "end_line": end_line,
            "duration_seconds": duration_seconds,
        }
    return result


def analyze_stage2(stage2_checkpoint: Path, stage2_manifest: Path) -> dict[str, Any]:
    model = build_stage2_model(stage2_checkpoint, stage2_manifest)
    total_params = sum(p.numel() for p in model.parameters())
    result: dict[str, Any] = {
        "checkpoint": str(stage2_checkpoint),
        "manifest": str(stage2_manifest),
        "parameters": count_parameters(model),
        "parameter_storage_estimate": estimate_storage_from_params(total_params),
    }
    timing_path = stage2_checkpoint.parent / "timing_summary.json"
    if timing_path.exists():
        result["training_timing"] = load_json(timing_path)
    return result


def measure_feature_extraction(args: argparse.Namespace, manifest_path: Path, device: torch.device, num_warmup: int, num_runs: int) -> dict[str, Any]:
    builder = build_end_to_end_builder(args, device)
    records, selection_meta = pick_feature_extraction_records(manifest_path, args.feature_sample_index, int(args.max_feature_samples))
    samples: list[dict[str, Any]] = []
    modality_means: dict[str, list[float]] = {name: [] for name in ("speech", "emotion", "text", "cognitive")}

    for record in records:
        audio_path = Path(str(record.get("source_audio", ""))).resolve()
        if not audio_path.exists():
            raise FileNotFoundError(f"Feature extraction audio does not exist: {audio_path}")
        prepared = prepare_feature_extraction_context(builder, audio_path)
        segments = prepared["segments"]
        texts = prepared["texts"]
        sample_rate = int(prepared["sample_rate"])

        def run_speech() -> None:
            _ = builder.speech_extractor.extract_many(segments, sample_rate)

        def run_emotion() -> None:
            _ = builder.emotion_extractor.extract_many(segments, sample_rate)

        def run_text() -> None:
            _ = builder.text_extractor.extract_many(texts)

        def run_cognitive() -> None:
            _ = builder.cognitive_extractor.extract_many(texts)

        modalities: dict[str, dict[str, Any]] = {}
        for name, fn in {
            "speech": run_speech,
            "emotion": run_emotion,
            "text": run_text,
            "cognitive": run_cognitive,
        }.items():
            latencies = measure_iterations(num_warmup, num_runs, fn, device)
            stats = summarize_latency(
                latencies,
                device,
                extra={
                    "num_segments": int(prepared["num_segments"]),
                    "num_texts": int(len(texts)),
                    "num_warmup": int(num_warmup),
                },
            )
            modalities[name] = stats
            if stats.get("mean_latency_ms") is not None:
                modality_means[name].append(float(stats["mean_latency_ms"]))

        samples.append(
            {
                "sample_id": str(record.get("id", "")),
                "num_segments": int(prepared["num_segments"]),
                "modalities": modalities,
            }
        )

    modality_summary: dict[str, dict[str, Any]] = {}
    for name, values in modality_means.items():
        if values:
            modality_summary[name] = summarize_latency(values, device, extra={"num_samples_profiled": len(values)})

    return {
        "device": str(device),
        "num_samples_profiled": int(len(samples)),
        "num_runs_per_sample": int(max(1, num_runs)),
        "num_warmup": int(num_warmup),
        "selection": selection_meta,
        "timing_scope": "feature_extractor_only",
        "excluded_steps": ["audio_loading", "resampling", "segmentation", "transcription", "caller_selection"],
        "modality_summary": modality_summary,
        "samples": samples,
    }


def measure_stage1_training_batches(stage1_dir: Path, device: torch.device, max_batches: int) -> dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    cfg = load_stage1_resolved_config(stage1_dir)
    training_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    examples, split_meta = load_stage1_split_examples(stage1_dir, "train")
    tokenizer = AutoTokenizer.from_pretrained(str(stage1_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(stage1_dir), local_files_only=True).to(device)
    model.train()

    batch_size = int(training_cfg.get("batch_size", 4))
    max_length = int(model_cfg.get("max_length", 256))
    num_workers = int(training_cfg.get("num_workers", 0))
    pin_memory = bool(training_cfg.get("pin_memory", torch.cuda.is_available()))
    persistent_workers = bool(training_cfg.get("persistent_workers", False))
    prefetch_factor = training_cfg.get("prefetch_factor", 2)
    prefetch_factor = int(prefetch_factor) if num_workers > 0 and prefetch_factor is not None else None
    train_drop_last = bool(training_cfg.get("train_drop_last", False))
    accumulation_steps = max(1, int(training_cfg.get("accumulation_steps", 1)))
    grad_clip_norm = float(training_cfg.get("grad_clip_norm", 1.0))

    loader = build_stage1_loader(
        examples,
        tokenizer,
        batch_size,
        max_length,
        False,
        num_workers,
        pin_memory,
        train_drop_last,
        persistent_workers,
        prefetch_factor,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("lr", 2.0e-5)),
        weight_decay=float(training_cfg.get("weight_decay", 0.01)),
        betas=(float(training_cfg.get("adam_beta1", 0.9)), float(training_cfg.get("adam_beta2", 0.999))),
        eps=float(training_cfg.get("adam_epsilon", 1.0e-8)),
    )

    profiled_batches = len(loader) if int(max_batches) <= 0 else min(len(loader), int(max_batches))
    rows: list[dict[str, Any]] = []
    optimizer.zero_grad(set_to_none=True)
    total_batches = len(loader)
    for batch_index, batch in enumerate(loader, start=1):
        if batch_index > profiled_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        synchronize_if_needed(device)
        t0 = time.perf_counter()
        out = model(**batch)
        loss = out.loss / accumulation_steps
        synchronize_if_needed(device)
        t1 = time.perf_counter()
        loss.backward()
        synchronize_if_needed(device)
        t2 = time.perf_counter()
        should_step = batch_index % accumulation_steps == 0 or batch_index == total_batches or batch_index == profiled_batches
        if should_step:
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        synchronize_if_needed(device)
        t3 = time.perf_counter()
        rows.append(
            {
                "batch_index": int(batch_index),
                "batch_size": int(batch["labels"].shape[0]),
                "token_count": int(batch["attention_mask"].sum().item()),
                "optimizer_step": bool(should_step),
                "loss": float(out.loss.detach().cpu()),
                "forward_ms": float((t1 - t0) * 1000.0),
                "backward_ms": float((t2 - t1) * 1000.0),
                "optimizer_ms": float((t3 - t2) * 1000.0),
                "latency_ms": float((t3 - t0) * 1000.0),
            }
        )

    result: dict[str, Any] = {
        "device": str(device),
        "split": split_meta.get("split", "train"),
        "tsv_path": split_meta.get("tsv_path", ""),
        "num_batches_profiled": len(rows),
        "num_examples_profiled": int(sum(int(row["batch_size"]) for row in rows)),
        "batch_size": batch_size,
        "accumulation_steps": accumulation_steps,
        "timing_scope": "training_compute_only",
        "batches": rows,
    }
    result.update(summarize_latency([float(row["latency_ms"]) for row in rows], device))
    result.update(summarize_distribution([float(row["latency_ms"]) for row in rows], "batch_latency"))
    result.update(summarize_distribution([float(row["forward_ms"]) for row in rows], "forward"))
    result.update(summarize_distribution([float(row["backward_ms"]) for row in rows], "backward"))
    result.update(summarize_distribution([float(row["optimizer_ms"]) for row in rows], "optimizer"))
    return result


def measure_stage2_training_batches(stage2_checkpoint: Path, manifest_path: Path, device: torch.device, max_batches: int) -> dict[str, Any]:
    cfg = load_stage2_resolved_config(stage2_checkpoint)
    records, split_meta = load_stage2_split_records(manifest_path, stage2_checkpoint, "train")
    training_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})
    amp = bool(training_cfg.get("amp", True))
    batch_size = int(training_cfg.get("batch_size", 8))
    num_workers = int(data_cfg.get("num_workers", 0))
    max_segments = int(data_cfg.get("max_segments", 256))

    loader = build_stage2_loader(
        manifest_path=manifest_path,
        records=records,
        batch_size=batch_size,
        max_segments=max_segments,
        num_workers=num_workers,
        shuffle=False,
    )
    model = load_model_from_checkpoint(stage2_checkpoint, device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("lr", 1.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-5)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")

    profiled_batches = len(loader) if int(max_batches) <= 0 else min(len(loader), int(max_batches))
    rows: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(loader, start=1):
        if batch_index > profiled_batches:
            break
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        synchronize_if_needed(device)
        t0 = time.perf_counter()
        with make_autocast_context(device, amp):
            out = model(
                batch["speech_general"],
                batch["text_general"],
                batch["emotion"],
                batch["cognitive"],
                batch["emotion_labels"],
                batch["cd_labels"],
                batch["mask"],
                batch["labels"],
            )
            loss = out["losses"]["total"]
        synchronize_if_needed(device)
        t1 = time.perf_counter()
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        synchronize_if_needed(device)
        t2 = time.perf_counter()
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        synchronize_if_needed(device)
        t3 = time.perf_counter()
        rows.append(
            {
                "batch_index": int(batch_index),
                "batch_size": int(len(batch["ids"])),
                "num_segments": int(batch["mask"].sum().item()),
                "ids": list(batch["ids"]),
                "loss_total": float(loss.detach().cpu()),
                "forward_ms": float((t1 - t0) * 1000.0),
                "backward_ms": float((t2 - t1) * 1000.0),
                "optimizer_ms": float((t3 - t2) * 1000.0),
                "latency_ms": float((t3 - t0) * 1000.0),
            }
        )

    result: dict[str, Any] = {
        "device": str(device),
        "split": split_meta.get("split", "train"),
        "fold_index": int(split_meta.get("fold_index", 0)),
        "num_batches_profiled": len(rows),
        "num_examples_profiled": int(sum(int(row["batch_size"]) for row in rows)),
        "batch_size": batch_size,
        "amp": amp,
        "timing_scope": "training_compute_only",
        "batches": rows,
    }
    result.update(summarize_latency([float(row["latency_ms"]) for row in rows], device))
    result.update(summarize_distribution([float(row["latency_ms"]) for row in rows], "batch_latency"))
    result.update(summarize_distribution([float(row["forward_ms"]) for row in rows], "forward"))
    result.update(summarize_distribution([float(row["backward_ms"]) for row in rows], "backward"))
    result.update(summarize_distribution([float(row["optimizer_ms"]) for row in rows], "optimizer"))
    return result


def measure_stage1_inference(
    stage1_dir: Path,
    device: torch.device,
    num_warmup: int,
    num_runs: int,
    text: str | None,
    tsv_path: Path | None,
    split: str,
    max_samples: int,
) -> dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    model = AutoModelForSequenceClassification.from_pretrained(str(stage1_dir), local_files_only=True).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(stage1_dir), local_files_only=True)

    if text is not None:
        example_texts = [text]
        split_meta: dict[str, Any] = {"split": "cli_text", "tsv_path": ""}
    elif tsv_path is not None:
        examples = load_cognitive_tsv(tsv_path)
        example_texts = [example.text for example in examples]
        split_meta = {"split": "custom_tsv", "tsv_path": str(tsv_path)}
    else:
        examples, split_meta = load_stage1_split_examples(stage1_dir, split)
        example_texts = [example.text for example in examples]

    example_texts = limit_items(example_texts, max_samples)
    if not example_texts:
        raise ValueError("No Stage 1 texts available for inference profiling.")

    prepared: list[dict[str, Any]] = []
    for idx, sample_text in enumerate(example_texts):
        encoded_cpu = tokenizer(sample_text, truncation=True, max_length=256, padding=False, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded_cpu.items()}
        prepared.append(
            {
                "index": idx,
                "text_preview": sample_text[:80].replace("\n", " "),
                "text_num_characters": len(sample_text),
                "tokenized_length": int(encoded["input_ids"].shape[-1]),
                "inputs": encoded,
            }
        )

    with torch.no_grad():
        for _ in range(max(0, num_warmup)):
            _ = model(**prepared[0]["inputs"])

    rows: list[dict[str, Any]] = []
    for item in prepared:
        def forward_once(current: dict[str, torch.Tensor] = item["inputs"]) -> None:
            with torch.no_grad():
                _ = model(**current)

        latencies = measure_iterations(0, num_runs, forward_once, device)
        rows.append(
            {
                "index": int(item["index"]),
                "text_preview": str(item["text_preview"]),
                "text_num_characters": int(item["text_num_characters"]),
                "tokenized_length": int(item["tokenized_length"]),
                "latency_ms": float(statistics.mean(latencies)),
                "median_latency_ms": float(statistics.median(latencies)),
                "std_latency_ms": float(statistics.pstdev(latencies)) if len(latencies) > 1 else 0.0,
            }
        )

    result = summarize_latency(
        [float(row["latency_ms"]) for row in rows],
        device,
        extra={
            "split": split_meta.get("split", split),
            "tsv_path": split_meta.get("tsv_path", ""),
            "num_samples_profiled": len(rows),
            "num_runs_per_sample": max(1, num_runs),
            "num_warmup": num_warmup,
            "timing_scope": "model_forward_only",
        },
    )
    result["samples"] = rows
    return result


def measure_stage2_inference(
    checkpoint_path: Path,
    manifest_path: Path,
    device: torch.device,
    split: str,
    max_samples: int,
    num_warmup: int,
    num_runs: int,
) -> dict[str, Any]:
    model = load_model_from_checkpoint(checkpoint_path, device)
    records, split_meta = load_stage2_split_records(manifest_path, checkpoint_path, split)
    records = limit_items(records, max_samples)
    if not records:
        raise ValueError(f"No Stage 2 records available for split={split}.")

    dataset = SegmentFeatureDataset(manifest_path=manifest_path, records=records)
    prepared: list[dict[str, Any]] = []
    for idx in range(len(dataset)):
        batch = pad_collate_fn([dataset[idx]])
        batch = to_device(batch, device)
        prepared.append(
            {
                "index": idx,
                "sample_id": str(batch["ids"][0]),
                "label": float(batch["labels"][0].detach().cpu().item()),
                "num_segments": int(batch["mask"].sum().item()),
                "batch": batch,
            }
        )

    with torch.no_grad():
        for _ in range(max(0, num_warmup)):
            batch = prepared[0]["batch"]
            _ = model(batch["speech_general"], batch["text_general"], batch["emotion"], batch["cognitive"], batch["emotion_labels"], batch["cd_labels"], batch["mask"], labels=None)

    rows: list[dict[str, Any]] = []
    for item in prepared:
        def forward_once(batch: dict[str, Any] = item["batch"]) -> None:
            with torch.no_grad():
                _ = model(batch["speech_general"], batch["text_general"], batch["emotion"], batch["cognitive"], batch["emotion_labels"], batch["cd_labels"], batch["mask"], labels=None)

        latencies = measure_iterations(0, num_runs, forward_once, device)
        rows.append(
            {
                "index": int(item["index"]),
                "sample_id": str(item["sample_id"]),
                "label": float(item["label"]),
                "num_segments": int(item["num_segments"]),
                "latency_ms": float(statistics.mean(latencies)),
                "median_latency_ms": float(statistics.median(latencies)),
                "std_latency_ms": float(statistics.pstdev(latencies)) if len(latencies) > 1 else 0.0,
            }
        )

    result = summarize_latency(
        [float(row["latency_ms"]) for row in rows],
        device,
        extra={
            "split": split_meta.get("split", split),
            "fold_index": int(split_meta.get("fold_index", 0)),
            "num_samples_profiled": len(rows),
            "num_runs_per_sample": max(1, num_runs),
            "num_warmup": num_warmup,
            "timing_scope": "model_forward_only",
        },
    )
    result["samples"] = rows
    return result


def measure_end_to_end(args: argparse.Namespace, checkpoint_path: Path, manifest_path: Path, device: torch.device, num_warmup: int, num_runs: int) -> dict[str, Any]:
    audio_path = pick_audio_for_end_to_end(args.audio, manifest_path, int(args.sample_index))
    model = load_model_from_checkpoint(checkpoint_path, device)
    builder = build_end_to_end_builder(args, device)
    last_meta: dict[str, Any] = {}

    def run_once() -> None:
        nonlocal last_meta
        features = builder.build_from_audio(audio_path)
        batch = build_stage2_batch_from_features(features, device)
        with torch.no_grad():
            out = model(batch["speech_general"], batch["text_general"], batch["emotion"], batch["cognitive"], batch["emotion_labels"], batch["cd_labels"], batch["mask"], labels=None)
        last_meta = {
            "audio": str(audio_path),
            "num_segments": int(features["speech_general"].shape[0]),
            "probability": float(out["probs"].squeeze().detach().cpu()),
            "backend_report": builder.backend_report(),
            "asr_source": str(features.get("asr_source", "")),
        }

    latencies_ms = measure_iterations(num_warmup, num_runs, run_once, device)
    result = summarize_latency(
        latencies_ms,
        device,
        extra={
            "num_warmup": int(num_warmup),
            "segment_seconds": float(args.segment_seconds),
            "max_segments": int(args.max_segments),
            "disable_diarization": bool(args.disable_diarization),
        },
    )
    result.update(last_meta)
    return result


def safe_run(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return fn()
    except Exception as exc:
        return {"error": str(exc)}


def format_seconds(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.3f}"
    except Exception:
        return str(value)


def format_float(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def render_module_table(submodules: list[dict[str, Any]], top_k: int = 10) -> str:
    lines = ["| Module | Params | Share (%) |", "|---|---:|---:|"]
    for item in submodules[:top_k]:
        lines.append(f"| {item['name']} | {item['params']} | {format_float(item['share_percent'], 3)} |")
    return "\n".join(lines)


def render_batch_preview_table(rows: list[dict[str, Any]], extra_key: str, extra_label: str, top_k: int = 10) -> str:
    lines = [f"| Batch | Batch Size | {extra_label} | Total (ms) | Forward (ms) | Backward (ms) | Optimizer (ms) |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows[:top_k]:
        lines.append(
            f"| {row.get('batch_index', 'N/A')} | {row.get('batch_size', 'N/A')} | {row.get(extra_key, 'N/A')} | {format_float(row.get('latency_ms'), 3)} | {format_float(row.get('forward_ms'), 3)} | {format_float(row.get('backward_ms'), 3)} | {format_float(row.get('optimizer_ms'), 3)} |"
        )
    return "\n".join(lines)


def render_sample_preview_table(rows: list[dict[str, Any]], id_key: str, extra_key: str, extra_label: str, top_k: int = 10) -> str:
    lines = [f"| Index | {id_key} | {extra_label} | Mean Latency (ms) | Median (ms) | Std (ms) |", "|---:|---|---:|---:|---:|---:|"]
    for row in rows[:top_k]:
        lines.append(
            f"| {row.get('index', 'N/A')} | {row.get(id_key, 'N/A')} | {row.get(extra_key, 'N/A')} | {format_float(row.get('latency_ms'), 3)} | {format_float(row.get('median_latency_ms'), 3)} | {format_float(row.get('std_latency_ms'), 3)} |"
        )
    return "\n".join(lines)


def render_feature_modality_table(modality_summary: dict[str, dict[str, Any]]) -> str:
    lines = ["| Feature | Mean Latency (ms) | Median (ms) | Std (ms) |", "|---|---:|---:|---:|"]
    for name in ("speech", "emotion", "text", "cognitive"):
        item = modality_summary.get(name)
        if not item:
            continue
        lines.append(
            f"| {name} | {format_float(item.get('mean_latency_ms'), 3)} | {format_float(item.get('median_latency_ms'), 3)} | {format_float(item.get('std_latency_ms'), 3)} |"
        )
    return "\n".join(lines)


def render_feature_model_parameter_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Feature | Model Class | Counted From | Total Params | Trainable Params | FP32 Size (MiB) |", "|---|---|---|---:|---:|---:|"]
    for row in rows:
        params = row.get("parameters") or {}
        storage = row.get("parameter_storage_estimate") or {}
        lines.append(
            f"| {row.get('display_name', row.get('feature', 'N/A'))} | {row.get('model_class', 'N/A')} | {row.get('parameter_source', 'N/A')} | {params.get('total', 'N/A')} | {params.get('trainable', 'N/A')} | {format_float(storage.get('fp32_mib'), 3)} |"
        )
    return "\n".join(lines)


def report_to_markdown(report: dict[str, Any], json_path: Path) -> str:
    feature_models = report.get("feature_model_parameters", {})
    stage1 = report.get("stage1", {})
    stage2 = report.get("stage2", {})
    feature_timing = report.get("feature_extraction_timing", {})
    stage2_infer = report.get("stage2_inference_timing", {})
    end_to_end = report.get("end_to_end_timing", {})
    report_status = report.get("status", "unknown")
    s1_log = stage1.get("training_log", {})
    s1_summary = stage1.get("training_summary", {})
    s2_params = stage2.get("parameters", {})
    s2_storage = stage2.get("parameter_storage_estimate", {})
    s2_time = stage2.get("training_timing", {})
    feature_rows = feature_models.get("features", []) if isinstance(feature_models, dict) else []
    feature_param_map = {row.get("feature"): row for row in feature_rows if isinstance(row, dict)}

    def feature_param_total(name: str) -> Any:
        row = feature_param_map.get(name, {})
        params = row.get("parameters", {}) if isinstance(row, dict) else {}
        return params.get("total")

    lines: list[str] = []
    lines.append("# Efficiency Analysis Report")
    lines.append("")
    lines.append(f"- JSON report: `{json_path}`")
    lines.append(f"- Status: `{report_status}`")
    lines.append("- Scope: four feature-model parameter counts, four feature extraction times, Stage 1 cognitive-distortion training time, and Stage 2 model parameters/training/inference.")
    lines.append("- Excluded from the formal report: audio loading, resampling, segmentation, transcription, caller selection, and other preprocessing-related latency.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("|---|---:|")
    lines.append(f"| speech_general params | {feature_param_total('speech')} |")
    lines.append(f"| text_general params | {feature_param_total('text')} |")
    lines.append(f"| emotion params | {feature_param_total('emotion')} |")
    lines.append(f"| cognitive params | {feature_param_total('cognitive')} |")
    lines.append(f"| Stage 1 training time (s) | {format_seconds(s1_log.get('duration_seconds'))} |")
    lines.append(f"| Stage 2 params | {s2_params.get('total', 'N/A')} |")
    lines.append(f"| Stage 2 training time (s) | {format_seconds(s2_time.get('total_training_seconds'))} |")
    lines.append(f"| Stage 2 inference mean (ms) | {format_float(stage2_infer.get('mean_latency_ms'), 3)} |")
    lines.append("")

    lines.append("## Feature Model Parameters")
    lines.append("")
    if not feature_models:
        lines.append("Not executed.")
    elif "error" in feature_models:
        lines.append(f"Error: {feature_models['error']}")
    else:
        lines.append(render_feature_model_parameter_table(feature_rows))
    lines.append("")

    lines.append("## Feature Extraction Timing")
    lines.append("")
    if not feature_timing:
        lines.append("Not executed.")
    elif "error" in feature_timing:
        lines.append(f"Error: {feature_timing['error']}")
    else:
        lines.append("Measured scope excludes audio loading, resampling, segmentation, transcription, and caller selection.")
        lines.append("")
        lines.append(render_feature_modality_table(feature_timing.get("modality_summary", {})))
        samples = feature_timing.get("samples", [])
        if samples:
            lines.append("")
            lines.append("| Sample ID | Segments | Speech (ms) | Emotion (ms) | Text (ms) | Cognitive (ms) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for sample in samples[:10]:
                modalities = sample.get("modalities", {})
                lines.append(
                    f"| {sample.get('sample_id', 'N/A')} | {sample.get('num_segments', 'N/A')} | {format_float(modalities.get('speech', {}).get('mean_latency_ms'), 3)} | {format_float(modalities.get('emotion', {}).get('mean_latency_ms'), 3)} | {format_float(modalities.get('text', {}).get('mean_latency_ms'), 3)} | {format_float(modalities.get('cognitive', {}).get('mean_latency_ms'), 3)} |"
                )
    lines.append("")

    lines.append("## Stage 1 Cognitive-Distortion Training Time")
    lines.append("")
    if not stage1:
        lines.append("Not executed.")
    elif "error" in stage1:
        lines.append(f"Error: {stage1['error']}")
    else:
        lines.append(f"- Logged training time: {format_seconds(s1_log.get('duration_seconds'))} s  ")
        lines.append(f"- Epochs: {s1_summary.get('epochs', 'N/A')}  ")
        lines.append(f"- Batch size: {s1_summary.get('batch_size', 'N/A')}  ")
        lines.append(f"- Log file: `{s1_log.get('log_path', 'N/A')}`")
    lines.append("")

    lines.append("## Stage 2 Model Parameters")
    lines.append("")
    if not stage2:
        lines.append("Not executed.")
    elif "error" in stage2:
        lines.append(f"Error: {stage2['error']}")
    else:
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Total params | {s2_params.get('total', 'N/A')} |")
        lines.append(f"| Trainable params | {s2_params.get('trainable', 'N/A')} |")
        lines.append(f"| Frozen params | {s2_params.get('frozen', 'N/A')} |")
        lines.append(f"| Theoretical FP32 size (MiB) | {format_float(s2_storage.get('fp32_mib'), 3)} |")
        lines.append(f"| Theoretical FP16 size (MiB) | {format_float(s2_storage.get('fp16_mib'), 3)} |")
    lines.append("")

    lines.append("## Stage 2 Training Time")
    lines.append("")
    if not s2_time:
        lines.append("Not executed.")
    else:
        lines.append(f"- Total training time: {format_seconds(s2_time.get('total_training_seconds'))} s  ")
        lines.append(f"- Epochs completed: {format_float(s2_time.get('epochs_completed'), 0)}  ")
        lines.append(f"- Mean epoch time: {format_seconds(s2_time.get('mean_epoch_seconds'))} s  ")
        lines.append(f"- Std epoch time: {format_seconds(s2_time.get('std_epoch_seconds'))} s")
    lines.append("")

    lines.append("## Stage 2 Inference Time")
    lines.append("")
    if not stage2_infer:
        lines.append("Not executed.")
    elif "error" in stage2_infer:
        lines.append(f"Error: {stage2_infer['error']}")
    else:
        lines.append(f"- Split: {stage2_infer.get('split', 'N/A')}  ")
        lines.append(f"- Fold: {stage2_infer.get('fold_index', 'N/A')}  ")
        lines.append(f"- Profiled samples: {stage2_infer.get('num_samples_profiled', 'N/A')}  ")
        lines.append(f"- Mean sample latency: {format_float(stage2_infer.get('mean_latency_ms'), 3)} ms  ")
        lines.append("")
        lines.append(render_sample_preview_table(stage2_infer.get("samples", []), "sample_id", "num_segments", "Segments"))
    lines.append("")

    if end_to_end:
        lines.append("## Optional Legacy Raw-Audio Timing")
        lines.append("")
        lines.append("This section is only produced when `--measure-end-to-end` is passed explicitly and is not part of the formal efficiency report.")
        lines.append("")
        if "error" in end_to_end:
            lines.append(f"Error: {end_to_end['error']}")
        else:
            lines.append(f"- Audio: {Path(str(end_to_end.get('audio', ''))).name if end_to_end.get('audio') else 'N/A'}  ")
            lines.append(f"- Mean latency: {format_float(end_to_end.get('mean_latency_ms'), 3)} ms  ")
            lines.append(f"- Segments: {end_to_end.get('num_segments', 'N/A')}  ")
        lines.append("")

    return "\n".join(lines) + "\n"


def update_comparison(report: dict[str, Any]) -> None:
    stage1 = report.get("stage1", {}) if isinstance(report.get("stage1"), dict) else {}
    stage2 = report.get("stage2", {}) if isinstance(report.get("stage2"), dict) else {}
    stage1_params = stage1.get("parameters", {}) if isinstance(stage1.get("parameters"), dict) else {}
    stage2_params = stage2.get("parameters", {}) if isinstance(stage2.get("parameters"), dict) else {}
    s1_total = stage1_params.get("total")
    s2_total = stage2_params.get("total")
    ratio = float(s1_total / s2_total) if isinstance(s1_total, int) and isinstance(s2_total, int) and s2_total > 0 else None
    report["comparison"] = {
        "stage1_total_params": s1_total,
        "stage2_total_params": s2_total,
        "stage1_to_stage2_param_ratio": ratio,
    }


def persist_report(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    report["artifacts"] = {"json_report": str(json_path), "markdown_report": str(md_path)}
    dump_json(json_path, report)
    markdown = report_to_markdown(report, json_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)


def build_report(args: argparse.Namespace, persist_callback: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    if args.run_all:
        args.measure_feature_extraction = True
        args.measure_stage2_inference = True

    stage1_dir = resolve_from_script(args.stage1_dir)
    stage2_checkpoint = resolve_from_script(args.stage2_checkpoint)
    stage2_manifest = resolve_from_script(args.stage2_manifest)
    if stage1_dir is None or stage2_checkpoint is None or stage2_manifest is None:
        raise ValueError("Failed to resolve required Stage 1 / Stage 2 paths.")
    device = resolve_device(args.device)

    report: dict[str, Any] = {
        "status": "running",
        "run_config": {
            "device_requested": args.device,
            "device_resolved": str(device),
            "num_warmup": int(args.num_warmup),
            "num_runs": int(args.num_runs),
            "feature_sample_index": int(args.feature_sample_index) if args.feature_sample_index is not None else None,
            "measure_feature_extraction": bool(args.measure_feature_extraction),
            "measure_stage2_inference": bool(args.measure_stage2_inference),
            "stage2_inference_split": str(args.stage2_inference_split),
            "max_feature_samples": int(args.max_feature_samples),
            "max_stage2_inference_samples": int(args.max_stage2_inference_samples),
            "disable_diarization": bool(args.disable_diarization),
        },
    }

    if args.measure_end_to_end:
        report["run_config"]["legacy_measure_end_to_end_requested"] = True

    report["feature_model_parameters"] = safe_run(lambda: analyze_feature_models(args, device))
    if persist_callback:
        persist_callback(report)

    report["stage1"] = safe_run(lambda: analyze_stage1(stage1_dir))
    if persist_callback:
        persist_callback(report)

    report["stage2"] = safe_run(lambda: analyze_stage2(stage2_checkpoint, stage2_manifest))
    if persist_callback:
        persist_callback(report)

    if args.measure_feature_extraction:
        report["feature_extraction_timing"] = safe_run(
            lambda: measure_feature_extraction(args, stage2_manifest, device, int(args.num_warmup), int(args.num_runs))
        )
        if persist_callback:
            persist_callback(report)

    if args.measure_stage2_inference:
        report["stage2_inference_timing"] = safe_run(
            lambda: measure_stage2_inference(
                stage2_checkpoint,
                stage2_manifest,
                device,
                str(args.stage2_inference_split),
                int(args.max_stage2_inference_samples),
                int(args.num_warmup),
                int(args.num_runs),
            )
        )
        if persist_callback:
            persist_callback(report)

    if args.measure_end_to_end:
        report["end_to_end_timing"] = safe_run(
            lambda: measure_end_to_end(args, stage2_checkpoint, stage2_manifest, device, int(args.num_warmup), int(args.num_runs))
        )
        if persist_callback:
            persist_callback(report)

    report["status"] = "completed"
    return report


def main() -> None:
    args = parse_args()
    save_dir = resolve_from_script(args.save_dir)
    assert save_dir is not None
    save_dir.mkdir(parents=True, exist_ok=True)
    json_path = resolve_from_script(args.output) if args.output else save_dir / "efficiency_report.json"
    md_path = resolve_from_script(args.markdown) if args.markdown else save_dir / "efficiency_report.md"
    assert json_path is not None and md_path is not None

    report: dict[str, Any] = {"status": "starting"}
    persist_report(report, json_path, md_path)
    try:
        report = build_report(args, persist_callback=lambda payload: persist_report(payload, json_path, md_path))
    except Exception as exc:
        report["status"] = "failed"
        report["fatal_error"] = str(exc)
    persist_report(report, json_path, md_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")


if __name__ == "__main__":
    main()
