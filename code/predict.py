from __future__ import annotations

"""
第二阶段单样本推理入口 / Stage 2 single-sample inference entrypoint.

中文：
该脚本接收一个已经构建好的第二阶段 `.npz` 真实特征样本，并使用训练好的
ACD-SSRNet checkpoint 输出整条长语音的风险概率。

English:
This script takes one prebuilt Stage 2 real-feature `.npz` sample and uses a
trained ACD-SSRNet checkpoint to output the call-level risk probability.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from acd_ssrnet import SegmentFeatureDataset, pad_collate_fn
from acd_ssrnet.engine import load_checkpoint, load_model_from_checkpoint
from acd_ssrnet.utils import require_existing_path, to_device


def parse_args() -> argparse.Namespace:
    """解析推理参数 / Parse inference arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Stage 2 inference on one real feature archive / "
            "对单个第二阶段真实特征归档文件执行推理"
        )
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path / checkpoint 文件路径。")
    parser.add_argument("--npz", type=str, required=True, help="Path to one sample .npz / 单个样本 .npz 路径。")
    parser.add_argument("--device", type=str, default="cuda", help="Runtime device: cuda or cpu / 运行设备：cuda 或 cpu。")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold / 分类阈值。")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    """解析运行设备 / Resolve the runtime device."""
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        print("CUDA requested but not available. Falling back to CPU.")
    return torch.device("cpu")


def main() -> None:
    """
    对单个 `.npz` 特征样本做推理 / Run inference on one `.npz` feature sample.

    中文：这里复用了 Dataset + DataLoader 的批处理逻辑，确保第二阶段训练和
    推理共享同一套特征读取与补齐路径。

    English: This reuses the Dataset + DataLoader path so Stage 2 training and
    inference share the same feature loading and padding logic.
    """
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint_path = require_existing_path(args.checkpoint, "Stage 2 checkpoint", "Train the Stage 2 model first or see real_outputs/README.md for the expected checkpoint layout.")
    sample_path = require_existing_path(args.npz, "Stage 2 npz sample", "Run build_real_dataset.py first or see real_dataset/README.md for the expected feature layout.")

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model = load_model_from_checkpoint(checkpoint_path, device)
    cfg = checkpoint.get("config", {})
    max_segments = int(cfg.get("data", {}).get("max_segments", 256))

    dataset = SegmentFeatureDataset(
        manifest_path=sample_path.parent / "_single_inference_manifest.jsonl",
        records=[{"id": sample_path.stem, "subject_id": sample_path.stem, "label": 0, "npz_path": sample_path.name}],
        max_segments=max_segments,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=pad_collate_fn)
    batch = to_device(next(iter(loader)), device)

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
    prob = float(out["probs"].squeeze().cpu())
    result = {
        "stage": "stage2_single_sample_inference",
        "sample_id": batch["ids"][0],
        "probability": prob,
        "prediction": int(prob >= args.threshold),
        "threshold": args.threshold,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
