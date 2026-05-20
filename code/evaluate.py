from __future__ import annotations

"""
第二阶段 checkpoint 评估入口 / Stage 2 checkpoint evaluation entrypoint.

中文：
该脚本加载已经训练完成的第二阶段 ACD-SSRNet checkpoint，并在真实特征清单
`manifest.jsonl` 上重新计算分类指标和损失指标。

English:
This script loads a trained Stage 2 ACD-SSRNet checkpoint and recomputes the
classification and loss metrics on a real-feature `manifest.jsonl`.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from acd_ssrnet import SegmentFeatureDataset, pad_collate_fn
from acd_ssrnet.engine import evaluate, load_checkpoint, load_model_from_checkpoint
from acd_ssrnet.utils import require_existing_path


def parse_args() -> argparse.Namespace:
    """解析评估脚本参数 / Parse CLI arguments for evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained Stage 2 ACD-SSRNet checkpoint on a real-data manifest / "
            "在真实数据 manifest 上评估第二阶段 ACD-SSRNet checkpoint"
        )
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path / checkpoint 文件路径。")
    parser.add_argument("--manifest", type=str, required=True, help="Manifest JSONL path / manifest.jsonl 文件路径。")
    parser.add_argument("--batch-size", type=int, default=8, help="Evaluation batch size / 评估批大小。")
    parser.add_argument("--device", type=str, default="cuda", help="Runtime device: cuda or cpu / 运行设备：cuda 或 cpu。")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    """解析运行设备 / Resolve the runtime device."""
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        print("CUDA requested but not available. Falling back to CPU.")
    return torch.device("cpu")


def main() -> None:
    """加载 checkpoint 和 manifest 后执行评估 / Load checkpoint and manifest, then evaluate."""
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint_path = require_existing_path(args.checkpoint, "Stage 2 checkpoint", "Train the Stage 2 model first or see real_outputs/README.md for the expected checkpoint layout.")
    manifest_path = require_existing_path(args.manifest, "Stage 2 manifest", "Run build_real_dataset.py first or see real_dataset/README.md for the expected feature layout.")

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model = load_model_from_checkpoint(checkpoint_path, device)
    cfg = checkpoint.get("config", {})
    max_segments = int(cfg.get("data", {}).get("max_segments", 256))
    amp = bool(cfg.get("training", {}).get("amp", True))

    dataset = SegmentFeatureDataset(manifest_path, max_segments=max_segments)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=pad_collate_fn,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    metrics = evaluate(model=model, loader=loader, device=device, amp=amp)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
