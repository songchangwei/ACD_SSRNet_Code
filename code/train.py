from __future__ import annotations

"""
第二阶段主模型训练入口 / Stage 2 main-model training entrypoint.

中文：
在当前两阶段项目结构中，第二阶段负责读取真实特征清单，训练 ACD-SSRNet
主模型，并保存最佳 checkpoint、训练历史和评估指标。

English:
In the current two-stage project structure, Stage 2 reads the real feature
manifest, trains the ACD-SSRNet main model, and saves the best checkpoint,
training history, and evaluation metrics.
"""

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from acd_ssrnet import ACDSSRNet, SegmentFeatureDataset, build_folds, infer_feature_dims, load_manifest, pad_collate_fn
from acd_ssrnet.engine import EarlyStopping, evaluate, load_checkpoint, save_checkpoint, train_one_epoch
from acd_ssrnet.utils import dump_json, ensure_dir, load_yaml, require_existing_path, set_seed

DATASET_HINT = "Run build_real_dataset.py first or see real_dataset/README.md for the expected Stage 2 dataset layout."
CONFIG_HINT = "See ACD_SSRNet_Code/configs/ for the public Stage 2 YAML files."


def parse_args() -> argparse.Namespace:
    """解析命令行参数 / Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Train the Stage 2 ACD-SSRNet model / "
            "训练第二阶段 ACD-SSRNet 主模型"
        )
    )
    parser.add_argument("--config", type=str, default="configs/real_full.yaml", help="Path to YAML config / YAML 配置路径。")
    parser.add_argument("--fold", type=int, default=None, help="Train only one fold index / 仅训练单个 fold。")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Where checkpoints and metrics are written / checkpoint 和指标输出目录。")
    parser.add_argument("--device", type=str, default=None, help="Override config device / 覆盖配置中的设备。")
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    """解析训练设备 / Resolve the training device from config or CLI."""
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_name == "cuda":
        print("CUDA requested but not available. Falling back to CPU.")
    return torch.device("cpu")


def resolve_from(base_dir: Path, path: str) -> str:
    """把相对路径解析为绝对路径 / Resolve a relative path against a base directory."""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def make_loader(
    manifest_path: str | Path,
    records: list[dict[str, Any]],
    batch_size: int,
    max_segments: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    """
    构建 DataLoader / Build a DataLoader.

    records 可以来自完整清单，也可以来自某一折的子集。
    records may represent the full manifest or one fold-specific subset.
    """
    dataset = SegmentFeatureDataset(manifest_path=manifest_path, records=records, max_segments=max_segments)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=pad_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


def summarize_folds(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """汇总各折均值和标准差 / Summarize mean and std across folds."""
    keys = fold_metrics[0].keys()
    return {
        key: {
            "mean": float(np.mean([m[key] for m in fold_metrics])),
            "std": float(np.std([m[key] for m in fold_metrics])),
        }
        for key in keys
    }


def summarize_epoch_timings(history: list[dict[str, Any]]) -> dict[str, float]:
    """Summarize recorded epoch timings."""
    timings = [record.get("timing", {}) for record in history if record.get("timing")]
    if not timings:
        return {}
    epoch_seconds = np.asarray([float(item["epoch_seconds"]) for item in timings], dtype=np.float64)
    train_seconds = np.asarray([float(item["train_seconds"]) for item in timings], dtype=np.float64)
    val_seconds = np.asarray([float(item["val_seconds"]) for item in timings], dtype=np.float64)
    return {
        "epochs_completed": float(len(timings)),
        "total_training_seconds": float(epoch_seconds.sum()),
        "mean_epoch_seconds": float(epoch_seconds.mean()),
        "std_epoch_seconds": float(epoch_seconds.std()),
        "mean_train_seconds": float(train_seconds.mean()),
        "mean_val_seconds": float(val_seconds.mean()),
        "max_epoch_seconds": float(epoch_seconds.max()),
        "min_epoch_seconds": float(epoch_seconds.min()),
    }


def build_model_config(cfg: dict[str, Any], manifest_path: str | Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    组合模型配置 / Build model configuration with inferred input dimensions.

    输入维度由数据自动推断，其余超参数来自 YAML。
    Input dimensions are inferred from data, while the rest comes from YAML.
    """
    dims = infer_feature_dims(manifest_path, records)
    model_cfg = copy.deepcopy(cfg["model"])
    model_cfg["speech_dim"] = dims["speech_dim"]
    model_cfg["text_dim"] = dims["text_dim"]
    return model_cfg


def train_single_fold(
    cfg: dict[str, Any],
    manifest_path: str | Path,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    output_dir: Path,
    device: torch.device,
    val_manifest_path: str | Path | None = None,
) -> dict[str, float]:
    """
    训练一个 fold / Train one fold.

    这个函数对应第二阶段中的一次训练-验证流程。
    This function corresponds to one train/validation run in Stage 2.
    """
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    model_cfg = build_model_config(cfg, manifest_path, train_records or val_records)
    model = ACDSSRNet(**model_cfg).to(device)

    train_loader = make_loader(
        manifest_path=manifest_path,
        records=train_records,
        batch_size=train_cfg["batch_size"],
        max_segments=data_cfg["max_segments"],
        num_workers=data_cfg["num_workers"],
        shuffle=True,
    )
    val_loader = make_loader(
        manifest_path=val_manifest_path or manifest_path,
        records=val_records,
        batch_size=train_cfg["batch_size"],
        max_segments=data_cfg["max_segments"],
        num_workers=data_cfg["num_workers"],
        shuffle=False,
    )

    optimizer = AdamW(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(train_cfg["amp"]) and device.type == "cuda")
    monitor_key = str(train_cfg["monitor"])
    monitor_mode = "min" if "loss" in monitor_key.lower() else "max"
    stopper = EarlyStopping(patience=int(train_cfg["patience"]), mode=monitor_mode)
    history: list[dict[str, Any]] = []
    best_ckpt = output_dir / "best_model.pt"

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        epoch_start = time.perf_counter()
        train_start = time.perf_counter()
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            amp=bool(train_cfg["amp"]),
        )
        train_seconds = time.perf_counter() - train_start
        val_start = time.perf_counter()
        val_metrics = evaluate(model=model, loader=val_loader, device=device, amp=bool(train_cfg["amp"]))
        val_seconds = time.perf_counter() - val_start
        epoch_seconds = time.perf_counter() - epoch_start
        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "timing": {
                "train_seconds": train_seconds,
                "val_seconds": val_seconds,
                "epoch_seconds": epoch_seconds,
            },
        }
        history.append(epoch_record)
        print(
            f"[Stage 2] epoch={epoch:03d} "
            f"train_f1w={train_metrics.get('f1_weighted', 0.0):.4f} "
            f"val_f1w={val_metrics.get('f1_weighted', 0.0):.4f} "
            f"val_loss={val_metrics.get('loss_total', 0.0):.4f} "
            f"train_s={train_seconds:.2f} "
            f"val_s={val_seconds:.2f}"
        )

        is_better = stopper.best is None or (
            val_metrics[monitor_key] < stopper.best if stopper.mode == "min" else val_metrics[monitor_key] > stopper.best
        )
        if is_better:
            save_checkpoint(best_ckpt, model, optimizer, epoch, val_metrics, cfg)

        if stopper.step(val_metrics[monitor_key]):
            print(f"[Stage 2] Early stopping triggered at epoch {epoch}.")
            break

    dump_json(output_dir / "history.json", history)
    timing_summary = summarize_epoch_timings(history)
    if timing_summary:
        dump_json(output_dir / "timing_summary.json", timing_summary)
    best_payload = load_checkpoint(best_ckpt, map_location=device)
    model.load_state_dict(best_payload["model_state_dict"])
    final_metrics = evaluate(model=model, loader=val_loader, device=device, amp=bool(train_cfg["amp"]))
    dump_json(output_dir / "metrics.json", final_metrics)
    return final_metrics


def run_cross_validation(cfg: dict[str, Any], base_dir: Path, output_dir: Path, device: torch.device, target_fold: int | None) -> None:
    """运行第二阶段 k 折交叉验证 / Run Stage 2 k-fold cross-validation."""
    manifest_path = require_existing_path(resolve_from(base_dir, cfg["data"]["manifest"]), "Stage 2 manifest", DATASET_HINT)
    records = load_manifest(manifest_path)
    folds = build_folds(records, num_folds=int(cfg["training"]["num_folds"]), seed=int(cfg["seed"]))
    if target_fold is not None and (target_fold < 0 or target_fold >= len(folds)):
        raise ValueError(f"Requested fold index {target_fold} is out of range for {len(folds)} folds.")
    fold_metrics: list[dict[str, float]] = []
    single_fold_mode = len(folds) == 1 and target_fold is None

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        if target_fold is not None and fold_idx != target_fold:
            continue
        print(f"\n===== Stage 2 Fold {fold_idx} =====")
        fold_dir = ensure_dir(output_dir if single_fold_mode else output_dir / f"fold_{fold_idx:02d}")
        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]
        metrics = train_single_fold(cfg, manifest_path, train_records, val_records, fold_dir, device)
        fold_metrics.append(metrics)
        print(f"[Stage 2] fold={fold_idx} best_metrics={metrics}")

    if fold_metrics:
        summary = summarize_folds(fold_metrics)
        dump_json(output_dir / "cv_summary.json", summary)
        print("\n[Stage 2] Cross-validation summary:")
        for key, stats in summary.items():
            print(f"{key}: mean={stats['mean']:.4f}, std={stats['std']:.4f}")


def run_train_val(cfg: dict[str, Any], base_dir: Path, output_dir: Path, device: torch.device) -> None:
    """运行第二阶段显式 train/val 清单模式 / Run Stage 2 explicit train/val manifest mode."""
    train_manifest = require_existing_path(resolve_from(base_dir, cfg["data"]["train_manifest"]), "Stage 2 train manifest", DATASET_HINT)
    val_manifest = require_existing_path(resolve_from(base_dir, cfg["data"]["val_manifest"]), "Stage 2 validation manifest", DATASET_HINT)
    train_records = load_manifest(train_manifest)
    val_records = load_manifest(val_manifest)
    metrics = train_single_fold(cfg, train_manifest, train_records, val_records, output_dir, device, val_manifest_path=val_manifest)
    dump_json(output_dir / "train_val_metrics.json", metrics)
    print(metrics)


def main() -> None:
    """脚本主入口 / Main script entrypoint."""
    args = parse_args()
    config_path = require_existing_path(Path(args.config).resolve(), "Stage 2 config", CONFIG_HINT)
    cfg = load_yaml(config_path)
    set_seed(int(cfg["seed"]))

    device_name = args.device or cfg.get("device", "cuda")
    device = resolve_device(device_name)
    output_dir = ensure_dir(Path(args.output_dir).resolve())
    dump_json(output_dir / "resolved_config.json", cfg)

    base_dir = config_path.parent.parent if config_path.parent.name == "configs" else Path.cwd()

    if "train_manifest" in cfg["data"] and "val_manifest" in cfg["data"]:
        run_train_val(cfg, base_dir, output_dir, device)
    else:
        run_cross_validation(cfg, base_dir, output_dir, device, args.fold)


if __name__ == "__main__":
    main()
