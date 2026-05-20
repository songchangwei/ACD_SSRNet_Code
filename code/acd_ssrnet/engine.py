from __future__ import annotations

"""
训练与评估引擎 / Training and evaluation engine.

这里集中放置：
- 指标计算
- 单 epoch 训练
- 验证/评估
- early stopping
- checkpoint 保存与加载

This module centralizes:
- metric computation
- one-epoch training
- validation/evaluation
- early stopping
- checkpoint save/load logic
"""

from pathlib import Path
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import ACDSSRNet
from .utils import to_device


def make_autocast_context(device: torch.device, enabled: bool):
    """Return an autocast context only when CUDA AMP is actually enabled."""
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda", enabled=True)
    return nullcontext()


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """根据概率输出计算分类指标 / Compute classification metrics from probabilities."""
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if len(np.unique(y_true)) < 2:
        metrics["auc"] = float("nan")
        return metrics
    try:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics["auc"] = float("nan")
    return metrics


def mean_dict(values: list[dict[str, float]]) -> dict[str, float]:
    """对同名标量字典逐项求平均 / Mean-reduce a list of scalar dictionaries."""
    if not values:
        return {}
    keys = values[0].keys()
    return {k: float(np.mean([v[k] for v in values])) for k in keys}


def train_one_epoch(
    model: ACDSSRNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Any,
    amp: bool = True,
) -> dict[str, float]:
    """
    训练一个 epoch / Train one epoch.

    返回值同时包含：
    - 预测指标
    - 各类损失的均值

    The return value includes:
    - prediction metrics
    - averaged loss terms
    """
    model.train()
    losses: list[dict[str, float]] = []
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for batch in tqdm(loader, desc="train", leave=False):
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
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

        if scaler.is_enabled():
            # AMP 模式下用 GradScaler 保护数值稳定性。
            # In AMP mode, GradScaler helps maintain numerical stability.
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        losses.append({k: float(v.detach().cpu()) for k, v in out["losses"].items()})
        probs.append(out["probs"].detach().cpu().numpy())
        labels.append(batch["labels"].detach().cpu().numpy())

    y_true = np.concatenate(labels) if labels else np.array([])
    y_prob = np.concatenate(probs) if probs else np.array([])
    metrics = compute_metrics(y_true, y_prob) if len(y_true) else {}
    metrics.update({f"loss_{k}": v for k, v in mean_dict(losses).items()})
    return metrics


@torch.no_grad()
def evaluate(
    model: ACDSSRNet,
    loader: DataLoader,
    device: torch.device,
    amp: bool = True,
) -> dict[str, float]:
    """在验证集或测试集上评估 / Evaluate on a validation or test loader."""
    model.eval()
    losses: list[dict[str, float]] = []
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for batch in tqdm(loader, desc="eval", leave=False):
        batch = to_device(batch, device)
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
        losses.append({k: float(v.detach().cpu()) for k, v in out["losses"].items()})
        probs.append(out["probs"].detach().cpu().numpy())
        labels.append(batch["labels"].detach().cpu().numpy())

    y_true = np.concatenate(labels) if labels else np.array([])
    y_prob = np.concatenate(probs) if probs else np.array([])
    metrics = compute_metrics(y_true, y_prob) if len(y_true) else {}
    metrics.update({f"loss_{k}": v for k, v in mean_dict(losses).items()})
    return metrics


class EarlyStopping:
    """简单 early stopping 实现 / Minimal early stopping helper."""

    def __init__(self, patience: int = 10, mode: str = "max"):
        self.patience = patience
        self.mode = mode
        self.best: float | None = None
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        if self.best is None:
            self.best = value
            return False
        improved = value > self.best if self.mode == "max" else value < self.best
        if improved:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def save_checkpoint(
    path: str | Path,
    model: ACDSSRNet,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: dict[str, float],
    config: dict[str, Any],
) -> None:
    """保存 checkpoint / Save a training checkpoint."""
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "model_config": model.get_config(),
        "metrics": metrics,
        "config": config,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """读取 checkpoint / Load a saved checkpoint."""
    return torch.load(path, map_location=map_location)


def load_model_from_checkpoint(path: str | Path, device: torch.device) -> ACDSSRNet:
    """从 checkpoint 直接恢复模型 / Restore a model directly from a checkpoint."""
    ckpt = load_checkpoint(path, map_location=device)
    model = ACDSSRNet(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model
