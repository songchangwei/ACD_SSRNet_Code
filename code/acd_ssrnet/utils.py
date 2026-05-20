from __future__ import annotations

"""通用工具函数 / Shared utility helpers."""

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """固定随机种子 / Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在 / Create a directory if it does not exist."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置 / Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_json(path: str | Path, payload: Any) -> None:
    """将对象写成 JSON / Serialize an object to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def missing_path_message(path: str | Path, label: str, hint: str | None = None) -> str:
    """构造统一的缺失路径报错信息 / Build a consistent missing-path error message."""
    resolved = Path(path).resolve()
    message = f"{label} does not exist: {resolved}"
    if hint:
        message = f"{message}. {hint}"
    return message


def require_existing_path(path: str | Path, label: str, hint: str | None = None) -> Path:
    """校验路径存在并返回绝对路径 / Validate an existing path and return its absolute form."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(missing_path_message(resolved, label, hint))
    return resolved


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """解析绝对/相对路径 / Resolve absolute or base-relative paths."""
    p = Path(path)
    if p.is_absolute():
        return p
    if base_dir is None:
        return p.resolve()
    return (Path(base_dir) / p).resolve()


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """递归把 batch 中的张量搬到指定设备 / Recursively move tensors in a batch to a device."""
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        elif isinstance(value, dict):
            moved[key] = to_device(value, device)
        else:
            moved[key] = value
    return moved
