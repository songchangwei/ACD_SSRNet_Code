from __future__ import annotations

"""
数据读取与批处理工具 / Data loading and batching utilities.

该模块负责三件事：
1. 读取 JSONL 清单文件；
2. 读取每个样本对应的 .npz 片段级特征；
3. 将不同长度的通话样本补齐为同一批次张量。

This module is responsible for:
1. loading JSONL manifest files;
2. loading per-sample segment-level features from .npz files;
3. padding variable-length calls into batched tensors.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from torch.utils.data import Dataset

from .utils import resolve_path


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL 清单 / Load a JSONL manifest."""
    path = Path(path)
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def infer_feature_dims(manifest_path: str | Path, records: list[dict[str, Any]] | None = None) -> dict[str, int]:
    """
    从第一个样本推断输入维度 / Infer feature dimensions from the first sample.

    论文只规定了特征类型，没有强制固定维度，因此这里通过实际文件自动推断。
    The paper specifies feature types but not a single hard-coded dimension,
    so the implementation infers them directly from data.
    """
    records = records or load_manifest(manifest_path)
    if not records:
        raise ValueError("Manifest is empty.")
    base_dir = Path(manifest_path).resolve().parent
    sample = np.load(resolve_path(records[0]["npz_path"], base_dir), allow_pickle=False)
    return {
        "speech_dim": int(sample["speech_general"].shape[-1]),
        "text_dim": int(sample["text_general"].shape[-1]),
    }


class SegmentFeatureDataset(Dataset):
    """
    片段级特征数据集 / Dataset for segment-level multimodal features.

    每个样本代表一通完整热线通话，内部由若干句段组成。
    Each sample corresponds to one complete hotline call made of multiple segments.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        records: list[dict[str, Any]] | None = None,
        max_segments: int = 256,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.base_dir = self.manifest_path.parent
        self.records = records if records is not None else load_manifest(self.manifest_path)
        self.max_segments = max_segments

    def __len__(self) -> int:
        return len(self.records)

    def _load_npz(self, path: str | Path) -> dict[str, np.ndarray]:
        """读取单个 .npz 文件 / Load one feature archive."""
        with np.load(resolve_path(path, self.base_dir), allow_pickle=False) as npz:
            return {k: np.array(npz[k]) for k in npz.files}

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        sample = self._load_npz(record["npz_path"])

        def pick(*names: str) -> np.ndarray:
            # 兼容不同命名版本 / Support a few alternative key names.
            for name in names:
                if name in sample:
                    return sample[name]
            raise KeyError(f"Missing any of keys: {names}")

        speech = np.asarray(pick("speech_general"), dtype=np.float32)
        text = np.asarray(pick("text_general"), dtype=np.float32)
        emotion = np.asarray(pick("emotion"), dtype=np.float32)
        cognitive = np.asarray(pick("cognitive", "cognitive_distortion"), dtype=np.float32)
        emotion_labels = np.asarray(pick("emotion_labels", "emotion_label"), dtype=np.int64)
        cd_labels = np.asarray(pick("cd_labels", "cognitive_labels", "cognitive_label"), dtype=np.int64)

        length = min(
            speech.shape[0],
            text.shape[0],
            emotion.shape[0],
            cognitive.shape[0],
            emotion_labels.shape[0],
            cd_labels.shape[0],
            self.max_segments,
        )
        if length <= 0:
            raise ValueError(f"Sample {record.get('id', idx)} has zero usable length.")

        # 论文设置最大段长为 256，这里按配置截断。
        # The paper caps the sequence length; we apply the configurable truncation here.
        speech = speech[:length]
        text = text[:length]
        emotion = emotion[:length]
        cognitive = cognitive[:length]
        emotion_labels = emotion_labels[:length]
        cd_labels = cd_labels[:length]

        return {
            "id": record.get("id", str(idx)),
            "subject_id": record.get("subject_id", record.get("id", str(idx))),
            "label": float(record["label"]),
            "length": length,
            "speech_general": torch.from_numpy(speech),
            "text_general": torch.from_numpy(text),
            "emotion": torch.from_numpy(emotion),
            "cognitive": torch.from_numpy(cognitive),
            "emotion_labels": torch.from_numpy(emotion_labels),
            "cd_labels": torch.from_numpy(cd_labels),
        }


def pad_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """
    将变长样本补齐到同一长度 / Pad variable-length samples to one batch length.

    返回的 `mask` 用于后续：
    - 屏蔽 padding 位置；
    - 构图时去掉无效节点；
    - 计算损失时只统计真实句段。

    The returned `mask` is used to:
    - ignore padding positions;
    - remove invalid nodes during graph construction;
    - compute losses on real segments only.
    """
    max_len = max(item["length"] for item in batch)
    bsz = len(batch)
    speech_dim = batch[0]["speech_general"].shape[-1]
    text_dim = batch[0]["text_general"].shape[-1]

    speech = torch.zeros(bsz, max_len, speech_dim, dtype=torch.float32)
    text = torch.zeros(bsz, max_len, text_dim, dtype=torch.float32)
    emotion = torch.zeros(bsz, max_len, speech_dim, dtype=torch.float32)
    cognitive = torch.zeros(bsz, max_len, text_dim, dtype=torch.float32)
    emotion_labels = torch.full((bsz, max_len), fill_value=99, dtype=torch.long)
    cd_labels = torch.zeros((bsz, max_len), dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    labels = torch.zeros(bsz, dtype=torch.float32)
    lengths = torch.zeros(bsz, dtype=torch.long)
    ids: list[str] = []
    subject_ids: list[str] = []

    for i, item in enumerate(batch):
        n = item["length"]
        # 前 n 个位置是真实句段，后续位置为 padding。
        # The first n positions are valid segments; the rest are padding.
        speech[i, :n] = item["speech_general"]
        text[i, :n] = item["text_general"]
        emotion[i, :n] = item["emotion"]
        cognitive[i, :n] = item["cognitive"]
        emotion_labels[i, :n] = item["emotion_labels"]
        cd_labels[i, :n] = item["cd_labels"]
        mask[i, :n] = True
        labels[i] = item["label"]
        lengths[i] = n
        ids.append(item["id"])
        subject_ids.append(item["subject_id"])

    return {
        "ids": ids,
        "subject_ids": subject_ids,
        "labels": labels,
        "lengths": lengths,
        "mask": mask,
        "speech_general": speech,
        "text_general": text,
        "emotion": emotion,
        "cognitive": cognitive,
        "emotion_labels": emotion_labels,
        "cd_labels": cd_labels,
    }


def build_folds(records: list[dict[str, Any]], num_folds: int, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    构建交叉验证划分 / Build cross-validation folds.

    如果存在重复 subject_id，则优先做分组分层划分，避免同一个受试者
    同时出现在训练集和验证集中。
    If repeated subject IDs are found, grouped stratification is preferred to
    avoid leaking the same subject into both train and validation splits.
    """
    y = np.asarray([int(r["label"]) for r in records])
    if len(records) < 2:
        # 极小样本烟测：训练集和验证集复用同一个样本，保证代码链路可执行。
        # Tiny-sample debug mode: reuse the only sample for train and validation
        # so the engineering pipeline remains executable.
        idx = np.arange(len(records))
        return [(idx, idx)]

    label_counts = np.bincount(y) if y.size else np.asarray([], dtype=np.int64)
    nonzero_counts = label_counts[label_counts > 0]
    if len(nonzero_counts) < 2 or int(nonzero_counts.min()) < 2:
        # 当前真实自杀数据只有几条例子且可能只有正类。此时无法做严格分层 k 折，
        # 退化为可运行的 holdout；若仍不足，则复用全量数据做烟测验证。
        # The current real suicide examples may contain only positives. Strict
        # stratified k-fold is impossible, so we fall back to a runnable holdout.
        indices = np.arange(len(records))
        if len(records) < 4:
            return [(indices, indices)]
        train_idx, val_idx = train_test_split(indices, test_size=max(1, len(records) // 5), random_state=seed, shuffle=True)
        return [(np.asarray(train_idx), np.asarray(val_idx))]

    num_folds = min(int(num_folds), int(nonzero_counts.min()))
    num_folds = max(2, num_folds)
    groups = np.asarray([r.get("subject_id", r.get("id", str(i))) for i, r in enumerate(records)])
    if len(np.unique(groups)) < len(groups):
        splitter = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        return [(train_idx, val_idx) for train_idx, val_idx in splitter.split(np.zeros(len(records)), y, groups)]
    splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    return [(train_idx, val_idx) for train_idx, val_idx in splitter.split(np.zeros(len(records)), y)]
