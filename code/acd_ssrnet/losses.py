from __future__ import annotations

"""损失函数定义 / Loss function definitions."""

import torch
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """只在有效位置上求均值 / Compute the mean over valid positions only."""
    if mask is None:
        return x.mean()
    mask_f = mask.float()
    while mask_f.dim() < x.dim():
        mask_f = mask_f.unsqueeze(-1)
    denom = mask_f.sum().clamp_min(1.0)
    return (x * mask_f).sum() / denom


def cosine_sequence_loss(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """基于余弦相似度的序列对齐损失 / Cosine-similarity loss for aligned sequences."""
    sim = F.cosine_similarity(a, b, dim=-1)
    return 1.0 - masked_mean(sim, mask)


def orthogonal_loss(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Hadamard 乘积形式的正交约束 / Orthogonality regularizer via elementwise product."""
    prod = (a * b).pow(2).sum(dim=-1)
    return masked_mean(prod, mask)


def classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """二分类 BCE 损失 / Binary cross-entropy loss for call-level classification."""
    return F.binary_cross_entropy_with_logits(logits, labels.float())
