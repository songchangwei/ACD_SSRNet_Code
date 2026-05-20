from __future__ import annotations

"""
核心网络层定义 / Core neural network layers.

这里实现了：
1. 特征投影层；
2. 交叉注意力块；
3. 自包含的 dense GAT；
4. 按论文规则构建邻接矩阵的函数。

This module implements:
1. feature projection layers;
2. cross-attention blocks;
3. a self-contained dense GAT;
4. adjacency construction rules described in the paper.
"""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


class FeatureProjector(nn.Module):
    """轻量级投影器 / Lightweight projector used throughout the model."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttentionBlock(nn.Module):
    """
    双向知识注入里使用的交叉注意力块 / Cross-attention block used for knowledge injection.

    query 表示当前待更新的特征流；
    context 表示提供补充信息的特征流。
    query is the stream being updated;
    context is the stream providing complementary information.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # PyTorch 的 key_padding_mask 中 True 代表“需要忽略”。
        # In PyTorch, True in key_padding_mask means "ignore this position".
        key_padding_mask = None if mask is None else ~mask
        attn_out, _ = self.attn(
            query=query,
            key=context,
            value=context,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(query + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        return x


class DenseGATLayer(nn.Module):
    """
    稠密图注意力层 / Dense graph attention layer.

    这里没有依赖 PyG，而是直接在 dense adjacency 上完成打分和聚合，
    便于仓库保持轻量、自包含。
    This avoids depending on PyG and keeps the repository self-contained.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3, negative_slope: float = 0.2):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(out_dim))
        self.attn_dst = nn.Parameter(torch.empty(out_dim))
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.normal_(self.attn_src, mean=0.0, std=0.1)
        nn.init.normal_(self.attn_dst, mean=0.0, std=0.1)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x: [B, N, D]
        # B = batch size, N = number of segments/nodes, D = feature dimension.
        bsz, n_nodes, _ = x.shape
        h = self.linear(x)
        # 中文：dense GAT 使用源节点和目标节点两个可学习向量分别打分，再相加得到边注意力 logits。
        # English: Dense GAT scores source and target nodes with two learnable vectors and sums them into edge logits.
        src = (h * self.attn_src).sum(dim=-1)
        dst = (h * self.attn_dst).sum(dim=-1)
        scores = self.leaky_relu(src.unsqueeze(2) + dst.unsqueeze(1))

        # 为每个节点添加自环 / Add self-loops to every node.
        eye = torch.eye(n_nodes, device=x.device, dtype=torch.bool).unsqueeze(0)
        adj = adj.bool() | eye
        if mask is not None:
            # padding 位置不能参与消息传递。
            # Padding positions must not send or receive messages.
            node_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
            adj = adj & node_mask

        scores = scores.masked_fill(~adj, float("-inf"))
        alpha = torch.softmax(scores, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0, posinf=0.0, neginf=0.0)
        alpha = self.dropout(alpha)
        out = torch.matmul(alpha, h)
        if mask is not None:
            out = out * mask.unsqueeze(-1)
        if return_attention:
            # 中文：alpha[i, j] 表示节点 i 聚合节点 j 信息时的注意力权重，用于片段级可解释性分析。
            # English: alpha[i, j] is the attention weight used when node i aggregates information from node j.
            return out, alpha
        return out


class DenseGATStack(nn.Module):
    """两层 GAT 堆叠 / Two-layer GAT stack followed by masked pooling."""

    def __init__(self, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.gat1 = DenseGATLayer(hidden_dim, hidden_dim, dropout=dropout)
        self.gat2 = DenseGATLayer(hidden_dim, hidden_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | dict[str, torch.Tensor | None]]:
        # 中文：解释性分析需要同时取两层 GAT 的注意力，因此通过 return_details 控制额外输出。
        # English: Interpretability requires attention from both GAT layers, so return_details controls extra outputs.
        if return_details:
            x, alpha1 = self.gat1(x, adj, mask, return_attention=True)
        else:
            x = self.gat1(x, adj, mask)
            alpha1 = None
        x = F.elu(x)
        x = self.dropout(x)
        if return_details:
            x, alpha2 = self.gat2(x, adj, mask, return_attention=True)
        else:
            x = self.gat2(x, adj, mask)
            alpha2 = None
        x = F.elu(x)
        x = self.dropout(x)
        if mask is None:
            pooled = x.mean(dim=1)
            if return_details:
                return {
                    "pooled": pooled,
                    "nodes": x,
                    "attention": {
                        "layer1": alpha1,
                        "layer2": alpha2,
                    },
                }
            return pooled
        # 只对真实节点做平均池化 / Pool only over valid nodes.
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1).to(x.dtype)
        pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / denom
        if return_details:
            return {
                "pooled": pooled,
                "nodes": x,
                "attention": {
                    "layer1": alpha1,
                    "layer2": alpha2,
                },
            }
        return pooled


def build_graph_adjacency(
    emotion_labels: torch.Tensor,
    cd_labels: torch.Tensor,
    mask: torch.Tensor,
    branch: str,
    topology: str = "paper",
) -> torch.Tensor:
    """
    按论文规则构建 dense 邻接矩阵 / Build the dense adjacency matrix described in the paper.

    emotion_labels: [B, N], 情感标签，取值 {-1, 0, 1}，padding 为 99
    cd_labels: [B, N], 认知歪曲标签，取值 {0, 1}
    mask: [B, N], 有效位置掩码

    中文：
    `topology="paper"` 时使用论文中的分支特异规则：
    - speech_private: 同情感标签或时间相邻；
    - text_private: 两端均为认知歪曲片段或时间相邻；
    - shared branches: 正向干净模式、负向歪曲模式或时间相邻。
    其它 topology 是图结构消融基线。

    English:
    With `topology="paper"`, branch-specific paper rules are used:
    - speech_private: same emotion label or temporal neighbors;
    - text_private: both endpoints distorted or temporal neighbors;
    - shared branches: positive-clean pattern, negative-distorted pattern, or temporal neighbors.
    Other topology values are graph-structure ablation baselines.
    """
    device = emotion_labels.device
    bsz, n_nodes = emotion_labels.shape
    idx = torch.arange(n_nodes, device=device)
    temporal = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().eq(1).unsqueeze(0).expand(bsz, -1, -1)
    valid = mask.unsqueeze(1) & mask.unsqueeze(2)

    emo_i = emotion_labels.unsqueeze(2)
    emo_j = emotion_labels.unsqueeze(1)
    cd_i = cd_labels.unsqueeze(2)
    cd_j = cd_labels.unsqueeze(1)

    topology = topology.lower()
    if topology in {"paper", "branch_specific", "original"}:
        pass
    elif topology in {"fully_connected", "complete"}:
        # 中文：完全图作为图结构消融基线，所有真实片段两两相连。
        # English: A complete graph baseline connects every pair of valid segments.
        return valid
    elif topology == "temporal_only":
        # 中文：只保留时间相邻边，用于验证情感/认知先验边的贡献。
        # English: Keep only temporal-neighbor edges to measure the value of prior-guided edges.
        return temporal & valid
    elif topology == "emotion_only":
        return emo_i.eq(emo_j) & valid
    elif topology == "cognitive_only":
        return cd_i.eq(cd_j) & valid
    elif topology in {"no_edges", "self_loop_only"}:
        # 中文：DenseGATLayer 内部自动加入自环，因此这里返回空的片段间边。
        # English: DenseGATLayer adds self-loops internally, so this removes inter-segment edges.
        return torch.zeros((bsz, n_nodes, n_nodes), device=device, dtype=torch.bool)
    else:
        raise ValueError(f"Unknown graph topology: {topology}")

    if branch == "speech_private":
        # 语音私有图：同情感标签 或 时间相邻。
        # Speech-private graph: same emotion label or temporal neighbors.
        same = emo_i.eq(emo_j)
        adj = same | temporal
    elif branch == "text_private":
        # 文本私有图：都带认知歪曲标签 或 时间相邻。
        # Text-private graph: both distorted or temporally adjacent.
        same = cd_i.eq(1) & cd_j.eq(1)
        adj = same | temporal
    elif branch in {"speech_shared", "text_shared"}:
        # 共享图：两种 clinically guided pattern + 时间相邻。
        # Shared graphs: two clinically guided patterns plus temporal adjacency.
        positive_clean = emo_i.eq(1) & emo_j.eq(1) & cd_i.eq(0) & cd_j.eq(0)
        negative_distorted = emo_i.eq(-1) & emo_j.eq(-1) & cd_i.eq(1) & cd_j.eq(1)
        adj = positive_clean | negative_distorted | temporal
    else:
        raise ValueError(f"Unknown branch: {branch}")

    adj = adj & valid
    return adj


@dataclass
class BranchOutputs:
    """保留的结构化输出定义 / Reserved structured output container."""

    pooled: torch.Tensor
    nodes: torch.Tensor


class GraphBranch(nn.Module):
    """
    单个图分支 / One graph branch.

    先将输入投影到图隐藏维度，再交给两层 GAT。
    The branch first projects features to graph hidden size and then applies a two-layer GAT.
    """

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.input_proj = nn.Identity() if in_dim == hidden_dim else nn.Linear(in_dim, hidden_dim)
        self.stack = DenseGATStack(hidden_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        mask: torch.Tensor | None = None,
        use_gat: bool = True,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | dict[str, torch.Tensor | None] | None]:
        x = self.input_proj(x)
        if not use_gat:
            # 中文：图注意力消融时，保留投影层，只用 masked mean pooling 得到分支表示。
            # English: For the no-GAT ablation, keep projection and use masked mean pooling.
            if mask is None:
                pooled = x.mean(dim=1)
            else:
                denom = mask.sum(dim=1, keepdim=True).clamp_min(1).to(x.dtype)
                pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / denom
            if return_details:
                return {"pooled": pooled, "nodes": x, "attention": None}
            return pooled
        return self.stack(x, adj, mask, return_details=return_details)
