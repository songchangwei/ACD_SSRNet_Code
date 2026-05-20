from __future__ import annotations

"""
ACD-SSRNet 主模型 / Main ACD-SSRNet model.

整体流程对应论文中的三个核心部分：
1. 特征投影与层级解耦；
2. 基于情感/认知先验的知识注入；
3. 多分支图注意力融合与二分类。

The overall forward path follows the three main blocks in the paper:
1. feature projection and hierarchical decoupling;
2. knowledge injection guided by affective/cognitive priors;
3. multi-branch graph attention fusion and binary classification.
"""

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from .layers import (
    CrossAttentionBlock,
    FeatureProjector,
    GraphBranch,
    build_graph_adjacency,
)
from .losses import classification_loss, cosine_sequence_loss, orthogonal_loss


@dataclass
class ModelConfig:
    """模型超参数配置 / Hyper-parameter container for the model."""

    speech_dim: int
    text_dim: int
    hidden_dim: int = 256
    graph_hidden_dim: int = 256
    num_heads: int = 4
    dropout: float = 0.3
    lambda_cls: float = 1.0
    lambda_dec: float = 1.0
    lambda_rec: float = 1.0
    # 中文：以下开关服务论文消融实验。默认全为 True 或 paper，表示完整 ACD-SSRNet。
    # English: The following switches are for paper ablations. Defaults reproduce the full ACD-SSRNet.
    use_affective_features: bool = True
    use_cognitive_features: bool = True
    use_knowledge_injection: bool = True
    use_graph_attention: bool = True
    graph_topology: str = "paper"
    use_ortho_loss: bool = True
    use_consistency_loss: bool = True
    use_private_ortho_loss: bool = True
    use_intra_ortho_loss: bool = True
    use_reconstruction_loss: bool = True


class ACDSSRNet(nn.Module):
    """论文模型的工程化实现 / Engineering implementation of the paper model."""

    def __init__(self, **kwargs: Any):
        super().__init__()
        self.config = ModelConfig(**kwargs)
        c = self.config

        # 四路输入先映射到统一隐空间，便于后续共享计算图。
        # Project all four feature streams into a shared hidden space first.
        self.speech_proj = FeatureProjector(c.speech_dim, c.hidden_dim, dropout=c.dropout)
        self.text_proj = FeatureProjector(c.text_dim, c.hidden_dim, dropout=c.dropout)
        self.emotion_proj = FeatureProjector(c.speech_dim, c.hidden_dim, dropout=c.dropout)
        self.cognitive_proj = FeatureProjector(c.text_dim, c.hidden_dim, dropout=c.dropout)

        # 第一层：域特定特征细化编码。
        # Layer 1: refine domain-specific affective and cognitive features.
        self.emotion_encoder = FeatureProjector(c.hidden_dim, c.hidden_dim, dropout=c.dropout)
        self.cognitive_encoder = FeatureProjector(c.hidden_dim, c.hidden_dim, dropout=c.dropout)

        # 第二层：跨模态共享/私有编码。
        # Layer 2: cross-modal shared/private encoders.
        self.shared_encoder = FeatureProjector(c.hidden_dim, c.hidden_dim, dropout=c.dropout)
        self.speech_private_encoder = FeatureProjector(c.hidden_dim, c.hidden_dim, dropout=c.dropout)
        self.text_private_encoder = FeatureProjector(c.hidden_dim, c.hidden_dim, dropout=c.dropout)

        # 双向交叉注意力用于知识注入。
        # Bidirectional cross-attention blocks for prior-guided knowledge injection.
        self.cross_attn_s = CrossAttentionBlock(c.hidden_dim, num_heads=c.num_heads, dropout=c.dropout)
        self.cross_attn_t = CrossAttentionBlock(c.hidden_dim, num_heads=c.num_heads, dropout=c.dropout)

        # 自适应门控决定“先验知识”和“通用私有表示”的融合权重。
        # Adaptive gates balance prior-driven features and generic private features.
        self.gate_s = nn.Sequential(nn.Linear(c.hidden_dim, c.hidden_dim), nn.Sigmoid())
        self.gate_t = nn.Sequential(nn.Linear(c.hidden_dim, c.hidden_dim), nn.Sigmoid())

        # 重建器约束编码后特征仍能恢复原始语义。
        # Reconstruction heads regularize the encoders to preserve source semantics.
        self.decoder_s = nn.Sequential(
            nn.Linear(c.hidden_dim * 2, c.hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.hidden_dim, c.hidden_dim),
        )
        self.decoder_t = nn.Sequential(
            nn.Linear(c.hidden_dim * 2, c.hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.hidden_dim, c.hidden_dim),
        )

        # 四个图分支分别建模：
        # 1) 语音私有 2) 文本私有 3) 语音共享 4) 文本共享
        # Four graph branches model:
        # 1) speech-private 2) text-private 3) speech-shared 4) text-shared.
        self.branch_s_private = GraphBranch(c.hidden_dim, c.graph_hidden_dim, dropout=c.dropout)
        self.branch_t_private = GraphBranch(c.hidden_dim, c.graph_hidden_dim, dropout=c.dropout)
        self.branch_s_shared = GraphBranch(c.hidden_dim, c.graph_hidden_dim, dropout=c.dropout)
        self.branch_t_shared = GraphBranch(c.hidden_dim, c.graph_hidden_dim, dropout=c.dropout)

        # 最终分类器接收四个图分支拼接后的全局表示。
        # The final classifier consumes the concatenated pooled graph features.
        self.classifier = nn.Sequential(
            nn.Linear(c.graph_hidden_dim * 4, c.graph_hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.graph_hidden_dim, 1),
        )

    def get_config(self) -> dict[str, Any]:
        return asdict(self.config)

    def _masked(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """将 padding 位置清零 / Zero out padded positions."""
        return x * mask.unsqueeze(-1)

    def _branch_forward(
        self,
        branch: GraphBranch,
        x: torch.Tensor,
        adj: torch.Tensor,
        mask: torch.Tensor,
        return_interpretability: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | dict[str, torch.Tensor | None] | None] | None]:
        """
        运行一个图分支并按需返回中间节点/注意力信息。

        中文：
        完整模型中，分支会执行输入投影、两层 dense GAT 和 masked mean pooling。
        当 `use_graph_attention=False` 时，GraphBranch 内部会跳过 GAT，仅保留投影和池化，
        这是论文“无图注意力”消融实验的实现路径。

        English:
        In the full model, a branch applies input projection, two dense GAT
        layers, and masked mean pooling. When `use_graph_attention=False`,
        GraphBranch skips GAT and keeps only projection plus pooling, which is
        the implementation path for the no-graph-attention ablation.
        """
        out = branch(
            x,
            adj,
            mask,
            use_gat=self.config.use_graph_attention,
            return_details=return_interpretability,
        )
        if return_interpretability:
            details = out
            assert isinstance(details, dict)
            pooled = details["pooled"]
            assert torch.is_tensor(pooled)
            return pooled, details
        assert torch.is_tensor(out)
        return out, None

    def forward(
        self,
        speech_general: torch.Tensor,
        text_general: torch.Tensor,
        emotion: torch.Tensor,
        cognitive: torch.Tensor,
        emotion_labels: torch.Tensor,
        cd_labels: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        return_interpretability: bool = False,
    ) -> dict[str, Any]:
        c = self.config

        # 先屏蔽 padding 位置，避免无效节点污染后续解耦与图学习。
        # Zero out padded positions before decoupling and graph learning.
        speech_general = self._masked(speech_general, mask)
        text_general = self._masked(text_general, mask)
        emotion = self._masked(emotion, mask)
        cognitive = self._masked(cognitive, mask)

        # 四路输入投影到统一隐空间。
        # Project four input streams to a unified hidden space.
        speech_proj = self.speech_proj(speech_general)
        text_proj = self.text_proj(text_general)
        emotion_proj = self.emotion_proj(emotion)
        cognitive_proj = self.cognitive_proj(cognitive)
        if not c.use_affective_features:
            # 中文：情感先验消融，只移除 Emotion2Vec 分支，不改变输入维度和训练流程。
            # English: Affective-prior ablation removes the Emotion2Vec stream while preserving tensor shapes.
            emotion_proj = torch.zeros_like(emotion_proj)
        if not c.use_cognitive_features:
            # 中文：认知歪曲先验消融，只移除 CD-RoBERTa 表征，不影响通用文本特征。
            # English: Cognitive-prior ablation removes CD-RoBERTa features but keeps general text features.
            cognitive_proj = torch.zeros_like(cognitive_proj)
        graph_emotion_labels = emotion_labels
        graph_cd_labels = cd_labels
        if not c.use_affective_features:
            # 中文：关闭情感先验时，图构建也不能继续使用情感标签；唯一标签只保留时间边和自环。
            # English: When affective priors are disabled, graph construction must not reuse emotion labels.
            # 中文：这里给每个真实片段一个互不相同的标签，使“同情感标签连边”条件永远不成立。
            # English: Each segment receives a unique label so "same emotion" edges cannot be created.
            unique_labels = torch.arange(emotion_labels.shape[1], device=emotion_labels.device).unsqueeze(0)
            graph_emotion_labels = unique_labels.expand_as(emotion_labels)
        if not c.use_cognitive_features:
            # 中文：关闭认知先验时，图构建也不能继续使用认知标签；唯一负标签去除认知诱导边。
            # English: Unique negative labels prevent cognitive-prior edges from leaking into graph construction.
            # 中文：使用负数可避免 text_private 分支中的 `cd_label == 1` 条件被触发。
            # English: Negative labels prevent the text_private branch condition `cd_label == 1` from firing.
            unique_cd = -torch.arange(cd_labels.shape[1], device=cd_labels.device).unsqueeze(0) - 1
            graph_cd_labels = unique_cd.expand_as(cd_labels)

        # 域特定先验细化。
        # Refine domain-specific prior features.
        emotion_specific = self.emotion_encoder(emotion_proj)
        cognitive_specific = self.cognitive_encoder(cognitive_proj)

        # 提取共享表示与私有表示。
        # Extract shared and private representations for both modalities.
        speech_shared = self.shared_encoder(speech_proj)
        text_shared = self.shared_encoder(text_proj)
        speech_private = self.speech_private_encoder(speech_proj)
        text_private = self.text_private_encoder(text_proj)

        # 第一层正交约束：域特定 vs 域通用。
        # Layer-1 orthogonal constraint: domain-specific vs domain-general.
        ortho_loss = orthogonal_loss(emotion_specific, speech_proj, mask) + orthogonal_loss(
            cognitive_specific, text_proj, mask
        )
        if not c.use_ortho_loss:
            # 中文：第一层正交约束消融，保留前向表征但不计入损失。
            # English: Layer-1 orthogonality ablation keeps representations but removes this loss term.
            ortho_loss = speech_proj.new_tensor(0.0)

        # 知识注入：先验特征与模态私有特征做双向交叉注意力。
        # Knowledge injection: bidirectional cross-attention between priors and private streams.
        speech_from_prior = self.cross_attn_s(emotion_specific, speech_private, mask)
        speech_from_private = self.cross_attn_s(speech_private, emotion_specific, mask)
        text_from_prior = self.cross_attn_t(cognitive_specific, text_private, mask)
        text_from_private = self.cross_attn_t(text_private, cognitive_specific, mask)
        if not c.use_knowledge_injection:
            # 中文：知识注入消融时，直接使用私有编码器输出，关闭先验到私有流的交叉注意力路径。
            # English: The no-knowledge-injection ablation bypasses prior-to-private cross-attention.
            speech_from_prior = speech_private
            speech_from_private = speech_private
            text_from_prior = text_private
            text_from_private = text_private

        # 门控融合控制两条交叉路径的占比。
        # Gates decide how much to keep from the two cross-attention directions.
        gate_s = self.gate_s(speech_proj)
        gate_t = self.gate_t(text_proj)
        speech_private_refined = gate_s * speech_from_prior + (1.0 - gate_s) * speech_from_private
        text_private_refined = gate_t * text_from_prior + (1.0 - gate_t) * text_from_private
        speech_private_refined = self._masked(speech_private_refined, mask)
        text_private_refined = self._masked(text_private_refined, mask)

        # 第二层解耦损失：共享一致性 + 私有正交 + 模态内正交。
        # Layer-2 decoupling losses: shared consistency + private orthogonality + intra-modal orthogonality.
        consist_loss = cosine_sequence_loss(speech_shared, text_shared, mask)
        priv_ortho_loss = orthogonal_loss(speech_private_refined, text_private_refined, mask)
        intra_ortho_loss = orthogonal_loss(speech_shared, speech_private_refined, mask) + orthogonal_loss(
            text_shared, text_private_refined, mask
        )
        if not c.use_consistency_loss:
            # 中文：共享表示一致性损失消融。
            # English: Shared-representation consistency loss ablation.
            consist_loss = speech_proj.new_tensor(0.0)
        if not c.use_private_ortho_loss:
            # 中文：语音/文本私有表示正交损失消融。
            # English: Speech/text private-representation orthogonality ablation.
            priv_ortho_loss = speech_proj.new_tensor(0.0)
        if not c.use_intra_ortho_loss:
            # 中文：同一模态内共享-私有解耦损失消融。
            # English: Intra-modal shared-private decoupling loss ablation.
            intra_ortho_loss = speech_proj.new_tensor(0.0)

        # 重建损失保证编码后没有丢掉过多原始信息。
        # Reconstruction loss preserves recoverable information from the source streams.
        recon_s = self.decoder_s(torch.cat([speech_shared, speech_private_refined], dim=-1))
        recon_t = self.decoder_t(torch.cat([text_shared, text_private_refined], dim=-1))
        rec_loss = cosine_sequence_loss(recon_s, speech_proj, mask) + cosine_sequence_loss(recon_t, text_proj, mask)
        if not c.use_reconstruction_loss:
            # 中文：重构约束消融，仍计算前向表示，但该项不贡献训练目标。
            # English: Reconstruction-loss ablation keeps the forward graph unchanged but removes the objective term.
            rec_loss = speech_proj.new_tensor(0.0)

        # 按论文规则为四个分支分别构图。
        # Build four graph topologies according to the paper rules.
        # 中文：图拓扑由 `graph_topology` 控制，默认 paper 表示论文中的分支特异图规则；
        # temporal_only / fully_connected / self_loop_only 等取值用于图结构消融。
        # English: `graph_topology` controls topology. The default `paper` uses
        # branch-specific paper rules; temporal_only / fully_connected / self_loop_only are ablation variants.
        adj_s_private = build_graph_adjacency(
            graph_emotion_labels, graph_cd_labels, mask, "speech_private", c.graph_topology
        )
        adj_t_private = build_graph_adjacency(
            graph_emotion_labels, graph_cd_labels, mask, "text_private", c.graph_topology
        )
        adj_s_shared = build_graph_adjacency(
            graph_emotion_labels, graph_cd_labels, mask, "speech_shared", c.graph_topology
        )
        adj_t_shared = build_graph_adjacency(
            graph_emotion_labels, graph_cd_labels, mask, "text_shared", c.graph_topology
        )

        # 图学习后对每个分支做全局池化。
        # Each graph branch performs message passing followed by global pooling.
        g_s_private, d_s_private = self._branch_forward(
            self.branch_s_private, speech_private_refined, adj_s_private, mask, return_interpretability
        )
        g_t_private, d_t_private = self._branch_forward(
            self.branch_t_private, text_private_refined, adj_t_private, mask, return_interpretability
        )
        g_s_shared, d_s_shared = self._branch_forward(
            self.branch_s_shared, speech_shared, adj_s_shared, mask, return_interpretability
        )
        g_t_shared, d_t_shared = self._branch_forward(
            self.branch_t_shared, text_shared, adj_t_shared, mask, return_interpretability
        )

        # 四个图分支特征拼接后进入分类头。
        # Concatenate four pooled graph features and classify the call.
        fused = torch.cat([g_s_private, g_t_private, g_s_shared, g_t_shared], dim=-1)
        logits = self.classifier(fused).squeeze(-1)

        # 总损失 = 分类损失 + 解耦损失 + 重建损失。
        # Total loss = classification + decoupling + reconstruction.
        cls_loss = classification_loss(logits, labels) if labels is not None else logits.new_tensor(0.0)
        dec_loss = ortho_loss + consist_loss + priv_ortho_loss + intra_ortho_loss
        total_loss = c.lambda_cls * cls_loss + c.lambda_dec * dec_loss + c.lambda_rec * rec_loss

        result = {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "losses": {
                "cls": cls_loss,
                "dec": dec_loss,
                "rec": rec_loss,
                "ortho": ortho_loss,
                "consist": consist_loss,
                "priv_ortho": priv_ortho_loss,
                "intra_ortho": intra_ortho_loss,
                "total": total_loss,
            },
            "branches": {
                "speech_private": g_s_private,
                "text_private": g_t_private,
                "speech_shared": g_s_shared,
                "text_shared": g_t_shared,
            },
        }
        if return_interpretability:
            # 中文：导出分支节点表示、邻接矩阵与注意力权重，供 explain_predictions.py 生成论文可解释性表格。
            # English: Export branch nodes, adjacency, and attention for paper-ready interpretability tables.
            result["interpretability"] = {
                "adjacency": {
                    "speech_private": adj_s_private,
                    "text_private": adj_t_private,
                    "speech_shared": adj_s_shared,
                    "text_shared": adj_t_shared,
                },
                "branch_details": {
                    "speech_private": d_s_private,
                    "text_private": d_t_private,
                    "speech_shared": d_s_shared,
                    "text_shared": d_t_shared,
                },
                "config": {
                    "use_graph_attention": c.use_graph_attention,
                    "graph_topology": c.graph_topology,
                },
            }
        return result
