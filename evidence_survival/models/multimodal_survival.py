from __future__ import annotations

from typing import Any

import torch
from torch import nn


class EvidenceFusionSurvivalModel(nn.Module):
    def __init__(
        self,
        *,
        visual_dim: int,
        text_dim: int,
        structured_dim: int,
        spatial_dim: int,
        critic_dim: int,
        hidden_dim: int,
        num_time_intervals: int,
        dropout: float = 0.2,
        critic_attention_prior: float = 0.75,
        modalities: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        enabled = {
            "visual": True,
            "text": True,
            "structured": True,
            "spatial": True,
            "critic": True,
            **(modalities or {}),
        }
        self.modalities = enabled
        self.hidden_dim = hidden_dim
        self.critic_attention_prior = critic_attention_prior
        self.visual_proj = _projection(visual_dim, hidden_dim, dropout)
        self.text_proj = _projection(text_dim, hidden_dim, dropout)
        self.structured_proj = _projection(structured_dim, hidden_dim, dropout)
        self.spatial_proj = _projection(spatial_dim, hidden_dim, dropout)
        self.critic_proj = _projection(critic_dim, hidden_dim, dropout)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.attention_v = nn.Linear(hidden_dim, hidden_dim)
        self.attention_u = nn.Linear(hidden_dim, hidden_dim)
        self.attention_w = nn.Linear(hidden_dim, 1, bias=False)
        self.risk_contribution_head = nn.Linear(hidden_dim, 1)
        self.quality_head = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.patient_risk_head = nn.Linear(hidden_dim, 1)
        self.discrete_hazard_head = nn.Linear(hidden_dim, num_time_intervals)

    def encode_nodes(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        visual = self.visual_proj(batch["visual"])
        text = self.text_proj(batch["text"])
        structured = self.structured_proj(batch["structured"])
        spatial = self.spatial_proj(batch["spatial"])
        critic = self.critic_proj(batch["critic"])
        visual = visual if self.modalities["visual"] else torch.zeros_like(visual)
        text = text if self.modalities["text"] else torch.zeros_like(text)
        gate = self.gate(torch.cat([visual, text], dim=-1))
        node = gate * visual + (1.0 - gate) * text
        if self.modalities["structured"]:
            node = node + structured
        if self.modalities["spatial"]:
            node = node + spatial
        if self.modalities["critic"]:
            node = node + critic
        node = self.fusion(node)
        return {
            "node_embeddings": node,
            "visual_projected": visual,
            "text_projected": text,
            "fusion_gate": gate,
        }

    def aggregate(
        self,
        node_embeddings: torch.Tensor,
        mask: torch.Tensor,
        critic_reliability: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Each patient bag must contain at least one ROI.")
        attention_hidden = torch.tanh(self.attention_v(node_embeddings))
        attention_hidden = attention_hidden * torch.sigmoid(
            self.attention_u(node_embeddings)
        )
        logits = self.attention_w(attention_hidden).squeeze(-1)
        if critic_reliability is not None and self.modalities["critic"]:
            logits = logits + self.critic_attention_prior * critic_reliability
        logits = logits.masked_fill(~mask, -1e9)
        attention = torch.softmax(logits, dim=1)
        patient_embedding = torch.sum(
            attention.unsqueeze(-1) * node_embeddings,
            dim=1,
        )
        risk_contribution = self.risk_contribution_head(
            node_embeddings
        ).squeeze(-1)
        quality = self.quality_head(node_embeddings).squeeze(-1)
        risk = self.patient_risk_head(patient_embedding).squeeze(-1)
        risk = risk + torch.sum(attention * risk_contribution * mask, dim=1)
        hazard_logits = self.discrete_hazard_head(patient_embedding)
        return {
            "attention_logits": logits,
            "attention": attention,
            "patient_embedding": patient_embedding,
            "risk_contribution": risk_contribution,
            "quality": quality,
            "risk": risk,
            "hazard_logits": hazard_logits,
        }

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        selection_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        encoded = self.encode_nodes(batch)
        mask = batch["mask"]
        if selection_mask is not None:
            mask = mask & selection_mask
        reliability = batch["quality_target"]
        aggregated = self.aggregate(
            encoded["node_embeddings"],
            mask,
            critic_reliability=reliability,
        )
        return {**encoded, **aggregated, "effective_mask": mask}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "EvidenceFusionSurvivalModel":
        time_bins = list(config["time_bins"])
        return cls(
            visual_dim=int(config["visual_dim"]),
            text_dim=int(config["text_dim"]),
            structured_dim=int(config["structured_dim"]),
            spatial_dim=int(config["spatial_dim"]),
            critic_dim=int(config["critic_dim"]),
            hidden_dim=int(config["hidden_dim"]),
            num_time_intervals=len(time_bins) - 1,
            dropout=float(config.get("dropout", 0.2)),
            critic_attention_prior=float(
                config.get("critic_attention_prior", 0.75)
            ),
            modalities=config.get("modalities", {}),
        )


def _projection(
    input_dim: int,
    hidden_dim: int,
    dropout: float,
) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )
