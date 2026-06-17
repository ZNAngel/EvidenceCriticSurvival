from __future__ import annotations

import torch
from torch import nn


class ROISelectorPolicy(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.candidate_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.stop_head = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def action_logits(
        self,
        node_embeddings: torch.Tensor,
        selected: torch.Tensor,
        step: int,
        min_rois: int,
        max_rois: int,
    ) -> torch.Tensor:
        count = node_embeddings.shape[0]
        if selected.any():
            state = node_embeddings[selected].mean(dim=0)
        else:
            state = torch.zeros(
                node_embeddings.shape[1],
                device=node_embeddings.device,
                dtype=node_embeddings.dtype,
            )
        step_fraction = torch.full(
            (count, 1),
            step / max(max_rois, 1),
            device=node_embeddings.device,
        )
        remaining_fraction = torch.full(
            (count, 1),
            (max_rois - step) / max(max_rois, 1),
            device=node_embeddings.device,
        )
        state_rows = state.unsqueeze(0).expand(count, -1)
        candidate_input = torch.cat(
            [
                node_embeddings,
                state_rows,
                step_fraction,
                remaining_fraction,
            ],
            dim=-1,
        )
        candidate_logits = self.candidate_head(candidate_input).squeeze(-1)
        candidate_logits = candidate_logits.masked_fill(selected, -1e9)
        stop_input = torch.cat(
            [
                state,
                torch.tensor(
                    [
                        step / max(max_rois, 1),
                        (max_rois - step) / max(max_rois, 1),
                    ],
                    device=node_embeddings.device,
                    dtype=node_embeddings.dtype,
                ),
            ]
        )
        stop_logit = self.stop_head(stop_input).squeeze(-1)
        if step < min_rois:
            stop_logit = stop_logit.new_tensor(-1e9)
        if step >= max_rois or bool(selected.all()):
            candidate_logits = torch.full_like(candidate_logits, -1e9)
            stop_logit = stop_logit.new_tensor(0.0)
        return torch.cat([candidate_logits, stop_logit.unsqueeze(0)])
