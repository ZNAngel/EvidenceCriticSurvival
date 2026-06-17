from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch

from evidence_survival.data import (
    EvidenceBagDataset,
    FeatureNormalizer,
    collate_evidence_bags,
)
from evidence_survival.data.dataset import EmbeddingStore
from evidence_survival.models import EvidenceFusionSurvivalModel, ROISelectorPolicy
from evidence_survival.utils import resolve_device


def load_survival_artifacts(
    *,
    checkpoint_path: str | Path,
    nodes_path: str | Path,
    patients_path: str | Path,
    visual_embeddings_path: str | Path,
    visual_index_path: str | Path,
    text_embeddings_path: str | Path,
    text_index_path: str | Path,
    device: str = "auto",
    split: str = "all",
) -> tuple[
    EvidenceFusionSurvivalModel,
    EvidenceBagDataset,
    torch.Tensor,
    torch.device,
    dict[str, Any],
]:
    torch_device = resolve_device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=torch_device,
        weights_only=False,
    )
    model = EvidenceFusionSurvivalModel.from_config(
        checkpoint["model_config"]
    ).to(torch_device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    nodes = pd.read_csv(nodes_path)
    patients = pd.read_csv(patients_path)
    dataset = EvidenceBagDataset(
        nodes,
        patients,
        EmbeddingStore(visual_embeddings_path, visual_index_path),
        EmbeddingStore(text_embeddings_path, text_index_path),
        FeatureNormalizer.from_dict(checkpoint["normalizer"]),
        split=split,
    )
    time_bins = torch.tensor(
        checkpoint["time_bins"],
        dtype=torch.float32,
        device=torch_device,
    )
    return model, dataset, time_bins, torch_device, checkpoint


def load_selector(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[ROISelectorPolicy, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    policy = ROISelectorPolicy(hidden_dim=int(checkpoint["hidden_dim"])).to(device)
    policy.load_state_dict(checkpoint["policy_state"])
    policy.eval()
    return policy, checkpoint


def infer_patient(
    model: EvidenceFusionSurvivalModel,
    item: dict[str, Any],
    time_bins: torch.Tensor,
    device: torch.device,
    selected_indices: list[int] | None = None,
) -> dict[str, Any]:
    batch = _to_device(collate_evidence_bags([item]), device)
    selection_mask = None
    if selected_indices is not None:
        selection_mask = torch.zeros_like(batch["mask"])
        selection_mask[0, selected_indices] = True
    with torch.inference_mode():
        outputs = model(batch, selection_mask=selection_mask)
        survival_curve = torch.cumprod(
            1.0 - torch.sigmoid(outputs["hazard_logits"]),
            dim=1,
        )[0]
    size = len(item["roi_ids"])
    mask = outputs["effective_mask"][0, :size].cpu()
    attention = outputs["attention"][0, :size].cpu()
    contribution = outputs["risk_contribution"][0, :size].cpu()
    quality = outputs["quality"][0, :size].cpu()
    nodes = []
    for index, roi_id in enumerate(item["roi_ids"]):
        if not bool(mask[index]):
            continue
        evidence_score = (
            float(attention[index])
            * abs(float(contribution[index]))
            * float(quality[index])
        )
        nodes.append(
            {
                "roi_id": roi_id,
                "grid_id": item["grid_ids"][index],
                "description": item["descriptions"][index],
                "attention": float(attention[index]),
                "risk_contribution": float(contribution[index]),
                "quality_hat": float(quality[index]),
                "critic_reliability": float(item["quality_target"][index]),
                "evidence_score": evidence_score,
            }
        )
    return {
        "patient_id": item["patient_id"],
        "split": item["split"],
        "time": item["time"],
        "event": item["event"],
        "risk": float(outputs["risk"][0].cpu()),
        "survival_12m": _survival_at(survival_curve, time_bins, 12),
        "survival_36m": _survival_at(survival_curve, time_bins, 36),
        "survival_60m": _survival_at(survival_curve, time_bins, 60),
        "median_survival_months": _median_survival(
            survival_curve, time_bins
        ),
        "selected_roi_ids": [node["roi_id"] for node in nodes],
        "num_selected": len(nodes),
        "evidence_nodes": nodes,
    }


def greedy_select_indices(
    policy: ROISelectorPolicy,
    model: EvidenceFusionSurvivalModel,
    item: dict[str, Any],
    device: torch.device,
    min_rois: int,
    max_rois: int,
) -> list[int]:
    batch = _to_device(collate_evidence_bags([item]), device)
    with torch.inference_mode():
        nodes = model.encode_nodes(batch)["node_embeddings"][
            0, batch["mask"][0]
        ]
        selected = torch.zeros(nodes.shape[0], dtype=torch.bool, device=device)
        actions = []
        for step in range(min(max_rois, nodes.shape[0]) + 1):
            logits = policy.action_logits(
                nodes,
                selected,
                step,
                min_rois,
                min(max_rois, nodes.shape[0]),
            )
            action = int(torch.argmax(logits).item())
            if action == nodes.shape[0]:
                break
            selected[action] = True
            actions.append(action)
    return actions


def _survival_at(
    survival_curve: torch.Tensor,
    time_bins: torch.Tensor,
    horizon: float,
) -> float:
    index = int(
        torch.bucketize(
            torch.tensor(horizon, device=time_bins.device),
            time_bins[1:-1],
            right=False,
        ).item()
    )
    return float(survival_curve[min(index, len(survival_curve) - 1)].cpu())


def _median_survival(
    survival_curve: torch.Tensor,
    time_bins: torch.Tensor,
) -> float | None:
    crossing = torch.nonzero(survival_curve <= 0.5, as_tuple=False)
    if crossing.numel() == 0:
        return None
    interval = int(crossing[0].item())
    return float(time_bins[min(interval + 1, len(time_bins) - 1)].cpu())


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
