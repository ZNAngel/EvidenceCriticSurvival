from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from evidence_survival.data import collate_evidence_bags
from evidence_survival.models import EvidenceFusionSurvivalModel


PACKET_SCHEMA_VERSION = "model_intermediate_evidence_packet_v1"


def build_evidence_packet(
    model: EvidenceFusionSurvivalModel,
    item: dict[str, Any],
    time_bins: torch.Tensor,
    device: torch.device,
    *,
    selected_indices: list[int] | None = None,
    selection_mode: str = "full_evidence",
    include_descriptions: bool = True,
) -> dict[str, Any]:
    """Convert model internals into a JSON-safe, outcome-blind critic packet."""
    batch = _to_device(collate_evidence_bags([item]), device)
    size = len(item["roi_ids"])
    selected = _selection_indices(size, selected_indices)
    selection_mask = _selection_mask(batch["mask"], selected)
    with torch.inference_mode():
        outputs = model(batch, selection_mask=selection_mask)
        survival_curve = _survival_curve(outputs)[0]
    effective = outputs["effective_mask"][0, :size]
    selected = [
        index for index in selected if bool(effective[index].detach().cpu())
    ]
    if not selected:
        raise ValueError("An Evidence Packet requires at least one selected ROI.")

    attention = outputs["attention"][0, :size]
    contribution = outputs["risk_contribution"][0, :size]
    quality = outputs["quality"][0, :size]
    gate = outputs["fusion_gate"][0, :size]
    visual = outputs["visual_projected"][0, :size]
    text = outputs["text_projected"][0, :size]
    similarity = F.cosine_similarity(visual, text, dim=-1)
    base_prediction = _prediction(outputs, survival_curve, time_bins)
    ablations = _leave_one_out_predictions(
        model,
        batch,
        selected,
        base_prediction,
        time_bins,
    )
    attention_values = [float(attention[index].cpu()) for index in selected]
    top_attention = sorted(attention_values, reverse=True)
    abs_risk_effect = [
        abs(float(ablations[index]["risk_effect_when_present"]))
        for index in selected
    ]
    attention_faithfulness = _rank_correlation(
        attention_values,
        abs_risk_effect,
    )
    nodes = []
    for index in selected:
        visual_weight = float(gate[index].mean().cpu())
        risk_value = float(contribution[index].cpu())
        attention_value = float(attention[index].cpu())
        quality_value = float(quality[index].cpu())
        node = {
            "roi_id": item["roi_ids"][index],
            "grid_id": item["grid_ids"][index],
            "selection_reason": item.get("selection_reasons", [""] * size)[index],
            "diagnostic_question": item.get(
                "diagnostic_questions", [""] * size
            )[index],
            "structured_morphology": item.get(
                "structured_scores", [{}] * size
            )[index],
            "attention": attention_value,
            "attention_rank": _descending_rank(
                attention_values,
                attention_value,
            ),
            "risk_contribution": risk_value,
            "risk_direction": (
                "unfavorable" if risk_value > 0 else "favorable"
            ),
            "risk_contribution_scope": (
                "local_roi_head_not_causal_use_leave_one_out_for_patient_effect"
            ),
            "quality_hat": quality_value,
            "roi_vlm_critic_reliability": float(
                item["quality_target"][index]
            ),
            "visual_fusion_weight": visual_weight,
            "text_fusion_weight": 1.0 - visual_weight,
            "visual_text_cosine": float(similarity[index].cpu()),
            "evidence_score": (
                attention_value * abs(risk_value) * quality_value
            ),
            "leave_one_out": ablations[index],
        }
        if include_descriptions:
            node["description"] = item["descriptions"][index]
        nodes.append(node)
    nodes.sort(key=lambda value: value["attention"], reverse=True)

    entropy = _normalized_entropy(attention_values)
    mean_similarity = sum(
        float(similarity[index].cpu()) for index in selected
    ) / len(selected)
    visual_text_conflicts = sum(
        float(similarity[index].cpu()) < 0.0 for index in selected
    )
    prediction_stability = _prediction_stability(
        [ablations[index] for index in selected]
    )
    return {
        "schema_version": PACKET_SCHEMA_VERSION,
        "patient_id": item["patient_id"],
        "split": item["split"],
        "selection_mode": selection_mode,
        "selection_key": selection_key(
            [item["roi_ids"][index] for index in selected]
        ),
        "selected_roi_ids": [
            item["roi_ids"][index] for index in selected
        ],
        "outcome_blinding": {
            "observed_time_included": False,
            "event_status_included": False,
            "purpose": (
                "Critique model-evidence faithfulness without outcome leakage."
            ),
        },
        "patient_prediction": base_prediction,
        "aggregation_summary": {
            "selected_roi_count": len(selected),
            "attention_entropy_normalized": entropy,
            "effective_roi_count": _effective_count(attention_values),
            "top1_attention_mass": top_attention[0],
            "top3_attention_mass": sum(top_attention[:3]),
            "mean_visual_fusion_weight": sum(
                float(gate[index].mean().cpu()) for index in selected
            )
            / len(selected),
            "mean_visual_text_cosine": mean_similarity,
            "visual_text_conflict_count": visual_text_conflicts,
            "attention_loo_rank_correlation": attention_faithfulness,
            "prediction_stability": prediction_stability,
        },
        "evidence_nodes": nodes,
        "critic_instructions": {
            "primary_question": (
                "Is the survival prediction faithfully supported by the "
                "selected pathology evidence and model intermediate states?"
            ),
            "do_not_assess": [
                "Whether the hidden observed outcome matches the prediction.",
                "Clinical correctness beyond the supplied morphology evidence.",
                "TNM, treatment, molecular status, LVI, or PNI unless supplied.",
            ],
        },
    }


def selection_key(roi_ids: list[str]) -> str:
    return "|".join(sorted(str(value) for value in roi_ids))


def _leave_one_out_predictions(
    model: EvidenceFusionSurvivalModel,
    batch: dict[str, Any],
    selected: list[int],
    base: dict[str, Any],
    time_bins: torch.Tensor,
) -> dict[int, dict[str, Any]]:
    if len(selected) == 1:
        return {
            selected[0]: {
                "available": False,
                "reason": "single_selected_roi",
                "risk_effect_when_present": 0.0,
                "risk_delta_if_removed": 0.0,
                "survival_12m_delta_if_removed": 0.0,
                "survival_36m_delta_if_removed": 0.0,
                "survival_60m_delta_if_removed": 0.0,
            }
        }
    results = {}
    with torch.inference_mode():
        for removed in selected:
            retained = [index for index in selected if index != removed]
            outputs = model(
                batch,
                selection_mask=_selection_mask(batch["mask"], retained),
            )
            survival_curve = _survival_curve(outputs)[0]
            without = _prediction(outputs, survival_curve, time_bins)
            risk_delta = without["risk"] - base["risk"]
            results[removed] = {
                "available": True,
                "risk_without_roi": without["risk"],
                "risk_delta_if_removed": risk_delta,
                "risk_effect_when_present": -risk_delta,
                "survival_12m_delta_if_removed": (
                    without["survival_12m"] - base["survival_12m"]
                ),
                "survival_36m_delta_if_removed": (
                    without["survival_36m"] - base["survival_36m"]
                ),
                "survival_60m_delta_if_removed": (
                    without["survival_60m"] - base["survival_60m"]
                ),
            }
    return results


def _prediction(
    outputs: dict[str, torch.Tensor],
    survival_curve: torch.Tensor,
    time_bins: torch.Tensor,
) -> dict[str, Any]:
    return {
        "risk": float(outputs["risk"][0].cpu()),
        "survival_12m": _survival_at(survival_curve, time_bins, 12),
        "survival_36m": _survival_at(survival_curve, time_bins, 36),
        "survival_60m": _survival_at(survival_curve, time_bins, 60),
        "median_survival_months": _median_survival(
            survival_curve, time_bins
        ),
    }


def _survival_curve(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cumprod(
        1.0 - torch.sigmoid(outputs["hazard_logits"]),
        dim=1,
    )


def _selection_indices(
    size: int,
    selected_indices: list[int] | None,
) -> list[int]:
    if selected_indices is None:
        return list(range(size))
    selected = sorted(set(int(value) for value in selected_indices))
    if any(value < 0 or value >= size for value in selected):
        raise IndexError("Selected ROI index is outside the patient bag.")
    return selected


def _selection_mask(
    base_mask: torch.Tensor,
    selected: list[int],
) -> torch.Tensor:
    mask = torch.zeros_like(base_mask)
    mask[0, selected] = True
    return mask


def _normalized_entropy(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    entropy = -sum(
        value * math.log(max(value, 1e-12)) for value in values
    )
    return float(entropy / math.log(len(values)))


def _effective_count(values: list[float]) -> float:
    denominator = sum(value * value for value in values)
    return float(1.0 / max(denominator, 1e-12))


def _rank_correlation(left: list[float], right: list[float]) -> float:
    if len(left) < 2:
        return 0.0
    left_ranks = _ranks(left)
    right_ranks = _ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    numerator = sum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left_ranks, right_ranks)
    )
    left_scale = math.sqrt(
        sum((value - left_mean) ** 2 for value in left_ranks)
    )
    right_scale = math.sqrt(
        sum((value - right_mean) ** 2 for value in right_ranks)
    )
    if left_scale == 0.0 or right_scale == 0.0:
        return 0.0
    return float(numerator / (left_scale * right_scale))


def _ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    for rank, index in enumerate(ordered, start=1):
        ranks[index] = float(rank)
    return ranks


def _descending_rank(values: list[float], target: float) -> int:
    return 1 + sum(value > target for value in values)


def _prediction_stability(
    ablations: list[dict[str, Any]],
) -> dict[str, float]:
    available = [value for value in ablations if value["available"]]
    if not available:
        return {
            "max_abs_risk_delta": 0.0,
            "max_abs_survival_36m_delta": 0.0,
        }
    return {
        "max_abs_risk_delta": max(
            abs(float(value["risk_delta_if_removed"]))
            for value in available
        ),
        "max_abs_survival_36m_delta": max(
            abs(float(value["survival_36m_delta_if_removed"]))
            for value in available
        ),
    }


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
