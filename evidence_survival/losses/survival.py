from __future__ import annotations

import torch
import torch.nn.functional as F


def cox_partial_likelihood_loss(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
) -> torch.Tensor:
    if event.sum() < 1:
        return risk.sum() * 0.0
    order = torch.argsort(time, descending=True)
    ordered_risk = risk[order]
    ordered_event = event[order]
    log_cumulative_risk = torch.logcumsumexp(ordered_risk, dim=0)
    contributions = ordered_risk - log_cumulative_risk
    return -(contributions * ordered_event).sum() / ordered_event.sum().clamp_min(1.0)


def discrete_time_nll(
    hazard_logits: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    time_bins: torch.Tensor,
) -> torch.Tensor:
    return -individual_discrete_log_likelihood(
        hazard_logits,
        time,
        event,
        time_bins,
    ).mean()


def individual_discrete_log_likelihood(
    hazard_logits: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    time_bins: torch.Tensor,
) -> torch.Tensor:
    hazards = torch.sigmoid(hazard_logits).clamp(1e-6, 1.0 - 1e-6)
    interval = torch.bucketize(time, time_bins[1:-1], right=False)
    log_hazard = torch.log(hazards)
    log_survival = torch.log1p(-hazards)
    values = []
    for row in range(hazards.shape[0]):
        index = int(interval[row].item())
        survived_before = log_survival[row, :index].sum()
        if event[row] > 0.5:
            value = survived_before + log_hazard[row, index]
        else:
            value = survived_before + log_survival[row, index]
        values.append(value)
    return torch.stack(values)


def evidence_training_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    time_bins: torch.Tensor,
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    cox = cox_partial_likelihood_loss(
        outputs["risk"], batch["time"], batch["event"]
    )
    discrete = discrete_time_nll(
        outputs["hazard_logits"],
        batch["time"],
        batch["event"],
        time_bins,
    )
    mask = outputs["effective_mask"]
    quality = F.mse_loss(
        outputs["quality"][mask],
        batch["quality_target"][mask],
    )
    contrastive = _visual_text_contrastive(
        outputs["visual_projected"][mask],
        outputs["text_projected"][mask],
    )
    attention = outputs["attention"].clamp_min(1e-8)
    entropy = -(
        attention * torch.log(attention) * mask
    ).sum(dim=1).mean()
    total = (
        float(weights.get("cox", 1.0)) * cox
        + float(weights.get("discrete", 1.0)) * discrete
        + float(weights.get("critic_quality", 0.25)) * quality
        + float(weights.get("visual_text_consistency", 0.05)) * contrastive
        + float(weights.get("attention_entropy", 0.01)) * entropy
    )
    metrics = {
        "loss": float(total.detach()),
        "cox_loss": float(cox.detach()),
        "discrete_loss": float(discrete.detach()),
        "quality_loss": float(quality.detach()),
        "contrastive_loss": float(contrastive.detach()),
        "attention_entropy": float(entropy.detach()),
    }
    return total, metrics


def _visual_text_contrastive(
    visual: torch.Tensor,
    text: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    if visual.shape[0] < 2:
        return visual.sum() * 0.0
    visual = F.normalize(visual, p=2, dim=-1)
    text = F.normalize(text, p=2, dim=-1)
    logits = visual @ text.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.T, labels)
    )
