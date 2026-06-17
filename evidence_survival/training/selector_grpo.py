from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

from evidence_survival.critic import PrognosisCriticRewardStore
from evidence_survival.data import (
    EvidenceBagDataset,
    FeatureNormalizer,
    collate_evidence_bags,
)
from evidence_survival.data.dataset import EmbeddingStore
from evidence_survival.losses import individual_discrete_log_likelihood
from evidence_survival.models import EvidenceFusionSurvivalModel, ROISelectorPolicy
from evidence_survival.utils import resolve_device, save_json, save_jsonl, seed_everything


def train_selector_grpo(
    *,
    nodes_path: str | Path,
    patients_path: str | Path,
    visual_embeddings_path: str | Path,
    visual_index_path: str | Path,
    text_embeddings_path: str | Path,
    text_index_path: str | Path,
    survival_checkpoint_path: str | Path,
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    seed_everything(int(config.get("seed", 42)))
    device = resolve_device(str(config.get("device", "auto")))
    checkpoint = torch.load(
        survival_checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    scientific_validity = checkpoint.get(
        "scientific_validity",
        {
            "valid_for_scientific_use": bool(
                checkpoint.get("visual_embedding_metadata", {}).get(
                    "valid_for_scientific_use", False
                )
                and checkpoint.get("text_embedding_metadata", {}).get(
                    "valid_for_scientific_use", False
                )
            )
        },
    )
    if not scientific_validity.get(
        "valid_for_scientific_use", False
    ) and not bool(config.get("allow_non_scientific_embeddings", False)):
        raise ValueError(
            "The survival checkpoint was trained with non-scientific smoke "
            "embeddings. Use a real UNI/Qwen checkpoint, or explicitly allow "
            "smoke embeddings for debugging."
        )
    survival_model = EvidenceFusionSurvivalModel.from_config(
        checkpoint["model_config"]
    ).to(device)
    survival_model.load_state_dict(checkpoint["model_state"])
    survival_model.eval()
    survival_model.requires_grad_(False)
    normalizer = FeatureNormalizer.from_dict(checkpoint["normalizer"])
    nodes = pd.read_csv(nodes_path)
    patients = pd.read_csv(patients_path)
    visual_store = EmbeddingStore(visual_embeddings_path, visual_index_path)
    text_store = EmbeddingStore(text_embeddings_path, text_index_path)
    critic_store = _load_prognosis_critic_store(config)
    dataset = EvidenceBagDataset(
        nodes,
        patients,
        visual_store,
        text_store,
        normalizer,
        split="train",
    )
    policy = ROISelectorPolicy(
        hidden_dim=int(checkpoint["model_config"]["hidden_dim"])
    ).to(device)
    reference = copy.deepcopy(policy).eval()
    reference.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=float(config.get("learning_rate", 1e-4)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    time_bins = torch.tensor(
        checkpoint["time_bins"],
        dtype=torch.float32,
        device=device,
    )
    group_size = int(config.get("group_size", 6))
    min_rois = int(config.get("min_rois", 2))
    max_rois = int(config.get("max_rois", 6))
    clip_epsilon = float(config.get("clip_epsilon", 0.2))
    history = []
    best_reward = -float("inf")
    best_state = copy.deepcopy(policy.state_dict())
    for epoch in range(1, int(config.get("epochs", 100)) + 1):
        old_policy = copy.deepcopy(policy).eval()
        old_policy.requires_grad_(False)
        optimizer.zero_grad(set_to_none=True)
        patient_losses = []
        epoch_rewards = []
        for item_index in range(len(dataset)):
            item = dataset[item_index]
            batch = _to_device(
                collate_evidence_bags([item]),
                device,
            )
            with torch.inference_mode():
                node_embeddings = survival_model.encode_nodes(batch)[
                    "node_embeddings"
                ][0, batch["mask"][0]]
            trajectories = [
                _sample_trajectory(
                    old_policy,
                    node_embeddings,
                    min_rois,
                    min(max_rois, node_embeddings.shape[0]),
                )
                for _ in range(group_size)
            ]
            rewards = torch.tensor(
                [
                    _trajectory_reward(
                        survival_model,
                        batch,
                        trajectory["selected"],
                        time_bins,
                        config.get("reward", {}),
                        patient_id=item["patient_id"],
                        roi_ids=item["roi_ids"],
                        critic_store=critic_store,
                    )
                    for trajectory in trajectories
                ],
                dtype=torch.float32,
                device=device,
            )
            advantage = (rewards - rewards.mean()) / rewards.std(
                unbiased=False
            ).clamp_min(1e-6)
            sample_losses = []
            for sample_index, trajectory in enumerate(trajectories):
                new_log_prob, entropy = _trajectory_log_prob(
                    policy,
                    node_embeddings,
                    trajectory["actions"],
                    min_rois,
                    min(max_rois, node_embeddings.shape[0]),
                )
                with torch.no_grad():
                    ref_log_prob, _ = _trajectory_log_prob(
                        reference,
                        node_embeddings,
                        trajectory["actions"],
                        min_rois,
                        min(max_rois, node_embeddings.shape[0]),
                    )
                ratio = torch.exp(
                    new_log_prob - trajectory["old_log_prob"].to(device)
                )
                clipped = torch.clamp(
                    ratio,
                    1.0 - clip_epsilon,
                    1.0 + clip_epsilon,
                )
                objective = torch.minimum(
                    ratio * advantage[sample_index],
                    clipped * advantage[sample_index],
                )
                kl = (new_log_prob - ref_log_prob).pow(2)
                sample_losses.append(
                    -objective
                    + float(config.get("kl_beta", 0.02)) * kl
                    - float(config.get("entropy_beta", 0.01)) * entropy
                )
            patient_losses.append(torch.stack(sample_losses).mean())
            epoch_rewards.extend(rewards.detach().cpu().tolist())
        loss = torch.stack(patient_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(),
            float(config.get("gradient_clip", 5.0)),
        )
        optimizer.step()
        mean_reward = float(np.mean(epoch_rewards))
        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "mean_group_reward": mean_reward,
                "reward_std": float(np.std(epoch_rewards)),
            }
        )
        if mean_reward > best_reward:
            best_reward = mean_reward
            best_state = copy.deepcopy(policy.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(history[-1], flush=True)
    policy.load_state_dict(best_state)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_state": policy.state_dict(),
            "hidden_dim": int(checkpoint["model_config"]["hidden_dim"]),
            "config": config,
            "survival_checkpoint": str(Path(survival_checkpoint_path).resolve()),
            "scientific_validity": scientific_validity,
        },
        output / "best.pt",
    )
    rollouts = greedy_selector_rollouts(
        policy,
        survival_model,
        dataset,
        device,
        min_rois,
        max_rois,
    )
    save_jsonl(output / "train_greedy_rollouts.jsonl", rollouts)
    save_json(output / "history.json", history)
    return {
        "checkpoint": str(output / "best.pt"),
        "best_mean_group_reward": best_reward,
        "epochs": len(history),
        "rollouts": len(rollouts),
        "device": str(device),
        "scientific_embeddings": bool(
            scientific_validity.get("valid_for_scientific_use", False)
        ),
        "prognosis_critic_reward": (
            critic_store.stats() if critic_store is not None else None
        ),
    }


def greedy_selector_rollouts(
    policy: ROISelectorPolicy,
    survival_model: EvidenceFusionSurvivalModel,
    dataset: EvidenceBagDataset,
    device: torch.device,
    min_rois: int,
    max_rois: int,
) -> list[dict[str, Any]]:
    policy.eval()
    rows = []
    for index in range(len(dataset)):
        item = dataset[index]
        batch = _to_device(collate_evidence_bags([item]), device)
        with torch.inference_mode():
            nodes = survival_model.encode_nodes(batch)["node_embeddings"][
                0, batch["mask"][0]
            ]
            selected = torch.zeros(nodes.shape[0], dtype=torch.bool, device=device)
            actions = []
            for step in range(min(max_rois, nodes.shape[0]) + 1):
                logits = policy.action_logits(
                    nodes, selected, step, min_rois, max_rois
                )
                action = int(torch.argmax(logits).item())
                if action == nodes.shape[0]:
                    break
                selected[action] = True
                actions.append(action)
        rows.append(
            {
                "patient_id": item["patient_id"],
                "selected_roi_ids": [
                    item["roi_ids"][action] for action in actions
                ],
                "num_selected": len(actions),
            }
        )
    return rows


def _sample_trajectory(
    policy: ROISelectorPolicy,
    node_embeddings: torch.Tensor,
    min_rois: int,
    max_rois: int,
) -> dict[str, Any]:
    selected = torch.zeros(
        node_embeddings.shape[0],
        dtype=torch.bool,
        device=node_embeddings.device,
    )
    actions = []
    log_prob = node_embeddings.new_tensor(0.0)
    with torch.no_grad():
        for step in range(max_rois + 1):
            logits = policy.action_logits(
                node_embeddings, selected, step, min_rois, max_rois
            )
            distribution = Categorical(logits=logits)
            action = distribution.sample()
            log_prob = log_prob + distribution.log_prob(action)
            action_index = int(action.item())
            actions.append(action_index)
            if action_index == node_embeddings.shape[0]:
                break
            selected[action_index] = True
    return {
        "actions": actions,
        "selected": selected.detach().cpu(),
        "old_log_prob": log_prob.detach().cpu(),
    }


def _trajectory_log_prob(
    policy: ROISelectorPolicy,
    node_embeddings: torch.Tensor,
    actions: list[int],
    min_rois: int,
    max_rois: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = torch.zeros(
        node_embeddings.shape[0],
        dtype=torch.bool,
        device=node_embeddings.device,
    )
    log_prob = node_embeddings.new_tensor(0.0)
    entropy = node_embeddings.new_tensor(0.0)
    for step, action_index in enumerate(actions):
        logits = policy.action_logits(
            node_embeddings, selected, step, min_rois, max_rois
        )
        distribution = Categorical(logits=logits)
        action = torch.tensor(action_index, device=node_embeddings.device)
        log_prob = log_prob + distribution.log_prob(action)
        entropy = entropy + distribution.entropy()
        if action_index == node_embeddings.shape[0]:
            break
        selected = selected.clone()
        selected[action_index] = True
    return log_prob, entropy / max(len(actions), 1)


def _trajectory_reward(
    survival_model: EvidenceFusionSurvivalModel,
    batch: dict[str, Any],
    selected_cpu: torch.Tensor,
    time_bins: torch.Tensor,
    weights: dict[str, float],
    *,
    patient_id: str = "",
    roi_ids: list[str] | None = None,
    critic_store: PrognosisCriticRewardStore | None = None,
) -> float:
    selected = selected_cpu.to(batch["mask"].device)
    selection_mask = torch.zeros_like(batch["mask"])
    selection_mask[0, : selected.shape[0]] = selected
    with torch.inference_mode():
        outputs = survival_model(batch, selection_mask=selection_mask)
        log_likelihood = individual_discrete_log_likelihood(
            outputs["hazard_logits"],
            batch["time"],
            batch["event"],
            time_bins,
        )[0]
    selected_count = int(selected.sum().item())
    reliability = batch["quality_target"][0, : selected.shape[0]][selected].mean()
    diagnostic = batch["diagnostic_value"][0, : selected.shape[0]][selected].mean()
    coordinates = batch["raw_spatial"][0, : selected.shape[0]][selected]
    coverage = _coordinate_coverage(coordinates)
    selected_roi_ids = [
        str(roi_ids[index])
        for index in range(selected.shape[0])
        if roi_ids is not None and bool(selected[index])
    ]
    prognosis_critic = (
        critic_store.score(patient_id, selected_roi_ids)
        if critic_store is not None and selected_roi_ids
        else 0.0
    )
    reward = (
        float(weights.get("survival_log_likelihood", 1.0))
        * float(log_likelihood.cpu())
        + float(weights.get("critic_reliability", 0.2))
        * float(reliability.cpu())
        + float(weights.get("diagnostic_value", 0.1))
        * float(diagnostic.cpu())
        + float(weights.get("coverage", 0.1)) * coverage
        + float(weights.get("prognosis_critic", 0.0))
        * prognosis_critic
        - float(weights.get("roi_cost", 0.05)) * selected_count
    )
    return reward


def _coordinate_coverage(coordinates: torch.Tensor) -> float:
    if coordinates.shape[0] < 2:
        return 0.0
    span = coordinates.max(dim=0).values - coordinates.min(dim=0).values
    return float(span.mean().cpu())


def _load_prognosis_critic_store(
    config: dict[str, Any],
) -> PrognosisCriticRewardStore | None:
    path_value = str(config.get("prognosis_critic_scores", "")).strip()
    if not path_value:
        return None
    path = Path(path_value)
    if not path.exists():
        raise FileNotFoundError(
            f"Prognosis Critic score file does not exist: {path}"
        )
    lookup = config.get("critic_lookup", {})
    return PrognosisCriticRewardStore.from_jsonl(
        path,
        exact_only=bool(lookup.get("exact_only", False)),
        min_jaccard=float(lookup.get("min_jaccard", 0.5)),
        nearest_neighbors=int(lookup.get("nearest_neighbors", 3)),
    )


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
