from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from evidence_survival.data import (
    EvidenceBagDataset,
    FeatureNormalizer,
    collate_evidence_bags,
)
from evidence_survival.data.dataset import EmbeddingStore
from evidence_survival.evaluation import evaluate_predictions
from evidence_survival.losses import evidence_training_loss
from evidence_survival.models import EvidenceFusionSurvivalModel
from evidence_survival.utils import resolve_device, save_json, seed_everything


def train_multimodal_survival(
    *,
    nodes_path: str | Path,
    patients_path: str | Path,
    visual_embeddings_path: str | Path,
    visual_index_path: str | Path,
    text_embeddings_path: str | Path,
    text_index_path: str | Path,
    model_config: dict[str, Any],
    train_config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    seed = int(train_config.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(str(train_config.get("device", "auto")))
    nodes = pd.read_csv(nodes_path)
    patients = pd.read_csv(patients_path)
    patients["patient_id"] = patients["patient_id"].astype(str)
    train_ids = set(
        patients.loc[patients["split"].eq("train"), "patient_id"].astype(str)
    )
    normalizer = FeatureNormalizer.fit(nodes, train_ids)
    visual_store = EmbeddingStore(visual_embeddings_path, visual_index_path)
    text_store = EmbeddingStore(text_embeddings_path, text_index_path)
    scientific_embeddings = bool(
        visual_store.metadata.get("valid_for_scientific_use", False)
        and text_store.metadata.get("valid_for_scientific_use", False)
    )
    scientific_validity = {
        "valid_for_scientific_use": scientific_embeddings,
        "scope": "encoder_cache_provenance_only",
        "model_results_research_ready": False,
        "cohort": {
            "patients": int(len(patients)),
            "events": int(patients["event"].sum()),
        },
        "warning": (
            "Real encoder provenance does not establish model validity. "
            "Independent external validation and a substantially larger "
            "event count are still required."
        ),
        "visual_encoder": visual_store.metadata,
        "text_encoder": text_store.metadata,
    }
    if not scientific_embeddings and not bool(
        train_config.get("allow_non_scientific_embeddings", False)
    ):
        raise ValueError(
            "Embedding metadata is not valid for scientific use. "
            "Run the real UNI/Qwen extractors, or explicitly enable "
            "allow_non_scientific_embeddings for a smoke test."
        )
    datasets = {
        split: EvidenceBagDataset(
            nodes,
            patients,
            visual_store,
            text_store,
            normalizer,
            split=split,
        )
        for split in ("train", "val", "test")
    }
    if len(datasets["train"]) < 2:
        raise ValueError("At least two training patients are required.")
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=max(1, len(dataset)),
            shuffle=False,
            collate_fn=collate_evidence_bags,
        )
        for split, dataset in datasets.items()
        if len(dataset)
    }
    model = EvidenceFusionSurvivalModel.from_config(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config.get("learning_rate", 3e-4)),
        weight_decay=float(train_config.get("weight_decay", 1e-4)),
    )
    time_bins = torch.tensor(
        model_config["time_bins"],
        dtype=torch.float32,
        device=device,
    )
    epochs = int(train_config.get("epochs", 200))
    patience = int(train_config.get("patience", 30))
    best_state = None
    best_val_loss = float("inf")
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        batch = _to_device(next(iter(loaders["train"])), device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch)
        loss, train_metrics = evidence_training_loss(
            outputs,
            batch,
            time_bins,
            train_config.get("loss", {}),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float(train_config.get("gradient_clip", 5.0)),
        )
        optimizer.step()
        val_metrics = _split_loss(
            model,
            loaders.get("val"),
            time_bins,
            train_config.get("loss", {}),
            device,
        )
        monitored = val_metrics.get("loss", train_metrics["loss"])
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        if monitored < best_val_loss - 1e-6:
            best_val_loss = monitored
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                {
                    "epoch": epoch,
                    "train_loss": round(train_metrics["loss"], 5),
                    "val_loss": round(monitored, 5),
                },
                flush=True,
            )
        if stale >= patience:
            break
    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    predictions = []
    metrics = {}
    for split, loader in loaders.items():
        split_rows = predict_loader(model, loader, time_bins, device)
        predictions.extend(split_rows)
        metrics[split] = evaluate_predictions(split_rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": model_config,
        "train_config": train_config,
        "normalizer": normalizer.to_dict(),
        "visual_embedding_metadata": visual_store.metadata,
        "text_embedding_metadata": text_store.metadata,
        "scientific_validity": scientific_validity,
        "time_bins": list(model_config["time_bins"]),
    }
    torch.save(checkpoint, output / "best.pt")
    pd.DataFrame(predictions).to_csv(
        output / "predictions.csv",
        index=False,
    )
    save_json(
        output / "metrics.json",
        {
            "scientific_validity": scientific_validity,
            "splits": metrics,
        },
    )
    save_json(output / "history.json", history)
    return {
        "checkpoint": str(output / "best.pt"),
        "metrics": metrics,
        "epochs_completed": len(history),
        "device": str(device),
        "scientific_embeddings": scientific_embeddings,
    }


def predict_loader(
    model: EvidenceFusionSurvivalModel,
    loader: DataLoader,
    time_bins: torch.Tensor,
    device: torch.device,
) -> list[dict[str, Any]]:
    model.eval()
    rows = []
    with torch.inference_mode():
        batch = _to_device(next(iter(loader)), device)
        outputs = model(batch)
        survival_curve = torch.cumprod(
            1.0 - torch.sigmoid(outputs["hazard_logits"]),
            dim=1,
        )
        for index, patient_id in enumerate(batch["patient_id"]):
            rows.append(
                {
                    "patient_id": patient_id,
                    "split": batch["split"][index],
                    "time": float(batch["time"][index].cpu()),
                    "event": int(batch["event"][index].cpu()),
                    "risk": float(outputs["risk"][index].cpu()),
                    "survival_12m": _survival_at(
                        survival_curve[index], time_bins, 12
                    ),
                    "survival_36m": _survival_at(
                        survival_curve[index], time_bins, 36
                    ),
                    "survival_60m": _survival_at(
                        survival_curve[index], time_bins, 60
                    ),
                    "median_survival_months": _median_survival(
                        survival_curve[index], time_bins
                    ),
                }
            )
    return rows


def _split_loss(
    model: EvidenceFusionSurvivalModel,
    loader: DataLoader | None,
    time_bins: torch.Tensor,
    weights: dict[str, float],
    device: torch.device,
) -> dict[str, float]:
    if loader is None:
        return {}
    model.eval()
    with torch.inference_mode():
        batch = _to_device(next(iter(loader)), device)
        outputs = model(batch)
        _, metrics = evidence_training_loss(outputs, batch, time_bins, weights)
    return metrics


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
    index = min(index, survival_curve.shape[0] - 1)
    return float(survival_curve[index].cpu())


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
