from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from evidence_survival.data.builder import (
    CRITIC_COLUMNS,
    SPATIAL_COLUMNS,
    STRUCTURED_COLUMNS,
)
from evidence_survival.utils import load_json


@dataclass
class FeatureNormalizer:
    means: dict[str, float]
    stds: dict[str, float]

    @classmethod
    def fit(
        cls,
        nodes: pd.DataFrame,
        patient_ids: set[str],
    ) -> "FeatureNormalizer":
        subset = nodes[nodes["patient_id"].astype(str).isin(patient_ids)]
        columns = STRUCTURED_COLUMNS + SPATIAL_COLUMNS + CRITIC_COLUMNS
        means = {}
        stds = {}
        for column in columns:
            values = pd.to_numeric(subset[column], errors="coerce").fillna(0.0)
            means[column] = float(values.mean())
            stds[column] = max(float(values.std(ddof=0)), 1e-6)
        return cls(means=means, stds=stds)

    def transform(
        self,
        table: pd.DataFrame,
        columns: list[str],
    ) -> np.ndarray:
        matrix = []
        for column in columns:
            values = pd.to_numeric(table[column], errors="coerce").fillna(0.0)
            matrix.append(
                (values.to_numpy(dtype=np.float32) - self.means[column])
                / self.stds[column]
            )
        return np.stack(matrix, axis=1).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"means": self.means, "stds": self.stds}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "FeatureNormalizer":
        return cls(
            means={str(k): float(v) for k, v in value["means"].items()},
            stds={str(k): float(v) for k, v in value["stds"].items()},
        )


class EmbeddingStore:
    def __init__(self, array_path: str | Path, index_path: str | Path) -> None:
        self.array = np.load(array_path, mmap_mode="r")
        index = load_json(index_path, {})
        self.id_to_row = {
            str(key): int(value)
            for key, value in index.get("id_to_row", {}).items()
        }
        self.metadata = index.get("metadata", {})

    def get_many(self, ids: list[str]) -> np.ndarray:
        missing = [value for value in ids if value not in self.id_to_row]
        if missing:
            raise KeyError(f"Missing embeddings for ROI ids: {missing[:5]}")
        indices = [self.id_to_row[value] for value in ids]
        return np.asarray(self.array[indices], dtype=np.float32)


class EvidenceBagDataset(Dataset):
    def __init__(
        self,
        nodes: pd.DataFrame,
        patients: pd.DataFrame,
        visual_store: EmbeddingStore,
        text_store: EmbeddingStore,
        normalizer: FeatureNormalizer,
        split: str | None = None,
    ) -> None:
        patient_table = patients.copy()
        patient_table["patient_id"] = patient_table["patient_id"].astype(str)
        if split and split != "all":
            patient_table = patient_table[patient_table["split"].eq(split)]
        self.patients = patient_table.reset_index(drop=True)
        self.nodes = nodes.copy()
        self.nodes["patient_id"] = self.nodes["patient_id"].astype(str)
        self.visual_store = visual_store
        self.text_store = text_store
        self.normalizer = normalizer

    def __len__(self) -> int:
        return len(self.patients)

    def __getitem__(self, index: int) -> dict[str, Any]:
        patient = self.patients.iloc[index]
        patient_id = str(patient["patient_id"])
        rows = self.nodes[self.nodes["patient_id"].eq(patient_id)].copy()
        roi_ids = rows["roi_id"].astype(str).tolist()
        structured_scores = [
            {
                column: float(
                    pd.to_numeric(
                        pd.Series([row.get(column, 0.0)]),
                        errors="coerce",
                    ).fillna(0.0).iloc[0]
                )
                for column in STRUCTURED_COLUMNS
            }
            for row in rows.to_dict("records")
        ]
        return {
            "patient_id": patient_id,
            "roi_ids": roi_ids,
            "image_paths": rows["image_path"].astype(str).tolist(),
            "descriptions": rows["description"].astype(str).tolist(),
            "grid_ids": rows["grid_id"].astype(str).tolist(),
            "selection_reasons": rows["selection_reason"].astype(str).tolist(),
            "diagnostic_questions": rows["diagnostic_question"].astype(str).tolist(),
            "recommended_actions": rows["recommended_action"].astype(str).tolist(),
            "roi_groups": rows["roi_group"].astype(str).tolist(),
            "structured_scores": structured_scores,
            "visual": torch.from_numpy(self.visual_store.get_many(roi_ids)),
            "text": torch.from_numpy(self.text_store.get_many(roi_ids)),
            "structured": torch.from_numpy(
                self.normalizer.transform(rows, STRUCTURED_COLUMNS)
            ),
            "spatial": torch.from_numpy(
                self.normalizer.transform(rows, SPATIAL_COLUMNS)
            ),
            "critic": torch.from_numpy(
                self.normalizer.transform(rows, CRITIC_COLUMNS)
            ),
            "quality_target": torch.tensor(
                rows["critic_reliability"].to_numpy(dtype=np.float32)
            ),
            "diagnostic_value": torch.tensor(
                rows["diagnostic_value"].to_numpy(dtype=np.float32)
            ),
            "raw_spatial": torch.tensor(
                rows[["spatial_x", "spatial_y"]].to_numpy(dtype=np.float32)
            ),
            "time": float(patient["time"]),
            "event": int(patient["event"]),
            "split": str(patient["split"]),
        }


def collate_evidence_bags(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    max_nodes = max(len(item["roi_ids"]) for item in batch)
    result = {
        "patient_id": [item["patient_id"] for item in batch],
        "roi_ids": [item["roi_ids"] for item in batch],
        "descriptions": [item["descriptions"] for item in batch],
        "grid_ids": [item["grid_ids"] for item in batch],
        "split": [item["split"] for item in batch],
        "time": torch.tensor([item["time"] for item in batch], dtype=torch.float32),
        "event": torch.tensor([item["event"] for item in batch], dtype=torch.float32),
    }
    for key in ("visual", "text", "structured", "spatial", "critic"):
        dimension = batch[0][key].shape[1]
        tensor = torch.zeros(len(batch), max_nodes, dimension, dtype=torch.float32)
        for row, item in enumerate(batch):
            tensor[row, : item[key].shape[0]] = item[key]
        result[key] = tensor
    for key in ("quality_target", "diagnostic_value"):
        tensor = torch.zeros(len(batch), max_nodes, dtype=torch.float32)
        for row, item in enumerate(batch):
            tensor[row, : item[key].shape[0]] = item[key]
        result[key] = tensor
    raw_spatial = torch.zeros(len(batch), max_nodes, 2, dtype=torch.float32)
    mask = torch.zeros(len(batch), max_nodes, dtype=torch.bool)
    for row, item in enumerate(batch):
        size = len(item["roi_ids"])
        raw_spatial[row, :size] = item["raw_spatial"]
        mask[row, :size] = True
    result["raw_spatial"] = raw_spatial
    result["mask"] = mask
    return result
