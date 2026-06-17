from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from evidence_survival.data.builder import (
    CRITIC_COLUMNS,
    SPATIAL_COLUMNS,
    STRUCTURED_COLUMNS,
)
from evidence_survival.utils import save_json


def make_demo_dataset(
    output_root: str | Path,
    *,
    patient_count: int = 8,
    rois_per_patient: int = 3,
) -> dict[str, Any]:
    if patient_count < 6:
        raise ValueError("Demo data requires at least six patients.")
    if rois_per_patient < 2:
        raise ValueError("Demo data requires at least two ROIs per patient.")
    root = Path(output_root)
    processed = root / "processed"
    images = root / "demo_images"
    processed.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    patient_rows = []
    node_rows = []
    for patient_index in range(patient_count):
        patient_id = f"demo-{patient_index + 1:03d}"
        split = _split(patient_index, patient_count)
        event = int(patient_index % 3 == 0)
        time = float(10 + patient_index * 8)
        patient_rows.append(
            {
                "patient_id": patient_id,
                "time": time,
                "event": event,
                "split": split,
                "quality_flag": "usable",
                "num_evidence_nodes": rois_per_patient,
            }
        )
        for roi_index in range(rois_per_patient):
            roi_id = f"{patient_id}_roi_{roi_index + 1:03d}"
            image_path = images / f"{roi_id}.png"
            _make_image(image_path, rng, patient_index, roi_index)
            severity = min(
                1.0,
                0.15 + 0.08 * patient_index + 0.05 * roi_index,
            )
            row = {
                "patient_id": patient_id,
                "roi_id": roi_id,
                "slide_id": f"{patient_id}_slide",
                "grid_id": f"G{roi_index + 1}",
                "image_path": str(image_path.resolve()),
                "description": (
                    "Synthetic glandular morphology with variable stromal "
                    f"reaction and severity score {severity:.2f}."
                ),
                "selection_reason": "synthetic_demo",
                "diagnostic_question": "smoke_test_only",
                "recommended_action": "retain",
                "roi_group": "demo",
            }
            for column in STRUCTURED_COLUMNS:
                row[column] = severity
            row["artifact_score"] = 0.1 + 0.05 * roi_index
            row["uncertainty"] = 0.2
            for column in SPATIAL_COLUMNS:
                row[column] = 0.0
            row["spatial_x"] = roi_index / max(rois_per_patient - 1, 1)
            row["spatial_y"] = patient_index / max(patient_count - 1, 1)
            row["spatial_magnification"] = 0.5
            row["spatial_direct_coordinate"] = float(roi_index == 0)
            row["spatial_center_rank"] = (roi_index + 1) / 10.0
            for column in CRITIC_COLUMNS:
                row[column] = 0.7
            row["critic_artifact_penalty"] = row["artifact_score"]
            row["critic_uncertainty"] = row["uncertainty"]
            row["critic_reliability"] = 0.75
            row["critic_comment"] = "Synthetic smoke-test evidence."
            node_rows.append(row)
    nodes = pd.DataFrame(node_rows)
    patients = pd.DataFrame(patient_rows)
    nodes.to_csv(processed / "evidence_nodes.csv", index=False)
    patients.to_csv(processed / "patients.csv", index=False)
    summary = {
        "synthetic": True,
        "clinical_use": False,
        "patients": len(patients),
        "events": int(patients["event"].sum()),
        "evidence_nodes": len(nodes),
        "output": str(processed.resolve()),
    }
    save_json(processed / "dataset_summary.json", summary)
    return summary


def _split(index: int, total: int) -> str:
    train_end = max(2, int(total * 0.6))
    val_end = max(train_end + 1, int(total * 0.8))
    if index < train_end:
        return "train"
    if index < val_end:
        return "val"
    return "test"


def _make_image(
    path: Path,
    rng: np.random.Generator,
    patient_index: int,
    roi_index: int,
) -> None:
    base = rng.integers(120, 230, size=(224, 224, 3), dtype=np.uint8)
    base[..., 0] = np.clip(
        base[..., 0].astype(int) + patient_index * 2,
        0,
        255,
    )
    base[..., 2] = np.clip(
        base[..., 2].astype(int) - roi_index * 5,
        0,
        255,
    )
    Image.fromarray(base.astype(np.uint8), mode="RGB").save(path)
