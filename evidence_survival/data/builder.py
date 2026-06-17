from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evidence_survival.utils import load_jsonl, save_json


STRUCTURED_COLUMNS = [
    "tumor_score",
    "diagnostic_value",
    "necrosis_score",
    "poor_differentiation_score",
    "lymphocyte_infiltration_score",
    "intestinal_type_score",
    "diffuse_type_score",
    "signet_ring_cell_score",
    "artifact_score",
    "uncertainty",
]

CRITIC_COLUMNS = [
    "critic_visual_support",
    "critic_diagnostic_value",
    "critic_artifact_penalty",
    "critic_uncertainty",
    "critic_tumor_supported",
    "critic_morphology_supported",
    "critic_needs_20x",
    "critic_reliability",
]

SPATIAL_COLUMNS = [
    "spatial_x",
    "spatial_y",
    "spatial_magnification",
    "spatial_direct_coordinate",
    "spatial_center_rank",
]


def build_evidence_dataset(
    *,
    roi_table_path: str | Path,
    evidence_table_path: str | Path,
    survival_table_path: str | Path,
    critic_scores_path: str | Path,
    workspace_root: str | Path,
    output_dir: str | Path,
    quality_flags: list[str] | None = None,
    max_rois_per_patient: int = 20,
) -> dict[str, Any]:
    workspace = Path(workspace_root).resolve()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rois = pd.read_csv(roi_table_path).fillna("")
    evidence = pd.read_csv(evidence_table_path).fillna("")
    survival = pd.read_csv(survival_table_path)
    survival["patient_id"] = survival["patient_id"].astype(str)
    if quality_flags:
        survival = survival[survival["quality_flag"].isin(quality_flags)].copy()

    rois["patient_id"] = rois["patient_id"].astype(str)
    evidence["patient_id"] = evidence["patient_id"].astype(str)
    evidence = evidence.rename(columns={"roi_id": "candidate_roi_id"})
    merged = evidence.merge(
        rois,
        on=["patient_id", "candidate_roi_id"],
        how="left",
        suffixes=("_evidence", "_candidate"),
        validate="many_to_one",
    )
    merged = merged[merged["patient_id"].isin(survival["patient_id"])].copy()
    critic_map = _roi_critic_map(load_jsonl(critic_scores_path))
    failures = []
    records = []
    for patient_id, patient_rows in merged.groupby("patient_id", sort=True):
        patient_rows = patient_rows.copy()
        patient_rows["_priority"] = pd.to_numeric(
            patient_rows.get("priority_score", 0.0), errors="coerce"
        ).fillna(0.0)
        patient_rows["_diagnostic"] = pd.to_numeric(
            patient_rows.get("score_diagnostic_value", 0.0), errors="coerce"
        ).fillna(0.0)
        patient_rows = patient_rows.sort_values(
            ["_priority", "_diagnostic"],
            ascending=False,
        ).head(max_rois_per_patient)
        x_values = _numeric_series(patient_rows, "level0_center_x")
        y_values = _numeric_series(patient_rows, "level0_center_y")
        x_min, x_span = _range(x_values)
        y_min, y_span = _range(y_values)
        for row in patient_rows.to_dict("records"):
            roi_id = str(row["candidate_roi_id"])
            image_path = _resolve_image_path(
                row.get("roi_path_evidence") or row.get("roi_path_candidate"),
                workspace,
            )
            description = str(
                row.get("roi_observation")
                or row.get("short_observation")
                or row.get("short_pattern")
                or ""
            ).strip()
            if not image_path.exists():
                failures.append(
                    {
                        "patient_id": patient_id,
                        "roi_id": roi_id,
                        "reason": "missing_roi_image",
                        "path": str(image_path),
                    }
                )
                continue
            if not description:
                failures.append(
                    {
                        "patient_id": patient_id,
                        "roi_id": roi_id,
                        "reason": "missing_description",
                    }
                )
                continue
            critic = critic_map.get((patient_id, roi_id), {})
            structured = {
                name: _score(row, f"score_{name}", name)
                for name in STRUCTURED_COLUMNS
            }
            reliability = _critic_reliability(critic, structured)
            x = _float(row.get("level0_center_x"), 0.0)
            y = _float(row.get("level0_center_y"), 0.0)
            record = {
                "patient_id": patient_id,
                "roi_id": roi_id,
                "slide_id": str(row.get("slide_id_evidence") or row.get("slide_id_candidate") or ""),
                "grid_id": str(row.get("grid_id_evidence") or row.get("grid_id_candidate") or ""),
                "image_path": str(image_path),
                "description": description,
                "selection_reason": str(row.get("global_reason", "")),
                "diagnostic_question": str(row.get("diagnostic_question", "")),
                "recommended_action": str(row.get("recommended_action", "")),
                "roi_group": str(row.get("roi_group", "")),
                **structured,
                "spatial_x": (x - x_min) / x_span,
                "spatial_y": (y - y_min) / y_span,
                "spatial_magnification": _float(
                    row.get("target_magnification") or row.get("magnification"),
                    10.0,
                )
                / 20.0,
                "spatial_direct_coordinate": float(
                    str(row.get("center_source", "")) == "llm_direct_coordinate"
                ),
                "spatial_center_rank": min(
                    _float(row.get("center_rank"), 1.0) / 10.0,
                    1.0,
                ),
                "critic_visual_support": _float(
                    critic.get("visual_evidence_score"), structured["diagnostic_value"]
                ),
                "critic_diagnostic_value": _float(
                    critic.get("diagnostic_value_score"),
                    structured["diagnostic_value"],
                ),
                "critic_artifact_penalty": _float(
                    critic.get("artifact_penalty"), structured["artifact_score"]
                ),
                "critic_uncertainty": _float(
                    critic.get("uncertainty_score"), structured["uncertainty"]
                ),
                "critic_tumor_supported": float(
                    critic.get("tumor_presence_supported", False)
                ),
                "critic_morphology_supported": float(
                    critic.get("morphology_claim_supported", False)
                ),
                "critic_needs_20x": float(
                    critic.get("needs_20x_recheck", False)
                ),
                "critic_reliability": reliability,
                "critic_comment": str(critic.get("critic_comment", "")),
            }
            records.append(record)

    nodes = pd.DataFrame(records)
    if nodes.empty:
        raise ValueError("No valid evidence nodes were constructed.")
    patients = survival[survival["patient_id"].isin(nodes["patient_id"])].copy()
    counts = nodes.groupby("patient_id").size().rename("num_evidence_nodes")
    patients = patients.merge(counts, on="patient_id", how="inner")
    nodes.to_csv(output / "evidence_nodes.csv", index=False, encoding="utf-8")
    patients.to_csv(output / "patients.csv", index=False, encoding="utf-8")
    pd.DataFrame(failures).to_csv(
        output / "build_failures.csv",
        index=False,
        encoding="utf-8",
    )
    summary = {
        "patients": int(len(patients)),
        "events": int(patients["event"].sum()),
        "evidence_nodes": int(len(nodes)),
        "mean_nodes_per_patient": float(counts.mean()),
        "splits": {
            split: {
                "patients": int(len(group)),
                "events": int(group["event"].sum()),
            }
            for split, group in patients.groupby("split")
        },
        "critic_coverage": int(
            (nodes["critic_comment"].astype(str).str.len() > 0).sum()
        ),
        "failures": len(failures),
        "recommended_actions": dict(Counter(nodes["recommended_action"])),
        "structured_columns": STRUCTURED_COLUMNS,
        "spatial_columns": SPATIAL_COLUMNS,
        "critic_columns": CRITIC_COLUMNS,
    }
    save_json(output / "dataset_summary.json", summary)
    return summary


def _roi_critic_map(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict]:
    result = {}
    for row in rows:
        patient_id = str(row.get("patient_id", ""))
        actions = [
            action
            for action in row.get("trajectory", [])
            if action.get("action_type") == "select_roi_10x"
        ]
        vlm_rows = row.get("vlm_critic", [])
        for action, critic in zip(actions, vlm_rows):
            roi_id = str(action.get("target_roi_id", ""))
            if roi_id:
                result[(patient_id, roi_id)] = critic
    return result


def _critic_reliability(
    critic: dict[str, Any],
    structured: dict[str, float],
) -> float:
    visual = _float(
        critic.get("visual_evidence_score"), structured["diagnostic_value"]
    )
    diagnostic = _float(
        critic.get("diagnostic_value_score"), structured["diagnostic_value"]
    )
    artifact = _float(
        critic.get("artifact_penalty"), structured["artifact_score"]
    )
    uncertainty = _float(
        critic.get("uncertainty_score"), structured["uncertainty"]
    )
    support = 0.5 * float(critic.get("morphology_claim_supported", visual >= 0.5))
    score = (
        0.30 * visual
        + 0.25 * diagnostic
        + 0.15 * (1.0 - artifact)
        + 0.15 * (1.0 - uncertainty)
        + 0.15 * support
    )
    return float(np.clip(score, 0.0, 1.0))


def _resolve_image_path(value: Any, workspace: Path) -> Path:
    path = Path(str(value or "").strip())
    if path.is_absolute():
        return path.resolve()
    return (workspace / path).resolve()


def _score(row: dict[str, Any], *keys: str) -> float:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return float(np.clip(_float(value, 0.0), 0.0, 1.0))
    return 0.0


def _numeric_series(table: pd.DataFrame, column: str) -> pd.Series:
    if column not in table:
        return pd.Series(np.zeros(len(table)), index=table.index)
    return pd.to_numeric(table[column], errors="coerce").fillna(0.0)


def _range(values: pd.Series) -> tuple[float, float]:
    minimum = float(values.min()) if len(values) else 0.0
    maximum = float(values.max()) if len(values) else 1.0
    return minimum, max(maximum - minimum, 1.0)


def _float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
        return parsed if np.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default
