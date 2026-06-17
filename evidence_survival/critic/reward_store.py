from __future__ import annotations

from pathlib import Path
from typing import Any

from evidence_survival.critic.evidence_packet import selection_key
from evidence_survival.utils import load_jsonl


class PrognosisCriticRewardStore:
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        exact_only: bool = False,
        min_jaccard: float = 0.5,
        nearest_neighbors: int = 3,
    ) -> None:
        self.exact_only = exact_only
        self.min_jaccard = float(min_jaccard)
        self.nearest_neighbors = max(1, int(nearest_neighbors))
        self.by_patient: dict[str, list[dict[str, Any]]] = {}
        self.exact: dict[tuple[str, str], dict[str, Any]] = {}
        self.lookups = 0
        self.exact_hits = 0
        self.nearest_hits = 0
        self.misses = 0
        for row in rows:
            patient_id = str(row.get("patient_id", ""))
            roi_ids = sorted(
                str(value)
                for value in row.get("selected_roi_ids", [])
            )
            if not patient_id or not roi_ids:
                continue
            normalized = {
                **row,
                "patient_id": patient_id,
                "selected_roi_ids": roi_ids,
                "selection_key": row.get("selection_key")
                or selection_key(roi_ids),
                "reward_score": float(row.get("reward_score", 0.0)),
            }
            self.by_patient.setdefault(patient_id, []).append(normalized)
            self.exact[
                (patient_id, str(normalized["selection_key"]))
            ] = normalized

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        **kwargs: Any,
    ) -> "PrognosisCriticRewardStore":
        return cls(load_jsonl(path), **kwargs)

    def score(
        self,
        patient_id: str,
        selected_roi_ids: list[str],
    ) -> float:
        match = self.match(patient_id, selected_roi_ids)
        return float(match.get("reward_score", 0.0)) if match else 0.0

    def match(
        self,
        patient_id: str,
        selected_roi_ids: list[str],
    ) -> dict[str, Any] | None:
        self.lookups += 1
        key = selection_key(selected_roi_ids)
        exact = self.exact.get((str(patient_id), key))
        if exact is not None:
            self.exact_hits += 1
            return {**exact, "match_type": "exact", "similarity": 1.0}
        if self.exact_only:
            self.misses += 1
            return None
        target = set(str(value) for value in selected_roi_ids)
        candidates = []
        for row in self.by_patient.get(str(patient_id), []):
            candidate = set(row["selected_roi_ids"])
            union = target | candidate
            similarity = len(target & candidate) / max(len(union), 1)
            if similarity >= self.min_jaccard:
                candidates.append((similarity, row))
        if not candidates:
            self.misses += 1
            return None
        candidates.sort(key=lambda value: value[0], reverse=True)
        neighbors = candidates[: self.nearest_neighbors]
        weight = sum(similarity for similarity, _ in neighbors)
        reward = sum(
            similarity * float(row["reward_score"])
            for similarity, row in neighbors
        ) / max(weight, 1e-12)
        self.nearest_hits += 1
        return {
            "patient_id": str(patient_id),
            "selection_key": key,
            "selected_roi_ids": sorted(target),
            "reward_score": float(reward),
            "match_type": "nearest_jaccard",
            "similarity": float(neighbors[0][0]),
            "neighbor_selection_keys": [
                row["selection_key"] for _, row in neighbors
            ],
        }

    def stats(self) -> dict[str, int]:
        return {
            "lookups": self.lookups,
            "exact_hits": self.exact_hits,
            "nearest_hits": self.nearest_hits,
            "misses": self.misses,
            "stored_rows": sum(
                len(rows) for rows in self.by_patient.values()
            ),
        }
