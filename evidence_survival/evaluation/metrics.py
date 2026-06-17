from __future__ import annotations

import math

import numpy as np


def concordance_index(
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
) -> float:
    concordant = 0.0
    comparable = 0
    for i in range(len(time)):
        for j in range(i + 1, len(time)):
            if event[i] == 1 and time[i] < time[j]:
                comparable += 1
                concordant += _pair_score(risk[i], risk[j])
            elif event[j] == 1 and time[j] < time[i]:
                comparable += 1
                concordant += _pair_score(risk[j], risk[i])
    return float(concordant / comparable) if comparable else float("nan")


def evaluate_predictions(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "events": 0, "c_index": float("nan")}
    time = np.asarray([row["time"] for row in rows], dtype=float)
    event = np.asarray([row["event"] for row in rows], dtype=int)
    risk = np.asarray([row["risk"] for row in rows], dtype=float)
    result = {
        "n": len(rows),
        "events": int(event.sum()),
        "c_index": concordance_index(time, event, risk),
    }
    for horizon in (12, 36, 60):
        probabilities = np.asarray(
            [row[f"survival_{horizon}m"] for row in rows],
            dtype=float,
        )
        known = ((event == 1) & (time <= horizon)) | (time > horizon)
        if known.any():
            target = (time > horizon).astype(float)
            result[f"brier_{horizon}m"] = float(
                np.mean((probabilities[known] - target[known]) ** 2)
            )
            result[f"brier_{horizon}m_n"] = int(known.sum())
        else:
            result[f"brier_{horizon}m"] = float("nan")
            result[f"brier_{horizon}m_n"] = 0
    return result


def _pair_score(higher_risk: float, lower_risk: float) -> float:
    if higher_risk > lower_risk:
        return 1.0
    if math.isclose(higher_risk, lower_risk):
        return 0.5
    return 0.0
