"""Anomaly scoring helpers (shared by Python verify + C++ logic spec)."""

from __future__ import annotations

import numpy as np


def image_score(anomaly_map: np.ndarray, mode: str = "max") -> float:
    if mode == "max":
        return float(anomaly_map.max())
    if mode == "mean":
        return float(anomaly_map.mean())
    if mode.startswith("topk"):
        k = int(mode.replace("topk", "") or "5")
        flat = np.sort(anomaly_map.ravel())[::-1]
        k = min(k, flat.size)
        return float(flat[:k].mean())
    raise ValueError(f"Unknown score mode: {mode}")


def calibrate_threshold(
    scores_good: list[float],
    scores_defect: list[float] | None = None,
    false_positive_rate: float = 0.05,
) -> float:
    """Suggest threshold from good scores (optional defect midpoint if separable)."""
    if not scores_good:
        raise ValueError("Need at least one good score")
    good = np.asarray(scores_good, dtype=np.float64)
    q = np.clip(1.0 - false_positive_rate, 0.0, 1.0) * 100.0
    thr = float(np.percentile(good, q))
    if scores_defect:
        defect = np.asarray(scores_defect, dtype=np.float64)
        if defect.min() > good.max():
            thr = float((good.max() + defect.min()) / 2.0)
    return thr
