"""AUROC / PRO / FPR-FNR threshold curves for MVTec evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.metrics import auc, roc_auc_score


@dataclass
class ThresholdCurve:
    thresholds: np.ndarray
    fpr: np.ndarray  # overkill proxy: good → NG
    fnr: np.ndarray  # underkill proxy: defect → OK
    tpr: np.ndarray


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.min() == labels.max():
        raise ValueError("Need both good and defect labels for AUROC")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    max_pixels: int = 5_000_000,
    seed: int = 42,
) -> float:
    """Pixel-level AUROC with optional subsampling for memory."""
    y_true = np.asarray(y_true, dtype=np.uint8).ravel()
    y_score = np.asarray(y_score, dtype=np.float32).ravel()
    if y_true.min() == y_true.max():
        raise ValueError("Need both normal and anomalous pixels for AUROC")
    if y_true.size > max_pixels:
        rng = np.random.default_rng(seed)
        idx = rng.choice(y_true.size, size=max_pixels, replace=False)
        y_true = y_true[idx]
        y_score = y_score[idx]
    return float(roc_auc_score(y_true, y_score))


def threshold_curve_image(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    num_thresholds: int = 100,
) -> ThresholdCurve:
    """Image-level FPR/FNR vs threshold (overkill / underkill proxy)."""
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    lo, hi = float(scores.min()), float(scores.max())
    if hi <= lo:
        hi = lo + 1e-6
    thresholds = np.linspace(lo, hi, num_thresholds)
    good = labels == 0
    defect = labels == 1
    n_good = max(int(good.sum()), 1)
    n_defect = max(int(defect.sum()), 1)

    fpr = np.empty(num_thresholds, dtype=np.float64)
    fnr = np.empty(num_thresholds, dtype=np.float64)
    tpr = np.empty(num_thresholds, dtype=np.float64)
    for i, t in enumerate(thresholds):
        pred_ng = scores >= t
        fpr[i] = float(pred_ng[good].sum()) / n_good
        fnr[i] = float((~pred_ng[defect]).sum()) / n_defect
        tpr[i] = float(pred_ng[defect].sum()) / n_defect
    return ThresholdCurve(thresholds=thresholds, fpr=fpr, fnr=fnr, tpr=tpr)


def _region_masks(binary_mask: np.ndarray) -> list[np.ndarray]:
    """Split binary mask into connected region boolean masks."""
    mask = (np.asarray(binary_mask) > 0).astype(np.uint8)
    n_labels, labels = cv2.connectedComponents(mask)
    regions: list[np.ndarray] = []
    for label_id in range(1, n_labels):
        regions.append(labels == label_id)
    return regions


def compute_pro(
    gt_masks: list[np.ndarray],
    anomaly_maps: list[np.ndarray],
    good_amaps: list[np.ndarray],
    *,
    max_fpr: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """PRO score: mean per-region recall integrated over FPR ∈ [0, max_fpr].

    Follows MVTec AD benchmark convention (integrate per-region overlap vs
    false-positive rate on good pixels).
    """
    if not gt_masks or not anomaly_maps:
        raise ValueError("Need defect maps and GT for PRO")
    if len(gt_masks) != len(anomaly_maps):
        raise ValueError("gt_masks and anomaly_maps length mismatch")

    # Precompute regions per image
    all_regions: list[np.ndarray] = []
    region_amaps: list[np.ndarray] = []
    for gt, amap in zip(gt_masks, anomaly_maps):
        amap = np.asarray(amap, dtype=np.float32)
        for region in _region_masks(gt):
            all_regions.append(region)
            region_amaps.append(amap)

    if not all_regions:
        return 0.0

    good_scores = np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in good_amaps])
    if good_scores.size == 0:
        raise ValueError("Need good anomaly maps for PRO FPR axis")

    thresholds = np.linspace(float(good_scores.max()), float(good_scores.min()), num_thresholds)
    fprs: list[float] = []
    pros: list[float] = []

    for t in thresholds:
        fpr = float((good_scores > t).mean())
        overlaps: list[float] = []
        for region, amap in zip(all_regions, region_amaps):
            region_size = int(region.sum())
            if region_size == 0:
                continue
            hit = float((amap[region] > t).sum()) / region_size
            overlaps.append(hit)
        if not overlaps:
            continue
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    if len(fprs) < 2:
        return float(pros[0]) if pros else 0.0

    order = np.argsort(fprs)
    fprs_sorted = np.asarray(fprs, dtype=np.float64)[order]
    pros_sorted = np.asarray(pros, dtype=np.float64)[order]

    keep = np.concatenate([[True], np.diff(fprs_sorted) > 1e-12])
    fprs_sorted = fprs_sorted[keep]
    pros_sorted = pros_sorted[keep]

    clip = fprs_sorted <= max_fpr
    if clip.sum() < 2:
        return float(pros_sorted[clip].mean()) if clip.any() else 0.0

    f_clip = fprs_sorted[clip]
    p_clip = pros_sorted[clip]
    if f_clip[-1] < max_fpr:
        # linear extrapolation to max_fpr
        f_clip = np.append(f_clip, max_fpr)
        p_clip = np.append(p_clip, p_clip[-1])

    return float(auc(f_clip, p_clip) / max_fpr)


def curve_to_records(curve: ThresholdCurve) -> list[dict[str, float]]:
    return [
        {
            "threshold": float(curve.thresholds[i]),
            "fpr_overkill": float(curve.fpr[i]),
            "fnr_underkill": float(curve.fnr[i]),
            "tpr": float(curve.tpr[i]),
        }
        for i in range(len(curve.thresholds))
    ]
