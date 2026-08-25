"""Anomaly map upsample, threshold segmentation, and morphology."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .constants import IMAGE_SIZE


@dataclass(frozen=True)
class SegmentConfig:
    """Pixel-level segmentation from upsampled anomaly map."""

    threshold: float
    image_size: int = IMAGE_SIZE
    morph_kernel: int = 3
    normalize: bool = False
    min_region_area: int = 32


@dataclass(frozen=True)
class DefectRegion:
    """One connected blob on the predicted mask (production-style defect)."""

    area: int
    area_ratio: float
    bbox: tuple[int, int, int, int]  # x, y, w, h
    max_score: float
    mean_score: float
    centroid: tuple[float, float]

    def to_jsonable(self) -> dict[str, object]:
        return {
            "area": self.area,
            "area_ratio": self.area_ratio,
            "bbox": [self.bbox[0], self.bbox[1], self.bbox[2], self.bbox[3]],
            "max_score": self.max_score,
            "mean_score": self.mean_score,
            "centroid": [self.centroid[0], self.centroid[1]],
        }


def upsample_anomaly_map(
    anomaly_map: np.ndarray,
    size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Bilinear upsample (H, W) patch-level map → (size, size) float32."""
    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.ndim != 2:
        raise ValueError(f"anomaly_map must be (H, W), got {amap.shape}")
    if amap.shape == (size, size):
        return amap.copy()
    return cv2.resize(amap, (size, size), interpolation=cv2.INTER_LINEAR)


def segment_anomaly_map(
    anomaly_map_up: np.ndarray,
    config: SegmentConfig,
) -> np.ndarray:
    """Threshold upsampled map and apply morphology open/close.

    Returns uint8 binary mask with values 0 or 255.
    """
    amap = np.asarray(anomaly_map_up, dtype=np.float32)
    if amap.ndim != 2:
        raise ValueError(f"anomaly_map_up must be (H, W), got {amap.shape}")

    if config.normalize:
        lo = float(amap.min())
        hi = float(amap.max())
        if hi > lo:
            amap = (amap - lo) / (hi - lo)
        else:
            amap = np.zeros_like(amap)

    mask = (amap >= config.threshold).astype(np.uint8) * 255
    k = max(int(config.morph_kernel), 1)
    if k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def mask_area_ratio(mask: np.ndarray) -> float:
    """Fraction of pixels marked anomalous."""
    m = np.asarray(mask)
    if m.size == 0:
        return 0.0
    return float((m > 0).sum()) / float(m.size)


def extract_defect_regions(
    mask: np.ndarray,
    anomaly_map: np.ndarray,
    *,
    min_area: int = 32,
) -> list[DefectRegion]:
    """Split a binary mask into connected blobs with area, bbox, and scores.

    Tiny components below ``min_area`` are dropped so a single noisy patch
    does not show up as a production defect. The input mask is not modified.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.ndim != 2 or binary.size == 0 or int(binary.max()) == 0:
        return []

    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.shape != binary.shape:
        amap = cv2.resize(
            amap,
            (binary.shape[1], binary.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    n_pixels = float(binary.size)
    min_area = max(int(min_area), 1)
    regions: list[DefectRegion] = []
    for label_id in range(1, n_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        blob = labels == label_id
        scores = amap[blob]
        regions.append(
            DefectRegion(
                area=area,
                area_ratio=area / n_pixels,
                bbox=(x, y, w, h),
                max_score=float(scores.max()) if scores.size else 0.0,
                mean_score=float(scores.mean()) if scores.size else 0.0,
                centroid=(float(centroids[label_id, 0]), float(centroids[label_id, 1])),
            )
        )
    regions.sort(key=lambda region: region.max_score, reverse=True)
    return regions
