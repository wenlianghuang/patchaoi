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
