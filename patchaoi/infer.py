"""Single-image inference: embed → anomaly map → segment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image

from .constants import IMAGE_SIZE
from .preprocess import PreprocessConfig, preprocess_pil
from .score import image_score
from .segment import (
    DefectRegion,
    SegmentConfig,
    extract_defect_regions,
    segment_anomaly_map,
    upsample_anomaly_map,
)
from .shape import ShapeConfig, ShapeResult, evaluate_ellipse_chip

if TYPE_CHECKING:
    from .backbone.dinov3 import Dinov3PatchEmbedWrapper
    from .bank import MemoryBank


@dataclass
class InferenceResult:
    embeddings: np.ndarray  # (H, W, C)
    anomaly_map: np.ndarray  # (H, W)
    anomaly_map_up: np.ndarray  # (S, S)
    mask: np.ndarray  # (S, S) uint8
    image_score: float
    is_ng: bool
    threshold: float
    shape_ng: bool = False
    shape_reason: str = ""
    regions: list[DefectRegion] = field(default_factory=list)


@torch.inference_mode()
def infer_one(
    model: "Dinov3PatchEmbedWrapper",
    bank: "MemoryBank",
    image: Image.Image,
    *,
    image_size: int = IMAGE_SIZE,
    segment_config: SegmentConfig | None = None,
    shape_config: ShapeConfig | None = None,
) -> InferenceResult:
    """Run full patch anomaly pipeline on one RGB image."""
    cfg = PreprocessConfig(image_size=image_size)
    device = getattr(model, "device", next(model.parameters()).device)
    pixel_values = preprocess_pil(image, cfg).to(device)
    emb = model(pixel_values).detach().float().cpu().numpy()[0]

    amap = bank.anomaly_map(emb)
    amap_up = upsample_anomaly_map(amap, size=image_size)
    score = image_score(amap, bank.meta.score_mode)
    threshold = float(bank.meta.threshold)

    seg_cfg = segment_config or SegmentConfig(threshold=threshold, image_size=image_size)
    if seg_cfg.threshold != threshold:
        threshold = float(seg_cfg.threshold)
    mask = segment_anomaly_map(amap_up, seg_cfg)

    shape_ng = False
    shape_reason = ""
    if shape_config is not None and shape_config.enabled:
        shape: ShapeResult = evaluate_ellipse_chip(image, shape_config)
        shape_ng = bool(shape.is_ng)
        shape_reason = shape.reason
        if shape.miss_mask.any():
            miss_up = cv2.resize(
                shape.miss_mask,
                (image_size, image_size),
                interpolation=cv2.INTER_NEAREST,
            )
            mask = np.maximum(mask, miss_up)

    regions = extract_defect_regions(
        mask, amap_up, min_area=seg_cfg.min_region_area
    )
    return InferenceResult(
        embeddings=emb,
        anomaly_map=amap,
        anomaly_map_up=amap_up,
        mask=mask,
        image_score=score,
        is_ng=score >= threshold or shape_ng,
        threshold=threshold,
        shape_ng=shape_ng,
        shape_reason=shape_reason,
        regions=regions,
    )
