"""Visualization helpers for anomaly heatmaps and segmentation masks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from .segment import DefectRegion


def _to_rgb_uint8(image: Image.Image, size: tuple[int, int] | None = None) -> np.ndarray:
    rgb = image.convert("RGB")
    if size is not None and rgb.size != size:
        rgb = rgb.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.uint8)


def heatmap_color(anomaly_map_up: np.ndarray) -> np.ndarray:
    """Map float anomaly map (H,W) to BGR color image via JET colormap."""
    amap = np.asarray(anomaly_map_up, dtype=np.float32)
    lo, hi = float(amap.min()), float(amap.max())
    if hi > lo:
        norm = (amap - lo) / (hi - lo)
    else:
        norm = np.zeros_like(amap)
    u8 = (norm * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_JET)


def overlay_heatmap(
    image: Image.Image,
    anomaly_map_up: np.ndarray,
    *,
    alpha: float = 0.45,
    size: int | None = None,
) -> np.ndarray:
    """Return RGB uint8 image with heatmap blended on top."""
    if size is None:
        size = anomaly_map_up.shape[0]
    base = _to_rgb_uint8(image, (size, size))
    color_bgr = heatmap_color(anomaly_map_up)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    blended = (
        (1.0 - alpha) * base.astype(np.float32) + alpha * color_rgb.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)
    return blended


def overlay_mask(
    image: Image.Image,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (255, 64, 64),
    alpha: float = 0.45,
    size: int | None = None,
    regions: list[DefectRegion] | None = None,
) -> np.ndarray:
    """Return RGB uint8 image with predicted mask blended on top."""
    if size is None:
        size = mask.shape[0]
    base = _to_rgb_uint8(image, (size, size)).astype(np.float32)
    m = np.asarray(mask)
    if m.shape != (size, size):
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    overlay = base.copy()
    sel = m > 0
    tint = np.array(color, dtype=np.float32)
    overlay[sel] = (1.0 - alpha) * overlay[sel] + alpha * tint
    rgb = overlay.clip(0, 255).astype(np.uint8)
    if regions:
        rgb = draw_region_boxes(rgb, regions)
    return rgb


def draw_region_boxes(
    rgb: np.ndarray,
    regions: list[DefectRegion],
    *,
    color: tuple[int, int, int] = (255, 220, 0),
) -> np.ndarray:
    """Draw bbox + index on an RGB uint8 image. Does not mutate ``rgb``."""
    out = rgb.copy()
    for i, region in enumerate(regions, start=1):
        x, y, w, h = region.bbox
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), color, 2)
        label = f"#{i} {region.area}px"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y - 4, th + 2)
        cv2.rectangle(out, (x, ty - th - 2), (x + tw + 4, ty + 2), (0, 0, 0), thickness=-1)
        cv2.putText(
            out,
            label,
            (x + 2, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return out


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), thickness=-1)
    cv2.putText(
        out,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def make_triptych(
    image: Image.Image,
    anomaly_map_up: np.ndarray,
    mask: np.ndarray,
    *,
    title: str = "",
    score: float | None = None,
    threshold: float | None = None,
    is_ng: bool | None = None,
    image_size: int | None = None,
    note: str = "",
    regions: list[DefectRegion] | None = None,
) -> np.ndarray:
    """Horizontal panel: original | heatmap overlay | mask overlay."""
    size = image_size or anomaly_map_up.shape[0]
    original = _to_rgb_uint8(image, (size, size))
    heat = overlay_heatmap(image, anomaly_map_up, size=size)
    masked = overlay_mask(image, mask, size=size, regions=regions)

    panels = [
        _label(original, "original"),
        _label(heat, "heatmap"),
        _label(masked, "pred mask"),
    ]
    canvas = np.concatenate(panels, axis=1)

    if title or score is not None:
        pil = Image.fromarray(canvas)
        draw = ImageDraw.Draw(pil)
        status = ""
        if is_ng is not None:
            status = "NG" if is_ng else "OK"
        parts = [p for p in [title, status] if p]
        if score is not None:
            thr = f" thr={threshold:.4f}" if threshold is not None else ""
            parts.append(f"score={score:.4f}{thr}")
        if note:
            parts.append(note)
        draw.rectangle((0, canvas.shape[0] - 24, canvas.shape[1], canvas.shape[0]), fill=(0, 0, 0))
        draw.text((8, canvas.shape[0] - 20), "  ".join(parts), fill=(255, 255, 255))
        return np.asarray(pil)
    return canvas


def save_triptych(path: Path, triptych_rgb: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(triptych_rgb).save(path)
