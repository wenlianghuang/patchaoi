"""Geometry rules that patch cosine cannot see (missing corner, broken oval).

Patch score compares local appearance. A chipped tablet still looks like
"white edge against gray", so max-score can stay below threshold. This module
compares the pill silhouette to an expected oval.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

FILL_BGR = (128, 128, 128)


@dataclass(frozen=True)
class ShapeConfig:
    """Ellipse / missing-corner rule. Opt-in; credit_card ignores this.
    C++ enables the same rule with patchaoi_infer --shape.
    """

    enabled: bool = True
    expected_ar: float = 2.12
    ar_deficit_threshold: float = 0.05
    symmetry_threshold: float = 0.055
    min_area_frac: float = 0.08
    max_area_frac: float = 0.55


@dataclass
class ShapeResult:
    ar: float
    ar_deficit: float
    symmetry: float
    is_ng: bool
    reason: str
    miss_mask: np.ndarray  # uint8, same HxW as the input image


def shape_config_from_yaml(cfg: dict, category: str) -> ShapeConfig | None:
    raw = (cfg or {}).get("shape") or {}
    if not raw.get("enabled"):
        return None
    allowed = raw.get("categories") or ["medicine"]
    if category not in allowed:
        return None
    return ShapeConfig(
        enabled=True,
        expected_ar=float(raw.get("expected_ar", 2.12)),
        ar_deficit_threshold=float(raw.get("ar_deficit_threshold", 0.05)),
        symmetry_threshold=float(raw.get("symmetry_threshold", 0.055)),
        min_area_frac=float(raw.get("min_area_frac", 0.08)),
        max_area_frac=float(raw.get("max_area_frac", 0.55)),
    )


def _pill_mask(bgr: np.ndarray) -> np.ndarray:
    """Foreground of a cropped white tablet on gray fill (post crop_medicine)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    m_hsv = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
    chroma = np.hypot(
        lab[:, :, 1].astype(np.int16) - 128,
        lab[:, :, 2].astype(np.int16) - 128,
    )
    m_lab = ((lab[:, :, 0] > 150) & (chroma < 28)).astype(np.uint8) * 255
    mask = cv2.bitwise_and(m_hsv, m_lab)
    gray = np.abs(bgr.astype(np.int16) - np.array(FILL_BGR, dtype=np.int16)).max(axis=2)
    mask[gray < 18] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)


def _empty(h: int, w: int, reason: str) -> ShapeResult:
    return ShapeResult(
        ar=0.0,
        ar_deficit=0.0,
        symmetry=0.0,
        is_ng=False,
        reason=reason,
        miss_mask=np.zeros((h, w), dtype=np.uint8),
    )


def evaluate_ellipse_chip(
    image: Image.Image,
    config: ShapeConfig | None = None,
) -> ShapeResult:
    """NG when the silhouette is too short for an oval or strongly asymmetric.

    Expects a cropped tablet (gray background). Uncropped desk photos are skipped.
    """
    cfg = config or ShapeConfig()
    rgb = np.asarray(image.convert("RGB"))
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    h, w = bgr.shape[:2]
    mask = _pill_mask(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return _empty(h, w, "no_contour")
    contour = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    frac = area / float(h * w)
    if frac < cfg.min_area_frac or frac > cfg.max_area_frac:
        return _empty(h, w, "not_cropped")

    (cx, cy), (rw, rh), angle = cv2.minAreaRect(contour)
    if rw < rh:
        angle += 90.0
        rw, rh = rh, rw
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(rot > 0)
    if len(xs) < 8:
        return _empty(h, w, "empty_rot")
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    roi = rot[y0 : y1 + 1, x0 : x1 + 1]
    rh_px, rw_px = roi.shape[:2]
    ar = float(rw_px) / float(max(rh_px, 1))
    ar_deficit = max(0.0, 1.0 - ar / max(cfg.expected_ar, 1e-6))

    col = (roi > 0).sum(axis=0).astype(np.float64)
    profile = np.interp(np.linspace(0, rw_px - 1, 64), np.arange(rw_px), col)
    norm = profile / (profile.max() + 1e-6)
    symmetry = float(np.mean(np.abs(norm - norm[::-1])))

    is_ng = ar_deficit >= cfg.ar_deficit_threshold or symmetry >= cfg.symmetry_threshold
    reasons = []
    if ar_deficit >= cfg.ar_deficit_threshold:
        reasons.append(f"ar={ar:.2f}")
    if symmetry >= cfg.symmetry_threshold:
        reasons.append(f"sym={symmetry:.3f}")
    reason = "chip:" + ",".join(reasons) if is_ng else "ok"

    miss_mask = np.zeros((h, w), dtype=np.uint8)
    if is_ng:
        cap = max(rw_px // 8, 3)
        left_end = float((roi[:, :cap] > 0).mean())
        right_end = float((roi[:, rw_px - cap :] > 0).mean())
        exp_w = int(round(rh_px * cfg.expected_ar))
        pad = max(0, exp_w - rw_px)
        # The broken end is flatter (higher fill) than the intact rounded cap.
        # Missing material lies beyond that flatter end.
        ell_x0 = x0 - pad if left_end >= right_end else x0
        center = (ell_x0 + exp_w // 2, y0 + rh_px // 2)
        axes = (max(exp_w // 2, 1), max(rh_px // 2, 1))
        rot_miss = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(rot_miss, center, axes, 0, 0, 360, 255, thickness=-1)
        rot_miss[rot > 0] = 0
        inverse = cv2.invertAffineTransform(matrix)
        miss_mask = cv2.warpAffine(rot_miss, inverse, (w, h), flags=cv2.INTER_NEAREST)

    return ShapeResult(
        ar=ar,
        ar_deficit=float(ar_deficit),
        symmetry=symmetry,
        is_ng=is_ng,
        reason=reason,
        miss_mask=miss_mask,
    )
