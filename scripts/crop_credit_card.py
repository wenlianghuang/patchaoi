#!/usr/bin/env python3
"""Crop credit_card photos to a canonical card-face ROI.

Practice imaging fix for SPEC.md §3–4: score should see the plastic card,
not the desk / hair. Originals are kept under data/custom/credit_card/_uncropped/.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import click
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT / "data" / "custom" / "credit_card"
UNCROPPED = CATEGORY / "_uncropped"
CARD_AR = 85.60 / 53.98
OUT_W = 900
OUT_H = int(round(OUT_W * CARD_AR))
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def order_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(diff)], pts[np.argmax(s)], pts[np.argmax(diff)]],
        dtype=np.float32,
    )


def green_mask(bgr: np.ndarray) -> np.ndarray:
    """Bright saturated green (the LINE card body, not dark nearby clutter)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 40, 70), (95, 255, 255))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.morphologyEx(green, cv2.MORPH_CLOSE, k, iterations=1)


def best_card_contour(bgr: np.ndarray) -> np.ndarray:
    mask = green_mask(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("no card contour")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = bgr.shape[:2]
    min_area = 0.03 * h * w
    best = None
    best_area = 0.0
    for contour in cnts:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        roi = hsv[y : y + bh, x : x + bw]
        if float(roi[:, :, 1].mean()) < 50 or float(roi[:, :, 2].mean()) < 90:
            continue
        if area > best_area:
            best_area = area
            best = contour
    if best is None:
        raise RuntimeError("no bright green card contour")
    return best


def _green_on_right_score(bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    w = bgr.shape[1]
    left = hsv[:, : w // 4]
    right = hsv[:, w - w // 4 :]
    green = (35, 35, 35), (95, 255, 255)
    left_g = float(cv2.inRange(left, *green).mean())
    right_g = float(cv2.inRange(right, *green).mean())
    return right_g - left_g


def _sally_in_bottom(bgr: np.ndarray) -> bool:
    """Yellow chick sits on the lower half of this card face."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (18, 80, 80), (38, 255, 255))
    ys = np.where(yellow > 0)[0]
    if len(ys) < 80:
        return True
    return float(ys.mean()) >= 0.45 * bgr.shape[0]


def canonicalize(warp: np.ndarray) -> np.ndarray:
    """Gray Visa strip on the left; Sally (yellow) toward the bottom."""
    portrait = []
    im = warp
    for _ in range(4):
        if im.shape[0] >= im.shape[1]:
            portrait.append(im)
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    if not portrait:
        portrait = [warp]
    best = max(portrait, key=_green_on_right_score)
    if not _sally_in_bottom(best):
        best = cv2.flip(best, 0)
    return best


def tighten(warp: np.ndarray, pad: float = 0.03) -> np.ndarray:
    """Drop leftover desk after the perspective warp."""
    try:
        contour = best_card_contour(warp)
    except RuntimeError:
        return warp
    x, y, w, h = cv2.boundingRect(contour)
    # include the gray Visa strip on the low-green side
    px = int(round(w * 0.22))
    py = int(round(h * pad))
    x0 = max(0, x - px)
    y0 = max(0, y - py)
    x1 = min(warp.shape[1], x + w + px)
    y1 = min(warp.shape[0], y + h + py)
    crop = warp[y0:y1, x0:x1]
    if crop.size == 0:
        return warp
    return cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)


def crop_card(bgr: np.ndarray, margin: float = 0.03) -> np.ndarray:
    contour = best_card_contour(bgr)
    (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
    # modest pad only — do not force ISO card aspect (that pulls in nearby clutter)
    if w < h:
        w *= 1.22
        h *= 1.0 + 2.0 * margin
    else:
        h *= 1.22
        w *= 1.0 + 2.0 * margin
    src = order_points(cv2.boxPoints(((cx, cy), (w, h), angle)))
    width = float(np.linalg.norm(src[1] - src[0]))
    height = float(np.linalg.norm(src[3] - src[0]))
    if width > height:
        src = np.array([src[1], src[2], src[3], src[0]], dtype=np.float32)
    dst = np.array(
        [[0, 0], [OUT_W - 1, 0], [OUT_W - 1, OUT_H - 1], [0, OUT_H - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    warp = cv2.warpPerspective(bgr, matrix, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR)
    crop = tighten(canonicalize(warp))
    if crop.mean() >= 90 and _green_frac(crop) >= 0.25:
        return crop
    fallback = crop_aabb(bgr)
    if fallback.mean() > crop.mean():
        return fallback
    return crop


def _green_frac(bgr: np.ndarray) -> float:
    return float(green_mask(bgr).mean()) / 255.0


def crop_aabb(bgr: np.ndarray) -> np.ndarray:
    """Axis-aligned pad around the green body; safer near clutter."""
    contour = best_card_contour(bgr)
    x, y, w, h = cv2.boundingRect(contour)
    pad_x = int(round(0.28 * w))
    pad_y = int(round(0.08 * h))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(bgr.shape[1], x + w + pad_x)
    y1 = min(bgr.shape[0], y + h + pad_y)
    crop = bgr[y0:y1, x0:x1]
    return canonicalize(cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR))


def iter_targets() -> list[Path]:
    rels = []
    for folder in (CATEGORY / "train" / "good", CATEGORY / "test"):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                rels.append(path)
    return rels


@click.command()
@click.option("--restore", is_flag=True, help="Copy _uncropped originals back into place.")
def main(restore: bool) -> None:
    if restore:
        if not UNCROPPED.exists():
            raise click.ClickException(f"No backup at {UNCROPPED}")
        for src in UNCROPPED.rglob("*"):
            if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
                continue
            dest = CATEGORY / src.relative_to(UNCROPPED)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            click.echo(f"restored {dest.relative_to(CATEGORY)}")
        return

    n_ok = 0
    for dest in iter_targets():
        rel = dest.relative_to(CATEGORY)
        backup = UNCROPPED / rel
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, backup)
        src_path = backup if backup.exists() else dest
        bgr = cv2.imread(str(src_path))
        if bgr is None:
            raise click.ClickException(f"failed to read {src_path}")
        crop = crop_card(bgr)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        frac = _green_frac(crop)
        flag = "" if crop.mean() >= 90 and frac >= 0.25 else "  WARN dark/low-green"
        click.echo(
            f"{rel}: {bgr.shape[1]}x{bgr.shape[0]} -> {crop.shape[1]}x{crop.shape[0]}  "
            f"mean={crop.mean():.0f} green={frac:.2f}{flag}"
        )
        n_ok += 1
    click.echo(f"cropped {n_ok} images; originals in {UNCROPPED}")


if __name__ == "__main__":
    main()
