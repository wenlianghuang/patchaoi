#!/usr/bin/env python3
"""Create MVTec-style GT masks for data/custom/medicine/test/scratch.

Coordinates are fractions of the EXIF-upright image. Masks are rotated back
to the raw pixel grid used by patchaoi.io.load_rgb (no EXIF transpose).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_DIR = ROOT / "data/custom/medicine/test/scratch"
GT_DIR = ROOT / "data/custom/medicine/ground_truth/scratch"
QC_DIR = ROOT / "outputs/phase1/_scratch_inspect/gt_qc"

# Upright-image ellipses: (cx, cy, rx, ry) in [0, 1].
# 1239 / 1240 defects are the torn empty cavities (left column + top-right).
ANNOTATIONS: dict[str, list[tuple[float, float, float, float]]] = {
    "IMG_1239": [
        (0.35, 0.286, 0.058, 0.055),
        (0.35, 0.418, 0.058, 0.055),
        (0.35, 0.550, 0.058, 0.055),
        (0.35, 0.682, 0.058, 0.055),
        (0.35, 0.816, 0.058, 0.055),
        (0.55, 0.286, 0.058, 0.055),
    ],
    "IMG_1240": [
        (0.405, 0.318, 0.052, 0.040),
        (0.405, 0.396, 0.052, 0.040),
        (0.405, 0.474, 0.052, 0.040),
        (0.405, 0.552, 0.052, 0.040),
        (0.405, 0.630, 0.052, 0.040),
        (0.515, 0.318, 0.052, 0.040),
    ],
}


def _upright_mask_to_raw(mask_up: np.ndarray) -> np.ndarray:
    """EXIF 6: upright = rotate 90 CW of raw → raw mask = rotate 90 CCW."""
    return np.ascontiguousarray(np.rot90(mask_up, k=1))


def _ellipse_mask(width: int, height: int, ellipses: list[tuple[float, float, float, float]]) -> np.ndarray:
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for cx, cy, rx, ry in ellipses:
        x0 = (cx - rx) * width
        y0 = (cy - ry) * height
        x1 = (cx + rx) * width
        y1 = (cy + ry) * height
        draw.ellipse([x0, y0, x1, y1], fill=255)
    return np.asarray(mask)


def _save_qc(upright: Image.Image, mask_up: np.ndarray, path: Path) -> None:
    rgb = np.asarray(upright.convert("RGB")).copy()
    overlay = rgb.astype(np.int16)
    hit = mask_up > 0
    overlay[hit, 0] = np.clip(overlay[hit, 0] + 90, 0, 255)
    overlay[hit, 1] = np.clip(overlay[hit, 1] - 40, 0, 255)
    overlay[hit, 2] = np.clip(overlay[hit, 2] - 40, 0, 255)
    qc = Image.fromarray(overlay.astype(np.uint8))
    qc.thumbnail((900, 1200), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    qc.save(path, quality=90)


def main() -> None:
    GT_DIR.mkdir(parents=True, exist_ok=True)
    QC_DIR.mkdir(parents=True, exist_ok=True)

    for stem, ellipses in ANNOTATIONS.items():
        path = SCRATCH_DIR / f"{stem}.jpeg"
        raw_img = Image.open(path)
        raw = raw_img.convert("RGB")
        upright = ImageOps.exif_transpose(raw_img).convert("RGB")
        mask_up = _ellipse_mask(upright.size[0], upright.size[1], ellipses)
        mask_raw = _upright_mask_to_raw(mask_up)
        if mask_raw.shape[:2] != (raw.size[1], raw.size[0]):
            raise RuntimeError(f"{stem}: mask {mask_raw.shape} != raw {raw.size}")
        out = GT_DIR / f"{stem}_mask.png"
        Image.fromarray((mask_raw > 0).astype(np.uint8) * 255).save(out)
        _save_qc(upright, mask_up, QC_DIR / f"{stem}_overlay.jpg")
        n = int((mask_raw > 0).sum())
        print(f"{stem}: {out.relative_to(ROOT)}  fg={n} ({100 * n / mask_raw.size:.2f}%)")

    missing = sorted(
        p.stem
        for p in SCRATCH_DIR.glob("*.jpeg")
        if p.stem not in ANNOTATIONS
    )
    if missing:
        print("No GT yet (scratch not localized):", ", ".join(missing))


if __name__ == "__main__":
    main()
