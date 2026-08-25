#!/usr/bin/env python3
"""Crop medicine tablet photos to a canonical pill ROI.

Score should see the tablet, not the wooden desk. Originals are kept under
data/custom/medicine/_uncropped/. Background outside the pill is filled gray
and the crop is padded to square so 384×384 resize does not squash the oval.

Without --image, every file under train/good and test/ is processed. Pass
--image to crop a single file (path, filename, or stem). --restore --image
puts that one original back.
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
CATEGORY = ROOT / "data" / "custom" / "medicine"
UNCROPPED = CATEGORY / "_uncropped"
QC_DIR = ROOT / "outputs" / "phase1" / "_medicine_crop_qc"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
FILL_BGR = (128, 128, 128)
PAD = 0.12


def pill_mask(bgr: np.ndarray) -> np.ndarray:
    """White/cream tablet: bright + low chroma. Desk glare is filtered later by shape."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    m_hsv = cv2.inRange(hsv, (0, 0, 165), (180, 60, 255))
    chroma = np.hypot(
        lab[:, :, 1].astype(np.int16) - 128,
        lab[:, :, 2].astype(np.int16) - 128,
    )
    m_lab = ((lab[:, :, 0] > 160) & (chroma < 22)).astype(np.uint8) * 255
    mask = cv2.bitwise_and(m_hsv, m_lab)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)


def _contour_stats(contour: np.ndarray) -> dict[str, float] | None:
    area = float(cv2.contourArea(contour))
    (_cx, _cy), (rw, rh), _angle = cv2.minAreaRect(contour)
    short, long = min(rw, rh), max(rw, rh)
    if short < 8:
        return None
    ar = long / short
    hull = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull if hull else 0.0
    peri = cv2.arcLength(contour, True)
    circ = (4.0 * np.pi * area / (peri * peri)) if peri else 0.0
    return {
        "area": area,
        "ar": ar,
        "solidity": solidity,
        "circ": circ,
        "cx": float(_cx),
        "cy": float(_cy),
    }


def best_pill_contour(bgr: np.ndarray) -> np.ndarray:
    mask = pill_mask(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    cx, cy = w / 2.0, h / 2.0
    best = None
    best_score = -1.0
    for contour in cnts:
        stats = _contour_stats(contour)
        if stats is None:
            continue
        if stats["area"] < 0.002 * img_area or stats["area"] > 0.12 * img_area:
            continue
        if not (1.2 <= stats["ar"] <= 3.8):
            continue
        # Desk glare is bright/low-chroma but not an oval (low circularity).
        if stats["circ"] < 0.50 or stats["solidity"] < 0.92:
            continue
        dist = float(np.hypot(stats["cx"] - cx, stats["cy"] - cy) / np.hypot(cx, cy))
        score = (
            (stats["area"] / img_area)
            * stats["solidity"]
            * stats["circ"]
            * (0.6 + 0.4 * (1.0 - dist))
        )
        if score > best_score:
            best_score = score
            best = contour
    if best is None:
        raise RuntimeError("no pill contour")
    return best


def _foreground_mask(shape_hw: tuple[int, int], contour: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    return cv2.dilate(mask, k)


def crop_pill(bgr: np.ndarray, pad: float = PAD) -> np.ndarray:
    contour = best_pill_contour(bgr)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(contour)
    if rw < rh:
        angle += 90.0
    h, w = bgr.shape[:2]
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot = cv2.warpAffine(
        bgr,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderValue=FILL_BGR,
    )
    mask = cv2.warpAffine(
        _foreground_mask((h, w), contour),
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    filled = rot.copy()
    filled[mask == 0] = FILL_BGR
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise RuntimeError("empty pill mask after rotate")
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    px = int(round((x1 - x0) * pad))
    py = int(round((y1 - y0) * pad))
    x0 = max(0, x0 - px)
    y0 = max(0, y0 - py)
    x1 = min(w - 1, x1 + px)
    y1 = min(h - 1, y1 + py)
    crop = filled[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    canvas = np.full((side, side, 3), FILL_BGR, dtype=np.uint8)
    canvas[(side - ch) // 2 : (side - ch) // 2 + ch, (side - cw) // 2 : (side - cw) // 2 + cw] = crop
    return canvas


def iter_targets() -> list[Path]:
    rels = []
    for folder in (CATEGORY / "train" / "good", CATEGORY / "test"):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                rels.append(path)
    return rels


def _as_dest(path: Path) -> Path:
    """Map a real file under CATEGORY (or _uncropped) to the in-place dest path."""
    resolved = path.expanduser().resolve()
    try:
        rel = resolved.relative_to(UNCROPPED.resolve())
        return CATEGORY / rel
    except ValueError:
        pass
    try:
        rel = resolved.relative_to(CATEGORY.resolve())
    except ValueError as exc:
        raise click.ClickException(
            f"{path} is not under {CATEGORY.relative_to(ROOT)}"
        ) from exc
    if rel.parts and rel.parts[0] == "_uncropped":
        return CATEGORY / Path(*rel.parts[1:])
    return resolved


def resolve_targets(image: str | None) -> list[Path]:
    catalog = iter_targets()
    if image is None:
        return catalog

    raw = Path(image).expanduser()
    if raw.exists() and raw.is_file():
        dest = _as_dest(raw)
        if dest.suffix.lower() not in IMAGE_EXTS:
            raise click.ClickException(f"not an image: {dest}")
        return [dest]

    under_cat = CATEGORY / image
    if under_cat.exists() and under_cat.is_file():
        return [_as_dest(under_cat)]

    needle = Path(image)
    rel_matches = [d for d in catalog if str(d.relative_to(CATEGORY)) == image]
    if rel_matches:
        return rel_matches
    name_matches = [d for d in catalog if d.name == needle.name]
    if len(name_matches) == 1:
        return name_matches
    stem_matches = [d for d in catalog if d.stem == needle.stem]
    if len(stem_matches) == 1:
        return stem_matches
    matches = name_matches or stem_matches
    if not matches:
        raise click.ClickException(
            f"no image matching {image!r} under {CATEGORY.relative_to(ROOT)}"
        )
    listing = "\n".join(f"  {p.relative_to(CATEGORY)}" for p in matches)
    raise click.ClickException(f"ambiguous image {image!r}:\n{listing}")


def _qc_panel(src: np.ndarray, crop: np.ndarray, contour: np.ndarray) -> np.ndarray:
    vis = src.copy()
    cv2.drawContours(vis, [contour], -1, (0, 255, 0), 6)
    x, y, bw, bh = cv2.boundingRect(contour)
    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 165, 255), 4)
    max_h = 720
    def _thumb(im: np.ndarray) -> np.ndarray:
        scale = max_h / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * scale), max_h), interpolation=cv2.INTER_AREA)
    left, right = _thumb(vis), _thumb(crop)
    gap = np.full((max_h, 16, 3), 40, dtype=np.uint8)
    return np.hstack([left, gap, right])


def _restore_one(dest: Path) -> None:
    rel = dest.relative_to(CATEGORY)
    src = UNCROPPED / rel
    if not src.is_file():
        raise click.ClickException(f"No backup at {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    click.echo(f"restored {rel}")


@click.command()
@click.option(
    "--image",
    "image",
    default=None,
    help="One image: path, name, or stem under data/custom/medicine (train/good or test/).",
)
@click.option("--restore", is_flag=True, help="Copy _uncropped originals back into place.")
@click.option("--qc/--no-qc", default=True, help="Write before/after QC panels.")
def main(image: str | None, restore: bool, qc: bool) -> None:
    if restore:
        if image is None:
            if not UNCROPPED.exists():
                raise click.ClickException(f"No backup at {UNCROPPED}")
            n = 0
            for src in UNCROPPED.rglob("*"):
                if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
                    continue
                dest = CATEGORY / src.relative_to(UNCROPPED)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                click.echo(f"restored {dest.relative_to(CATEGORY)}")
                n += 1
            click.echo(f"restored {n} images")
            return
        for dest in resolve_targets(image):
            _restore_one(dest)
        return

    targets = resolve_targets(image)
    if not targets:
        raise click.ClickException(f"No images under {CATEGORY}/train/good or test/")
    if qc:
        QC_DIR.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    for dest in targets:
        rel = dest.relative_to(CATEGORY)
        backup = UNCROPPED / rel
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, backup)
        src_path = backup
        bgr = cv2.imread(str(src_path))
        if bgr is None:
            raise click.ClickException(f"failed to read {src_path}")
        contour = best_pill_contour(bgr)
        crop = crop_pill(bgr)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        fg = float((crop != FILL_BGR).any(axis=2).mean())
        click.echo(
            f"{rel}: {bgr.shape[1]}x{bgr.shape[0]} -> {crop.shape[1]}x{crop.shape[0]}  "
            f"fg={fg:.2f}"
        )
        if qc:
            panel = _qc_panel(bgr, crop, contour)
            qc_name = dest.stem + ".jpg"
            cv2.imwrite(str(QC_DIR / qc_name), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        n_ok += 1
    click.echo(f"cropped {n_ok} images; originals in {UNCROPPED}")
    if qc:
        click.echo(f"QC panels in {QC_DIR}")


if __name__ == "__main__":
    main()
