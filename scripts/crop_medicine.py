#!/usr/bin/env python3
"""Crop medicine tablet photos to a canonical pill ROI.

Score should see the tablet, not the wooden desk. Originals are kept under
data/custom/medicine/_uncropped/. Background outside the pill is filled gray
and the crop is padded to square so 384×384 resize does not squash the oval.

Backends:
  color  HSV/LAB oval on a wooden desk (default).
  sam    SAM 2 point grid; better when the desk is not wood.

Pass --image for one file (path, name, or stem). Omit it to crop every
file under train/good and test/. --restore --image restores one original.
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
DEFAULT_SAM_MODEL = "facebook/sam2.1-hiera-tiny"
COLOR_DILATE = 25
SAM_DILATE = 0
SAM_GRID = 11
SAM_POINT_BATCH = 8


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


def _foreground_mask(
    shape_hw: tuple[int, int],
    contour: np.ndarray,
    dilate_px: int = COLOR_DILATE,
) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
    if dilate_px <= 0:
        return mask
    k = dilate_px if dilate_px % 2 == 1 else dilate_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel)


def crop_pill(
    bgr: np.ndarray,
    contour: np.ndarray | None = None,
    pad: float = PAD,
    dilate_px: int = COLOR_DILATE,
) -> np.ndarray:
    if contour is None:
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
        _foreground_mask((h, w), contour, dilate_px=dilate_px),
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


def _torch_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _clean_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Tiny open/close only — a large kernel would round off a chipped end."""
    binary = (mask > 0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)


def _score_sam_mask(mask: np.ndarray, iou: float, img_hw: tuple[int, int]) -> tuple[float, dict[str, float]]:
    """Rank SAM proposals. Shape gates are looser than color so a chip can pass."""
    h, w = img_hw
    img_area = float(h * w)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    empty = {
        "area": 0.0,
        "ar": 0.0,
        "solidity": 0.0,
        "circ": 0.0,
        "frac": 0.0,
        "iou": float(iou),
    }
    if not cnts:
        return -1.0, empty
    contour = max(cnts, key=cv2.contourArea)
    stats = _contour_stats(contour)
    if stats is None:
        return -1.0, empty
    frac = stats["area"] / img_area
    info = {**stats, "frac": frac, "iou": float(iou)}
    x, y, bw, bh = cv2.boundingRect(contour)
    full_frame = bw >= 0.95 * w and bh >= 0.95 * h
    if full_frame or frac < 0.001 or frac > 0.35:
        return -1.0, info
    if not (1.05 <= stats["ar"] <= 5.0):
        return -1.0, info
    if stats["circ"] < 0.25 or stats["solidity"] < 0.70:
        return -1.0, info
    cx, cy = w / 2.0, h / 2.0
    dist = float(np.hypot(stats["cx"] - cx, stats["cy"] - cy) / max(np.hypot(cx, cy), 1.0))
    score = (
        max(float(iou), 0.05)
        * stats["solidity"]
        * (0.35 + 0.65 * stats["circ"])
        * (0.7 + 0.3 * (1.0 - dist))
    )
    return float(score), info


def _grid_points(width: int, height: int, n: int = SAM_GRID, margin: float = 0.10) -> list[tuple[float, float]]:
    xs = np.linspace(margin * (width - 1), (1.0 - margin) * (width - 1), n)
    ys = np.linspace(margin * (height - 1), (1.0 - margin) * (height - 1), n)
    return [(float(x), float(y)) for y in ys for x in xs]


def _sam_object_logit(obj: np.ndarray, prompt_i: int, mask_i: int) -> float:
    """SAM2 object_score_logits: negative ≈ no object at this prompt."""
    arr = np.asarray(obj)
    try:
        if arr.ndim == 3:
            return float(arr[0, prompt_i, mask_i])
        if arr.ndim == 2:
            return float(arr[prompt_i, mask_i])
        return float(arr.reshape(-1)[prompt_i * 3 + mask_i])
    except (IndexError, TypeError):
        return 1.0


class SamPillSegmenter:
    """SAM 2 with a point grid; picks the most pill-like mask (keeps a chipped edge)."""

    def __init__(self, model_id: str = DEFAULT_SAM_MODEL) -> None:
        import warnings

        import torch
        from transformers import Sam2Model, Sam2Processor

        self.model_id = model_id
        self.device = _torch_device()
        dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        click.echo(f"SAM: loading {model_id} on {self.device} ({dtype})")
        self.processor = Sam2Processor.from_pretrained(model_id)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="You are using a model of type")
            self.model = Sam2Model.from_pretrained(model_id, dtype=dtype).to(self.device)
        self.model.eval()
        self.dtype = dtype
        self.torch = torch

    def contour(self, bgr: np.ndarray) -> np.ndarray:
        from PIL import Image

        torch = self.torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        h, w = bgr.shape[:2]
        points = _grid_points(w, h)
        best_mask: np.ndarray | None = None
        best_score = -1.0
        best_info: dict[str, float] | None = None
        rejected: dict[str, float] | None = None

        with torch.inference_mode():
            image_inputs = self.processor(images=image, return_tensors="pt")
            pixel_values = image_inputs.pixel_values.to(device=self.device, dtype=self.dtype)
            embeddings = self.model.get_image_embeddings(pixel_values)

        for start in range(0, len(points), SAM_POINT_BATCH):
            chunk = points[start : start + SAM_POINT_BATCH]
            prompts = [[[x, y]] for x, y in chunk]
            labels = [[1] for _ in chunk]
            inputs = self.processor(
                images=image,
                input_points=[prompts],
                input_labels=[labels],
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)
            inputs.pop("pixel_values", None)
            with torch.inference_mode():
                out = self.model(
                    image_embeddings=embeddings,
                    input_points=inputs.get("input_points"),
                    input_labels=inputs.get("input_labels"),
                    multimask_output=True,
                )
            masks = self.processor.post_process_masks(
                out.pred_masks,
                inputs["original_sizes"],
                binarize=True,
            )
            batched = masks[0] if isinstance(masks, (list, tuple)) else masks
            if hasattr(batched, "detach"):
                batched = batched.detach().cpu().numpy()
            ious = out.iou_scores
            if hasattr(ious, "detach"):
                ious = ious.detach().cpu().numpy()
            ious = np.asarray(ious)
            if ious.ndim == 3:
                ious = ious[0]
            obj = getattr(out, "object_score_logits", None)
            if obj is not None and hasattr(obj, "detach"):
                obj = np.asarray(obj.detach().cpu().numpy())
            arr = np.asarray(batched)
            if arr.ndim == 5:
                arr = arr[0]
            if arr.ndim == 3:
                arr = arr[None, ...]
            for pi in range(arr.shape[0]):
                for mi in range(arr.shape[1]):
                    if obj is not None and _sam_object_logit(obj, pi, mi) < 0:
                        continue
                    raw = arr[pi, mi]
                    iou = float(ious[pi, mi]) if ious.ndim == 2 else float(ious[mi])
                    bool_raw = np.asarray(raw) > 0.5
                    for candidate in (bool_raw, np.logical_not(bool_raw)):
                        mask = _clean_binary_mask(candidate)
                        score, info = _score_sam_mask(mask, iou, (h, w))
                        if rejected is None or info.get("frac", 0) > rejected.get("frac", 0):
                            rejected = info
                        if score > best_score:
                            best_score = score
                            best_mask = mask
                            best_info = info

        if best_mask is None or best_score < 0:
            extra = ""
            if rejected is not None:
                extra = (
                    f" (closest frac={rejected.get('frac', 0):.3f} "
                    f"ar={rejected.get('ar', 0):.2f} circ={rejected.get('circ', 0):.2f} "
                    f"sol={rejected.get('solidity', 0):.2f})"
                )
            raise RuntimeError(f"SAM found no pill mask{extra}")
        assert best_info is not None
        click.echo(
            f"SAM pick: frac={best_info['frac']:.4f} ar={best_info['ar']:.2f} "
            f"circ={best_info['circ']:.2f} sol={best_info['solidity']:.2f} "
            f"iou={best_info['iou']:.2f} score={best_score:.3f}"
        )
        cnts, _ = cv2.findContours(best_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            raise RuntimeError("SAM mask had no contour")
        return max(cnts, key=cv2.contourArea)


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
    help="Crop only this file (path, name, or stem). Omit to crop all train/good + test/.",
)
@click.option(
    "--backend",
    type=click.Choice(["color", "sam"]),
    default="color",
    show_default=True,
    help="color = wooden-desk HSV. sam = SAM 2 (one image or the whole set).",
)
@click.option(
    "--sam-model",
    default=DEFAULT_SAM_MODEL,
    show_default=True,
    help="Hugging Face id for --backend sam.",
)
@click.option("--restore", is_flag=True, help="Copy _uncropped originals back into place.")
@click.option("--qc/--no-qc", default=True, help="Write before/after QC panels.")
def main(image: str | None, backend: str, sam_model: str, restore: bool, qc: bool) -> None:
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

    segmenter: SamPillSegmenter | None = None
    if backend == "sam":
        segmenter = SamPillSegmenter(sam_model)
        click.echo(f"SAM: {len(targets)} image(s)")

    n_ok = 0
    failed: list[str] = []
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
        try:
            if segmenter is not None:
                contour = segmenter.contour(bgr)
                dilate_px = SAM_DILATE
            else:
                contour = best_pill_contour(bgr)
                dilate_px = COLOR_DILATE
            crop = crop_pill(bgr, contour, dilate_px=dilate_px)
        except RuntimeError as exc:
            msg = f"{rel}: {exc}"
            if image is not None:
                raise click.ClickException(msg) from exc
            click.echo(f"FAIL {msg}", err=True)
            failed.append(str(rel))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        fg = float((crop != FILL_BGR).any(axis=2).mean())
        click.echo(
            f"{rel}: {bgr.shape[1]}x{bgr.shape[0]} -> {crop.shape[1]}x{crop.shape[0]}  "
            f"fg={fg:.2f}  backend={backend}"
        )
        if qc:
            panel = _qc_panel(bgr, crop, contour)
            qc_name = dest.stem + ".jpg"
            cv2.imwrite(str(QC_DIR / qc_name), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        n_ok += 1
    click.echo(f"cropped {n_ok} images; originals in {UNCROPPED}")
    if qc:
        click.echo(f"QC panels in {QC_DIR}")
    if failed:
        listing = "\n".join(f"  {p}" for p in failed)
        raise click.ClickException(f"{len(failed)} image(s) failed:\n{listing}")


if __name__ == "__main__":
    main()
