"""Image I/O and MVTec AD dataset helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

MVTec_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)


def list_images(path: Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Not a supported image: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No images under {path}")
    return files


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


@dataclass(frozen=True)
class MvtecLayout:
    """Standard MVTec AD folder layout for one category."""

    root: Path
    category: str

    @property
    def train_good(self) -> Path:
        return self.root / self.category / "train" / "good"

    @property
    def test_good(self) -> Path:
        return self.root / self.category / "test" / "good"

    @property
    def test_root(self) -> Path:
        return self.root / self.category / "test"

    @property
    def ground_truth_root(self) -> Path:
        return self.root / self.category / "ground_truth"

    def validate(self) -> None:
        if not self.train_good.is_dir():
            raise FileNotFoundError(
                f"MVTec train/good not found: {self.train_good}\n"
                f"Expected layout: {self.root}/<category>/train/good/*.png"
            )
        list_images(self.train_good)


def resolve_mvtec_root(data_root: Path) -> Path:
    """Accept ``data/mvtec`` or ``data/mvtec/mvtec_anomaly_detection``."""
    data_root = Path(data_root)
    candidates = [
        data_root,
        data_root / "mvtec_anomaly_detection",
        data_root / "MVTecAD",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any((candidate / cat).is_dir() for cat in MVTec_CATEGORIES):
            return candidate
    raise FileNotFoundError(
        f"No MVTec AD categories found under {data_root}. "
        "Run: python scripts/download_mvtec.py"
    )


def mvtec_layout(data_root: Path, category: str) -> MvtecLayout:
    root = resolve_mvtec_root(data_root)
    layout = MvtecLayout(root=root, category=category)
    layout.validate()
    return layout


@dataclass(frozen=True)
class MvtecTestSample:
    path: Path
    label: int  # 0 = good, 1 = defect
    defect_type: str
    gt_mask_path: Path | None = None


def gt_mask_path(layout: MvtecLayout, defect_type: str, image_path: Path) -> Path:
    return layout.ground_truth_root / defect_type / f"{image_path.stem}_mask.png"


def load_gt_mask(path: Path, size: int) -> np.ndarray:
    """Load binary GT mask resized to (size, size) with nearest neighbor."""
    mask = Image.open(path).convert("L")
    arr = np.asarray(mask, dtype=np.uint8)
    if arr.shape != (size, size):
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)
    return (arr > 0).astype(np.uint8)


def iter_mvtec_test(layout: MvtecLayout) -> list[MvtecTestSample]:
    """All test images with labels and optional GT mask paths."""
    samples: list[MvtecTestSample] = []
    for sub in sorted(layout.test_root.iterdir()):
        if not sub.is_dir():
            continue
        defect_type = sub.name
        try:
            paths = list_images(sub)
        except FileNotFoundError:
            continue
        is_good = defect_type == "good"
        for path in paths:
            gt = None if is_good else gt_mask_path(layout, defect_type, path)
            if gt is not None and not gt.exists():
                gt = None
            samples.append(
                MvtecTestSample(
                    path=path,
                    label=0 if is_good else 1,
                    defect_type=defect_type,
                    gt_mask_path=gt,
                )
            )
    if not samples:
        raise FileNotFoundError(f"No MVTec test samples under {layout.test_root}")
    return samples
