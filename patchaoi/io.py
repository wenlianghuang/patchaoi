"""Image I/O and dataset folder helpers.

Layout is ``<root>/<category>/{train,test,ground_truth}/…`` — the same
convention used by MVTec AD, so public sets and custom AOI folders share code.
"""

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
class DatasetLayout:
    """``<root>/<category>/{train,test}/…`` — MVTec AD and custom datasets."""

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
                f"train/good not found: {self.train_good}\n"
                f"Expected layout: {self.root}/<category>/train/good/*"
            )
        list_images(self.train_good)


# Backward-compatible alias.
MvtecLayout = DatasetLayout


def _layout_candidates(data_root: Path) -> list[Path]:
    data_root = Path(data_root)
    return [
        data_root,
        data_root / "mvtec_anomaly_detection",
        data_root / "MVTecAD",
    ]


def resolve_dataset_root(data_root: Path, category: str) -> Path:
    """Parent of ``<category>/train/good``.

    Accepts ``data/mvtec``, ``data/custom``, or a nested extract such as
    ``data/mvtec/mvtec_anomaly_detection``.
    """
    for candidate in _layout_candidates(data_root):
        if (candidate / category / "train" / "good").is_dir():
            return candidate
    raise FileNotFoundError(
        f"No category '{category}' with train/good under {data_root}.\n"
        f"Expected: <data_root>/{category}/train/good/*\n"
        "MVTec: data/mvtec/<category>/   Custom: data/custom/<category>/"
    )


def resolve_mvtec_root(data_root: Path) -> Path:
    """Accept ``data/mvtec`` or ``data/mvtec/mvtec_anomaly_detection``."""
    data_root = Path(data_root)
    for candidate in _layout_candidates(data_root):
        if candidate.is_dir() and any((candidate / cat).is_dir() for cat in MVTec_CATEGORIES):
            return candidate
    raise FileNotFoundError(
        f"No public MVTec AD categories found under {data_root}. "
        "For custom data use data/custom/<category>/, or run: python scripts/download_mvtec.py"
    )


def dataset_layout(data_root: Path, category: str) -> DatasetLayout:
    root = resolve_dataset_root(data_root, category)
    layout = DatasetLayout(root=root, category=category)
    layout.validate()
    return layout


def mvtec_layout(data_root: Path, category: str) -> DatasetLayout:
    return dataset_layout(data_root, category)


@dataclass(frozen=True)
class TestSample:
    path: Path
    label: int  # 0 = good, 1 = defect
    defect_type: str
    gt_mask_path: Path | None = None


# Backward-compatible alias.
MvtecTestSample = TestSample


def gt_mask_path(layout: MvtecLayout, defect_type: str, image_path: Path) -> Path:
    return layout.ground_truth_root / defect_type / f"{image_path.stem}_mask.png"


def load_gt_mask(path: Path, size: int) -> np.ndarray:
    """Load binary GT mask resized to (size, size) with nearest neighbor."""
    mask = Image.open(path).convert("L")
    arr = np.asarray(mask, dtype=np.uint8)
    if arr.shape != (size, size):
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)
    return (arr > 0).astype(np.uint8)


def iter_test(layout: MvtecLayout) -> list[TestSample]:
    """All test images with labels and optional GT mask paths."""
    samples: list[TestSample] = []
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
                TestSample(
                    path=path,
                    label=0 if is_good else 1,
                    defect_type=defect_type,
                    gt_mask_path=gt,
                )
            )
    if not samples:
        raise FileNotFoundError(f"No test images under {layout.test_root}")
    return samples


iter_mvtec_test = iter_test


def first_image(path: Path) -> Path:
    return list_images(path)[0]
