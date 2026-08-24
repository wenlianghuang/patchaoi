"""Product defaults: few-shot custom AOI, not a public-benchmark project."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET = "custom"
DEFAULT_CATEGORY = "medicine"
DEFAULT_BACKBONE = "dinov3"


def default_data_root(dataset: str = DEFAULT_DATASET, *, root: Path = ROOT) -> Path:
    return root / "data" / dataset


def default_bank_dir(
    category: str = DEFAULT_CATEGORY,
    backbone: str = DEFAULT_BACKBONE,
    *,
    root: Path = ROOT,
) -> Path:
    return root / "outputs" / "phase1" / "bank" / f"{backbone}_{category}"


def default_config_path(backbone: str = DEFAULT_BACKBONE, *, root: Path = ROOT) -> Path:
    slug = backbone.lower()
    if slug in ("efficientnet", "efficientnet_b0", "effnet"):
        return root / "configs" / "efficientnet.yaml"
    return root / "configs" / "dinov3.yaml"


def default_align_image(*, root: Path = ROOT) -> Path:
    """Prefer a custom sample; fall back to the historical C++ align image."""
    candidates = (
        root / "data" / "custom" / "medicine" / "test" / "missing" / "IMG_1395.jpeg",
        root / "data" / "custom" / "medicine" / "test" / "marker" / "IMG_1391 copy.jpeg",
        root / "data" / "mvtec" / "metal_nut" / "test" / "scratch" / "000.png",
    )
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def resolve_bank_npz(bank: Path) -> Path:
    """Accept a pack directory or a bank.npz file."""
    bank = Path(bank)
    if bank.is_file():
        return bank
    npz = bank / "bank.npz"
    if npz.is_file():
        return npz
    raise FileNotFoundError(f"No bank.npz at {bank}")
