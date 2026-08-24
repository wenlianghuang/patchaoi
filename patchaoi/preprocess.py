"""Fixed RGB → pixel_values preprocess (aligned with DINOv3 HF ImageProcessor)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from .constants import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class PreprocessConfig:
    """Immutable preprocess contract for Mac / C++ parity."""

    image_size: int = IMAGE_SIZE
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    # HF DINOv3ViTImageProcessorFast resample=2 (BILINEAR) + antialias on tensor path
    interpolation: InterpolationMode = InterpolationMode.BILINEAR
    antialias: bool = True

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError(f"image_size must be positive, got {self.image_size}")


def preprocess_pil(
    image: Image.Image,
    config: PreprocessConfig | None = None,
) -> torch.Tensor:
    """Return float32 pixel_values shaped (1, 3, H, W), channels-first, normalized.

    Matches Hugging Face DINOv3 image processor at fixed square size:
    RGB → float tensor in [0,1] → bilinear resize (antialias) → ImageNet normalize.
    """
    cfg = config or PreprocessConfig()
    rgb = image.convert("RGB")
    tensor = TF.to_tensor(rgb)  # (3,H,W) float32 [0,1]
    resized = TF.resize(
        tensor,
        [cfg.image_size, cfg.image_size],
        interpolation=cfg.interpolation,
        antialias=cfg.antialias,
    )
    mean = torch.tensor(cfg.mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(cfg.std, dtype=torch.float32).view(3, 1, 1)
    normalized = (resized - mean) / std
    return normalized.unsqueeze(0).contiguous()  # (1, 3, H, W)


def preprocess_images(
    images: list[Image.Image],
    config: PreprocessConfig | None = None,
) -> torch.Tensor:
    """Batch preprocess → (B, 3, H, W) float32."""
    if not images:
        raise ValueError("No images provided")
    batches = [preprocess_pil(img, config) for img in images]
    return torch.cat(batches, dim=0)
