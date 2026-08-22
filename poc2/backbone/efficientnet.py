"""EfficientNet-B0 backbone — speed baseline patch embedding extractor."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from ..constants import GRID, IMAGE_SIZE

MODEL_KEY = "efficientnet_b0"
MODEL_ID = "torchvision/efficientnet_b0/IMAGENET1K_V1"
EMBED_DIM = 1280


class EfficientNetPatchEmbedWrapper(nn.Module):
    """EfficientNet-B0 features → fixed grid patch embeddings.

    Input:
        pixel_values: (B, 3, image_size, image_size) float32, ImageNet-normalized
    Output:
        embeddings: (B, grid, grid, C) float32, L2-normalized on the last dim
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        image_size: int = IMAGE_SIZE,
        grid: int = GRID,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.image_size = int(image_size)
        self.grid = int(grid)
        self.embed_dim = EMBED_DIM

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 4:
            raise ValueError(f"Expected (B,3,H,W), got shape {tuple(pixel_values.shape)}")
        _, _, h, w = pixel_values.shape
        if h != self.image_size or w != self.image_size:
            raise ValueError(
                f"Expected spatial size {self.image_size}x{self.image_size}, got {h}x{w}"
            )

        feats = self.backbone(pixel_values)  # (B, C, H', W')
        feats = F.interpolate(
            feats,
            size=(self.grid, self.grid),
            mode="bilinear",
            align_corners=False,
        )
        tokens = feats.permute(0, 2, 3, 1).contiguous()
        tokens = F.normalize(tokens, dim=-1)
        return tokens


def load_efficientnet_b0_wrapper(
    *,
    image_size: int = IMAGE_SIZE,
    grid: int = GRID,
    device: str | torch.device | None = None,
    weights: EfficientNet_B0_Weights = EfficientNet_B0_Weights.IMAGENET1K_V1,
) -> EfficientNetPatchEmbedWrapper:
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device = torch.device(device)

    base = efficientnet_b0(weights=weights)
    base.eval()
    # Feature extractor only (drop classifier head)
    features = base.features

    wrapper = EfficientNetPatchEmbedWrapper(features, image_size=image_size, grid=grid)
    wrapper.eval().to(device)
    wrapper.model_key = MODEL_KEY  # type: ignore[attr-defined]
    wrapper.model_path = MODEL_ID  # type: ignore[attr-defined]
    wrapper.device = device  # type: ignore[attr-defined]
    return wrapper


def describe_contract(wrapper: EfficientNetPatchEmbedWrapper) -> dict[str, object]:
    return {
        "model_key": MODEL_KEY,
        "model_id": MODEL_ID,
        "image_size": wrapper.image_size,
        "grid": wrapper.grid,
        "embed_dim": wrapper.embed_dim,
        "input_shape": (1, 3, wrapper.image_size, wrapper.image_size),
        "output_shape": (1, wrapper.grid, wrapper.grid, wrapper.embed_dim),
    }
