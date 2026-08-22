"""DINOv3 backbone — primary patch embedding extractor."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from ..constants import GRID, IMAGE_SIZE, MODEL_ID, MODEL_KEY, PATCH_SIZE


class Dinov3PatchEmbedWrapper(nn.Module):
    """Export-oriented wrapper around a frozen DINOv3 backbone.

    Input:
        pixel_values: (B, 3, image_size, image_size) float32
    Output:
        embeddings: (B, grid, grid, C) float32, L2-normalized on the last dim
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        image_size: int = IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        num_register_tokens: int | None = None,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size must be a multiple of patch_size ({patch_size}), got {image_size}"
            )

        self.backbone = backbone
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.grid = self.image_size // self.patch_size

        if num_register_tokens is None:
            num_register_tokens = int(getattr(backbone.config, "num_register_tokens", 4))
        self.num_register_tokens = int(num_register_tokens)
        self.embed_dim = int(backbone.config.hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 4:
            raise ValueError(f"Expected (B,3,H,W), got shape {tuple(pixel_values.shape)}")
        _, _, h, w = pixel_values.shape
        if h != self.image_size or w != self.image_size:
            raise ValueError(
                f"Expected spatial size {self.image_size}x{self.image_size}, got {h}x{w}"
            )

        outputs = self.backbone(pixel_values=pixel_values)
        hidden = outputs.last_hidden_state  # (B, 1 + R + N, C)
        tokens = hidden[:, 1 + self.num_register_tokens :, :]
        b, n, c = tokens.shape
        if n != self.grid * self.grid:
            raise RuntimeError(
                f"Unexpected patch count {n}; expected {self.grid * self.grid} "
                f"for image_size={self.image_size}, patch_size={self.patch_size}"
            )

        tokens = F.normalize(tokens, dim=-1)
        return tokens.reshape(b, self.grid, self.grid, c)


def load_vits16_wrapper(
    model_path: str | Path | None = None,
    *,
    image_size: int = IMAGE_SIZE,
    device: str | torch.device | None = None,
    local_files_only: bool = False,
) -> Dinov3PatchEmbedWrapper:
    """Load facebook/dinov3-vits16… and wrap for dense patch embeddings."""
    source = str(model_path) if model_path else MODEL_ID
    path = Path(source)
    if path.exists():
        source = str(path.resolve())

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device = torch.device(device)

    backbone = AutoModel.from_pretrained(source, local_files_only=local_files_only)
    backbone.eval()

    cfg_patch = int(getattr(backbone.config, "patch_size", PATCH_SIZE))
    if cfg_patch != PATCH_SIZE:
        raise ValueError(f"Expected patch_size={PATCH_SIZE}, model has {cfg_patch}")

    wrapper = Dinov3PatchEmbedWrapper(
        backbone,
        image_size=image_size,
        patch_size=cfg_patch,
    )
    wrapper.eval().to(device)
    wrapper.model_key = MODEL_KEY  # type: ignore[attr-defined]
    wrapper.model_path = source  # type: ignore[attr-defined]
    wrapper.device = device  # type: ignore[attr-defined]
    return wrapper


def describe_contract(wrapper: Dinov3PatchEmbedWrapper) -> dict[str, object]:
    """Human-readable tensor contract for Phase-0 lock-in."""
    return {
        "model_key": MODEL_KEY,
        "model_id": MODEL_ID,
        "image_size": wrapper.image_size,
        "patch_size": wrapper.patch_size,
        "grid": wrapper.grid,
        "expected_grid_constant": GRID,
        "num_register_tokens": wrapper.num_register_tokens,
        "embed_dim": wrapper.embed_dim,
        "input_shape": (1, 3, wrapper.image_size, wrapper.image_size),
        "output_shape": (1, wrapper.grid, wrapper.grid, wrapper.embed_dim),
    }
