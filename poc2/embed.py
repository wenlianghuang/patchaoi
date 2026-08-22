"""Batch patch embedding extraction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .preprocess import PreprocessConfig, preprocess_images

if TYPE_CHECKING:
    from .backbone.dinov3 import Dinov3PatchEmbedWrapper


@torch.inference_mode()
def extract_patch_embeddings(
    model: "Dinov3PatchEmbedWrapper",
    images: list[Image.Image],
    *,
    image_size: int,
    batch_size: int = 8,
    show_progress: bool = True,
) -> np.ndarray:
    """Extract L2-normalized patch maps → (N, H, W, C) float32 numpy."""
    if not images:
        raise ValueError("No images provided")

    cfg = PreprocessConfig(image_size=image_size)
    device = getattr(model, "device", next(model.parameters()).device)
    chunks: list[np.ndarray] = []

    indices = range(0, len(images), batch_size)
    if show_progress:
        indices = tqdm(list(indices), desc="embed", unit="batch")

    for start in indices:
        batch_imgs = images[start : start + batch_size]
        pixel_values = preprocess_images(batch_imgs, cfg).to(device)
        emb = model(pixel_values).detach().float().cpu().numpy()
        chunks.append(emb)

    return np.concatenate(chunks, axis=0)
