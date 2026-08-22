"""Backbone registry — load DINOv3 or EfficientNet-B0 patch embedders."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .dinov3 import load_vits16_wrapper
from .efficientnet import load_efficientnet_b0_wrapper

BACKBONE_CHOICES = ("dinov3", "efficientnet")


def load_backbone(
    name: str,
    *,
    image_size: int,
    device: str | None = None,
    local_files_only: bool = False,
) -> nn.Module:
    key = name.lower()
    if key in ("dinov3", "vits16"):
        return load_vits16_wrapper(
            image_size=image_size,
            device=device,
            local_files_only=local_files_only,
        )
    if key in ("efficientnet", "efficientnet_b0", "effnet"):
        return load_efficientnet_b0_wrapper(
            image_size=image_size,
            device=device,
        )
    raise ValueError(f"Unknown backbone '{name}'. Choose from {BACKBONE_CHOICES}")


def backbone_slug(name: str) -> str:
    key = name.lower()
    if key in ("dinov3", "vits16"):
        return "dinov3"
    if key in ("efficientnet", "efficientnet_b0", "effnet"):
        return "efficientnet"
    return key


def default_config_path(name: str) -> str:
    slug = backbone_slug(name)
    if slug == "efficientnet":
        return "configs/efficientnet_mvtec.yaml"
    return "configs/dinov3_mvtec.yaml"


def model_param_bytes(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters()) * 4


def describe_backbone(model: nn.Module) -> dict[str, Any]:
    return {
        "model_key": getattr(model, "model_key", "unknown"),
        "model_id": getattr(model, "model_path", getattr(model, "model_id", "")),
        "embed_dim": int(getattr(model, "embed_dim", 0)),
        "grid": int(getattr(model, "grid", 0)),
        "image_size": int(getattr(model, "image_size", 0)),
        "param_bytes": model_param_bytes(model),
    }
