"""Locked Phase-0 model / tensor contract for Python ↔ C++ parity."""

from __future__ import annotations

MODEL_KEY = "vits16"
MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"

# Fixed square input. Must be multiple of PATCH_SIZE.
IMAGE_SIZE = 384
PATCH_SIZE = 16
GRID = IMAGE_SIZE // PATCH_SIZE  # 24

# ImageNet mean/std — matches DINOv3 HF preprocessor_config.json
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Anomaly scoring defaults (Phase 1 will calibrate)
DEFAULT_SCORE_MODE = "max"
DEFAULT_THRESHOLD = 0.35
