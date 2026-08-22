"""PoC2: Patch-level anomaly detection + C++ ONNX deployment."""

from .bank import BankMeta, MemoryBank
from .constants import GRID, IMAGE_SIZE, MODEL_ID, MODEL_KEY, PATCH_SIZE
from .preprocess import PreprocessConfig, preprocess_images, preprocess_pil
from .score import calibrate_threshold, image_score
from .backbone.dinov3 import Dinov3PatchEmbedWrapper, describe_contract, load_vits16_wrapper

__all__ = [
    "GRID",
    "IMAGE_SIZE",
    "MODEL_ID",
    "MODEL_KEY",
    "PATCH_SIZE",
    "PreprocessConfig",
    "preprocess_images",
    "preprocess_pil",
    "Dinov3PatchEmbedWrapper",
    "load_vits16_wrapper",
    "describe_contract",
    "BankMeta",
    "MemoryBank",
    "image_score",
    "calibrate_threshold",
]
