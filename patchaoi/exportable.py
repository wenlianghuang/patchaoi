"""ONNX/TorchScript-friendly DINOv3 wrapper (fixed-sequence attention patch)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.dinov3_vit.modeling_dinov3_vit import (
    DINOv3ViTAttention,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from .constants import IMAGE_SIZE, MODEL_ID, MODEL_KEY, PATCH_SIZE


def sequence_length(
    image_size: int = IMAGE_SIZE,
    patch_size: int = PATCH_SIZE,
    num_register_tokens: int = 4,
) -> int:
    grid = image_size // patch_size
    return 1 + num_register_tokens + grid * grid


def _make_fixed_attention_forward(seq_len: int):
    def fixed_forward(
        self: DINOv3ViTAttention,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ):
        batch_size = hidden_states.shape[0]
        patches = seq_len

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, patches, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings  # type: ignore[misc]
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(batch_size, patches, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return fixed_forward


class ExportablePatchEmbed(nn.Module):
    """Export-friendly wrapper without dynamic shape asserts in forward."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        image_size: int = IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        num_register_tokens: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.grid = self.image_size // self.patch_size
        if num_register_tokens is None:
            num_register_tokens = int(getattr(backbone.config, "num_register_tokens", 4))
        self.num_register_tokens = int(num_register_tokens)
        self.embed_dim = int(backbone.config.hidden_size)
        self.seq_len = sequence_length(self.image_size, self.patch_size, self.num_register_tokens)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(pixel_values=pixel_values).last_hidden_state
        tokens = hidden[:, 1 + self.num_register_tokens :, :]
        tokens = F.normalize(tokens, dim=-1)
        b = tokens.shape[0]
        return tokens.reshape(b, self.grid, self.grid, tokens.shape[-1])


def load_exportable_vits16(
    model_path: str | Path | None = None,
    *,
    image_size: int = IMAGE_SIZE,
    device: str | torch.device = "cpu",
    local_files_only: bool = False,
) -> ExportablePatchEmbed:
    source = str(model_path) if model_path else MODEL_ID
    path = Path(source)
    if path.exists():
        source = str(path.resolve())

    backbone = AutoModel.from_pretrained(
        source,
        local_files_only=local_files_only,
        attn_implementation="eager",
    )
    backbone.eval()
    nreg = int(getattr(backbone.config, "num_register_tokens", 4))
    seq_len = sequence_length(image_size, PATCH_SIZE, nreg)
    DINOv3ViTAttention.forward = _make_fixed_attention_forward(seq_len)  # type: ignore[assignment]

    wrapper = ExportablePatchEmbed(
        backbone,
        image_size=image_size,
        patch_size=PATCH_SIZE,
        num_register_tokens=nreg,
    )
    wrapper.eval().to(torch.device(device))
    wrapper.model_key = MODEL_KEY  # type: ignore[attr-defined]
    wrapper.model_path = source  # type: ignore[attr-defined]
    return wrapper
