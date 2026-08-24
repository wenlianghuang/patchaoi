#!/usr/bin/env python3
"""Phase 2A: export DINOv3 vits16 patch-embed graph to ONNX."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import click
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchaoi.constants import IMAGE_SIZE, MODEL_ID, MODEL_KEY  # noqa: E402
from patchaoi.exportable import load_exportable_vits16  # noqa: E402


def _flat_cos(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12))


@click.command()
@click.option("--image-size", type=int, default=IMAGE_SIZE, show_default=True)
@click.option("--model-path", type=str, default=None, help="HF id or local folder")
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase2" / "dinov3_vits16_384.onnx",
    show_default=True,
)
@click.option("--opset", type=int, default=17, show_default=True)
@click.option("--local-files-only/--download", default=False, show_default=True)
def main(
    image_size: int,
    model_path: str | None,
    out: Path,
    opset: int,
    local_files_only: bool,
) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    click.echo(f"Loading exportable {MODEL_KEY} ({model_path or MODEL_ID}) …")
    model = load_exportable_vits16(
        model_path=model_path,
        image_size=image_size,
        device="cpu",
        local_files_only=local_files_only,
    )
    example = torch.randn(1, 3, image_size, image_size)
    with torch.inference_mode():
        ref = model(example)

    click.echo(f"Exporting ONNX opset={opset} → {out}")
    torch.onnx.export(
        model,
        example,
        str(out),
        input_names=["pixel_values"],
        output_names=["embeddings"],
        opset_version=opset,
        dynamo=False,
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    y_onnx = sess.run(None, {"pixel_values": example.numpy().astype(np.float32)})[0]
    cos = _flat_cos(ref.numpy(), y_onnx)

    manifest = {
        "phase": "2A",
        "model_key": MODEL_KEY,
        "model_id": model_path or MODEL_ID,
        "image_size": image_size,
        "input_shape": [1, 3, image_size, image_size],
        "output_shape": list(ref.shape),
        "embed_dim": model.embed_dim,
        "grid": model.grid,
        "onnx_path": str(out),
        "onnx_selfcheck_flat_cosine": cos,
    }
    manifest_path = out.parent / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    click.echo(f"ONNX selfcheck flat cosine={cos:.8f}")
    click.echo(f"Wrote manifest → {manifest_path}")
    if cos < 0.999:
        raise click.ClickException(f"ONNX selfcheck failed: cosine={cos:.8f} < 0.999")


if __name__ == "__main__":
    main()
