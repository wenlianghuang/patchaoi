#!/usr/bin/env python3
"""Phase 0 acceptance: lock tensor contract and verify backbone alignment.

Checks:
  1. PatchAOI DINO wrapper vs AOI Dinov3Backbone → flat cosine >= min_cosine
  2. Same image run twice → max |diff| == 0 (deterministic)
  3. Output shape == (1, 24, 24, 384)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import click
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
AOI_ROOT = Path("/Volumes/T7_SSD/AOI_Example")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(AOI_ROOT) not in sys.path:
    sys.path.insert(0, str(AOI_ROOT))

from patchaoi.constants import GRID, IMAGE_SIZE, MODEL_ID, MODEL_KEY  # noqa: E402
from patchaoi.preprocess import PreprocessConfig, preprocess_pil  # noqa: E402
from patchaoi.backbone.dinov3 import describe_contract, load_vits16_wrapper  # noqa: E402

EXPECTED_OUTPUT_SHAPE = (1, GRID, GRID, 384)
DEFAULT_OUT = ROOT / "outputs" / "phase0" / "contract_report.json"


def _load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _cosine_flat(a: np.ndarray, b: np.ndarray) -> float:
    va = torch.from_numpy(np.asarray(a, dtype=np.float32).reshape(-1))
    vb = torch.from_numpy(np.asarray(b, dtype=np.float32).reshape(-1))
    return float(F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item())


def _patch_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    if aa.ndim == 4:
        aa = aa[0]
        bb = bb[0]
    num = np.sum(aa * bb, axis=-1)
    den = np.linalg.norm(aa, axis=-1) * np.linalg.norm(bb, axis=-1)
    return num / np.maximum(den, 1e-12)


def _default_image_paths() -> list[Path]:
    candidates = [
        AOI_ROOT / "IMG_0982.jpg",
        AOI_ROOT / "data" / "good" / "IMG_0968.jpg",
    ]
    return [p for p in candidates if p.exists()]


@click.command()
@click.option(
    "--image",
    "images",
    multiple=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Image path(s). Default: AOI sample if present.",
)
@click.option("--image-size", type=int, default=IMAGE_SIZE, show_default=True)
@click.option(
    "--model-path",
    type=str,
    default=None,
    help="HF id or local folder (default: facebook/dinov3-vits16-pretrain-lvd1689m)",
)
@click.option("--min-cosine", type=float, default=0.999, show_default=True)
@click.option(
    "--local-files-only/--download",
    default=False,
    show_default=True,
    help="Fail if weights are not cached vs allow Hub download.",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=DEFAULT_OUT,
    show_default=True,
    help="JSON report path",
)
def main(
    images: tuple[Path, ...],
    image_size: int,
    model_path: str | None,
    min_cosine: float,
    local_files_only: bool,
    out: Path,
) -> None:
    from aoi.backbone import Dinov3Backbone

    paths = list(images) or _default_image_paths()
    if not paths:
        raise click.ClickException(
            "No --image given and no default sample found under AOI_Example/"
        )

    click.echo(f"PatchAOI Phase 0 — contract verification")
    click.echo(f"Model: {MODEL_KEY} ({model_path or MODEL_ID})")
    click.echo(f"image_size={image_size}, expected output={EXPECTED_OUTPUT_SHAPE}")

    reference = Dinov3Backbone(
        model_path=model_path,
        model_key=MODEL_KEY,
        image_size=image_size,
        local_files_only=local_files_only,
        device=None,
    )
    wrapper = load_vits16_wrapper(
        model_path=model_path,
        image_size=image_size,
        device=reference.device,
        local_files_only=local_files_only,
    )
    cfg = PreprocessConfig(image_size=image_size)
    contract = describe_contract(wrapper)
    click.echo(f"Contract: {json.dumps(contract, indent=2)}")

    # Preprocess parity: fixed path vs HF processor
    sample = _load_rgb(paths[0])
    fixed_pv = preprocess_pil(sample, cfg)
    hf_pv = reference.processor(
        images=[sample],
        return_tensors="pt",
        size={"height": image_size, "width": image_size},
    )["pixel_values"]
    pv_max_abs = float((fixed_pv - hf_pv).abs().max().item())
    pv_cosine = float(
        F.cosine_similarity(fixed_pv.flatten().unsqueeze(0), hf_pv.flatten().unsqueeze(0)).item()
    )
    click.echo(f"Preprocess vs HF: max|diff|={pv_max_abs:.6e}  cosine={pv_cosine:.8f}")

    alignment_results: list[dict] = []
    deterministic_results: list[dict] = []
    shape_ok = True
    worst_flat = 1.0

    with torch.inference_mode():
        for path in paths:
            image = _load_rgb(path)
            ref = reference.extract_one(image).embeddings
            pv = preprocess_pil(image, cfg).to(wrapper.device)  # type: ignore[attr-defined]
            wrapped = wrapper(pv).detach().float().cpu().numpy()

            flat = _cosine_flat(ref, wrapped)
            patch = _patch_cosines(ref, wrapped)
            shape_match = tuple(wrapped.shape) == EXPECTED_OUTPUT_SHAPE
            shape_ok = shape_ok and shape_match

            alignment_results.append(
                {
                    "image": str(path),
                    "flat_cosine": flat,
                    "patch_cosine_mean": float(patch.mean()),
                    "patch_cosine_min": float(patch.min()),
                    "shape_ref": list(ref.shape),
                    "shape_wrapper": list(wrapped.shape),
                    "shape_match": shape_match,
                }
            )
            worst_flat = min(worst_flat, flat)
            click.echo(
                f"Align  {path.name}: flat_cos={flat:.8f}  "
                f"patch_mean={alignment_results[-1]['patch_cosine_mean']:.8f}  "
                f"shape={list(wrapped.shape)}"
            )

            run_a = wrapper(pv).detach().float().cpu().numpy()
            run_b = wrapper(pv).detach().float().cpu().numpy()
            max_diff = float(np.max(np.abs(run_a - run_b)))
            deterministic_results.append(
                {
                    "image": str(path),
                    "max_abs_diff": max_diff,
                    "deterministic": max_diff == 0.0,
                }
            )
            click.echo(f"Determ {path.name}: max|diff|={max_diff:.6e}")

    passed = (
        worst_flat >= min_cosine
        and pv_cosine >= min_cosine
        and shape_ok
        and all(r["deterministic"] for r in deterministic_results)
    )

    report = {
        "phase": "phase0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_key": MODEL_KEY,
        "model_path": model_path or MODEL_ID,
        "image_size": image_size,
        "expected_output_shape": list(EXPECTED_OUTPUT_SHAPE),
        "min_cosine": min_cosine,
        "preprocess_max_abs_diff": pv_max_abs,
        "preprocess_cosine": pv_cosine,
        "contract": contract,
        "alignment": alignment_results,
        "deterministic": deterministic_results,
        "worst_flat_cosine": worst_flat,
        "shape_ok": shape_ok,
        "passed": passed,
    }

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    click.echo(f"Wrote report → {out}")

    if not passed:
        reasons = []
        if worst_flat < min_cosine:
            reasons.append(f"alignment cosine {worst_flat:.8f} < {min_cosine}")
        if pv_cosine < min_cosine:
            reasons.append(f"preprocess cosine {pv_cosine:.8f} < {min_cosine}")
        if not shape_ok:
            reasons.append(f"output shape != {EXPECTED_OUTPUT_SHAPE}")
        if not all(r["deterministic"] for r in deterministic_results):
            reasons.append("non-deterministic forward pass")
        raise click.ClickException("Phase 0 FAILED: " + "; ".join(reasons))

    click.echo(f"Phase 0 PASSED (worst flat cosine={worst_flat:.8f})")


if __name__ == "__main__":
    main()
