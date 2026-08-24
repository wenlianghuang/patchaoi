#!/usr/bin/env python3
"""Phase 1D: Python inference latency benchmark for backbone comparison."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import click
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchaoi.backbone.factory import backbone_slug, describe_backbone, load_backbone  # noqa: E402
from patchaoi.constants import IMAGE_SIZE  # noqa: E402
from patchaoi.defaults import DEFAULT_CATEGORY, DEFAULT_DATASET  # noqa: E402
from patchaoi.io import dataset_layout, first_image, load_rgb  # noqa: E402
from patchaoi.preprocess import PreprocessConfig, preprocess_pil  # noqa: E402


@click.command()
@click.option(
    "--backbone",
    type=click.Choice(["dinov3", "efficientnet"]),
    multiple=True,
    default=("dinov3", "efficientnet"),
    show_default=True,
)
@click.option("--category", type=str, default=DEFAULT_CATEGORY, show_default=True)
@click.option(
    "--dataset",
    type=str,
    default=DEFAULT_DATASET,
    show_default=True,
    help="Dataset name under data/, e.g. custom or mvtec",
)
@click.option(
    "--data-root",
    type=click.Path(path_type=Path),
    default=None,
    help="Override data root (default: data/<dataset>)",
)
@click.option("--image-size", type=int, default=IMAGE_SIZE, show_default=True)
@click.option("--warmup", type=int, default=10, show_default=True)
@click.option("--runs", type=int, default=100, show_default=True)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase1" / "compare" / "fps_python.json",
    show_default=True,
)
@click.option("--local-files-only/--download", default=True, show_default=True)
def main(
    backbone: tuple[str, ...],
    category: str,
    dataset: str,
    data_root: Path | None,
    image_size: int,
    warmup: int,
    runs: int,
    out: Path,
    local_files_only: bool,
) -> None:
    if data_root is None:
        data_root = ROOT / "data" / dataset
    layout = dataset_layout(data_root, category)
    sample_dir = layout.test_good if layout.test_good.is_dir() else layout.train_good
    sample_path = first_image(sample_dir)
    image = load_rgb(sample_path)
    cfg = PreprocessConfig(image_size=image_size)

    results: list[dict] = []
    for name in backbone:
        slug = backbone_slug(name)
        click.echo(f"Benchmark {slug} …")
        model = load_backbone(
            name,
            image_size=image_size,
            local_files_only=local_files_only,
        )
        device = getattr(model, "device", next(model.parameters()).device)
        pixel_values = preprocess_pil(image, cfg).to(device)

        with torch.inference_mode():
            for _ in range(warmup):
                model(pixel_values)

            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()

            times: list[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                model(pixel_values)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elif device.type == "mps":
                    torch.mps.synchronize()
                times.append(time.perf_counter() - t0)

        ms = np.asarray(times, dtype=np.float64) * 1000.0
        info = describe_backbone(model)
        entry = {
            "backbone": slug,
            "category": category,
            "sample_image": str(sample_path),
            "device": str(device),
            "warmup": warmup,
            "runs": runs,
            "latency_ms_mean": float(ms.mean()),
            "latency_ms_p50": float(np.percentile(ms, 50)),
            "latency_ms_p99": float(np.percentile(ms, 99)),
            "fps_mean": float(1000.0 / ms.mean()),
            "model_key": info["model_key"],
            "embed_dim": info["embed_dim"],
            "param_bytes": info["param_bytes"],
            "param_mb": round(info["param_bytes"] / 1e6, 2),
        }
        results.append(entry)
        click.echo(
            f"  {slug}: P50={entry['latency_ms_p50']:.2f}ms  "
            f"FPS={entry['fps_mean']:.1f}  params≈{entry['param_mb']:.1f}MB"
        )

    payload = {
        "phase": "1D",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    click.echo(f"Saved → {out}")


if __name__ == "__main__":
    main()
