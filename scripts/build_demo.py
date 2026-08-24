#!/usr/bin/env python3
"""Phase 3: build demo dashboard + presentation pack."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import click

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchaoi.defaults import DEFAULT_CATEGORY, default_align_image, default_bank_dir  # noqa: E402
from patchaoi.demo import build_demo_pack  # noqa: E402


@click.command()
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase3",
    show_default=True,
)
@click.option(
    "--metrics-dir",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase1" / "metrics",
    show_default=True,
)
@click.option(
    "--compare-csv",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase1" / "compare" / "dinov3_vs_efficientnet.csv",
    show_default=True,
)
@click.option(
    "--fps-json",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase1" / "compare" / "fps_python.json",
    show_default=True,
)
@click.option(
    "--align-report",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase2" / "align_report.json",
    show_default=True,
)
@click.option(
    "--benchmark-json",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase2" / "benchmark.json",
    show_default=True,
)
@click.option(
    "--vis-root",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase1" / "vis",
    show_default=True,
)
@click.option(
    "--onnx",
    type=click.Path(path_type=Path),
    default=ROOT / "outputs" / "phase2" / "dinov3_vits16_384.onnx",
    show_default=True,
)
@click.option(
    "--bank-dir",
    type=click.Path(path_type=Path),
    default=default_bank_dir(),
    show_default=True,
)
@click.option(
    "--align-image",
    type=click.Path(path_type=Path),
    default=default_align_image(),
    show_default=True,
)
@click.option(
    "--cpp-bin",
    type=click.Path(path_type=Path),
    default=ROOT / "cpp" / "build" / "patchaoi_infer",
    show_default=True,
)
@click.option(
    "--cpp-benchmark-bin",
    type=click.Path(path_type=Path),
    default=ROOT / "cpp" / "build" / "patchaoi_benchmark",
    show_default=True,
)
@click.option(
    "--categories",
    default=DEFAULT_CATEGORY,
    show_default=True,
    help="Comma-separated categories for charts/gallery",
)
@click.option(
    "--skip-cpp-benchmark/--run-cpp-benchmark",
    default=False,
    show_default=True,
    help="Reuse existing benchmark JSON instead of re-running C++",
)
@click.option(
    "--skip-align-panel/--run-align-panel",
    default=False,
    show_default=True,
    help="Skip Python vs C++ visual panel (needs patchaoi_infer)",
)
@click.option("--local-files-only/--download", default=True, show_default=True)
@click.option("--gpu/--cpu", default=True, show_default=True, help="Benchmark with GPU (MPS/CoreML)")
def main(
    out_dir: Path,
    metrics_dir: Path,
    compare_csv: Path,
    fps_json: Path,
    align_report: Path,
    benchmark_json: Path,
    vis_root: Path,
    onnx: Path,
    bank_dir: Path,
    align_image: Path,
    cpp_bin: Path,
    cpp_benchmark_bin: Path,
    categories: str,
    skip_cpp_benchmark: bool,
    skip_align_panel: bool,
    local_files_only: bool,
    gpu: bool,
) -> None:
    cats = tuple(c.strip() for c in categories.split(",") if c.strip())
    if not align_image.exists():
        raise click.ClickException(f"Missing align image: {align_image}")
    if not onnx.exists():
        raise click.ClickException(f"Missing ONNX: {onnx}")
    if not (bank_dir / "bank.npz").exists():
        raise click.ClickException(f"Missing bank: {bank_dir / 'bank.npz'}")

    click.echo("Building Phase 3 demo pack …")
    manifest = build_demo_pack(
        out_dir=Path(out_dir),
        metrics_dir=Path(metrics_dir),
        compare_csv=Path(compare_csv),
        fps_json=Path(fps_json),
        align_report=Path(align_report),
        benchmark_json=Path(benchmark_json),
        vis_root=Path(vis_root),
        onnx=Path(onnx),
        bank_dir=Path(bank_dir),
        cpp_bin=Path(cpp_bin),
        cpp_benchmark_bin=Path(cpp_benchmark_bin),
        align_image=Path(align_image),
        categories=cats,
        enable_cpp_benchmark=not skip_cpp_benchmark,
        enable_align_panel=not skip_align_panel,
        local_files_only=local_files_only,
        use_gpu=gpu,
    )

    click.echo("")
    click.echo("Phase 3 demo pack ready:")
    click.echo(f"  Dashboard  → {out_dir / 'index.html'}")
    click.echo(f"  Manifest   → {out_dir / 'demo_manifest.json'}")
    click.echo(f"  Zip pack   → {out_dir / 'demo_pack.zip'}")
    click.echo("")
    click.echo(json.dumps(
        {
            "gpu": gpu,
            "python_device": manifest["gpu_mode"].get("python_device"),
            "cpp_provider": manifest["gpu_mode"].get("cpp_execution_provider"),
            "python_full_p50_ms": manifest["latency"]["python_full"]["latency_ms_p50"],
            "cpp_full_p50_ms": (manifest["latency"]["cpp_full"] or {}).get("latency_ms_p50"),
            "align_score_diff": manifest["align"].get("score_diff"),
            "gallery_items": len(manifest["gallery"]),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
