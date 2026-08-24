#!/usr/bin/env python3
"""Phase 1D: aggregate DINOv3 vs EfficientNet comparison table."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import click

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_METRICS = ROOT / "outputs" / "phase1" / "metrics"
DEFAULT_FPS = ROOT / "outputs" / "phase1" / "compare" / "fps_python.json"
DEFAULT_OUT = ROOT / "outputs" / "phase1" / "compare" / "dinov3_vs_efficientnet.csv"


def _load_metrics(metrics_dir: Path, backbone: str, category: str) -> dict | None:
    path = metrics_dir / f"{backbone}_{category}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@click.command()
@click.option(
    "--categories",
    default="medicine",
    show_default=True,
    help="Comma-separated categories",
)
@click.option(
    "--metrics-dir",
    type=click.Path(path_type=Path),
    default=DEFAULT_METRICS,
    show_default=True,
)
@click.option(
    "--fps-json",
    type=click.Path(path_type=Path),
    default=DEFAULT_FPS,
    show_default=True,
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=DEFAULT_OUT,
    show_default=True,
)
def main(
    categories: str,
    metrics_dir: Path,
    fps_json: Path,
    out: Path,
) -> None:
    cats = [c.strip() for c in categories.split(",") if c.strip()]
    fps_by_backbone: dict[str, dict] = {}
    if fps_json.exists():
        fps_data = json.loads(fps_json.read_text(encoding="utf-8"))
        for row in fps_data.get("results", []):
            fps_by_backbone[row["backbone"]] = row

    rows: list[dict] = []
    for cat in cats:
        for backbone in ("dinov3", "efficientnet"):
            m = _load_metrics(metrics_dir, backbone, cat)
            if m is None:
                click.echo(f"Skip missing metrics: {backbone}_{cat}")
                continue
            fps = fps_by_backbone.get(backbone, {})
            rows.append(
                {
                    "category": cat,
                    "backbone": backbone,
                    "image_auroc": round(m["image_auroc"], 4),
                    "pixel_auroc": round(m["pixel_auroc"], 4),
                    "pro": round(m["pro"], 4),
                    "threshold": round(m["threshold"], 4),
                    "fpr_overkill": round(m["operating_point"]["fpr_overkill"], 4),
                    "fnr_underkill": round(m["operating_point"]["fnr_underkill"], 4),
                    "latency_ms_p50": fps.get("latency_ms_p50", ""),
                    "fps_mean": round(fps.get("fps_mean", 0), 2) if fps else "",
                    "param_mb": fps.get("param_mb", ""),
                }
            )

    if not rows:
        raise click.ClickException("No metrics found. Run build_bank + evaluate for the requested categories.")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = out.with_suffix(".json")
    summary_path.write_text(
        json.dumps(
            {
                "phase": "1D",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    click.echo(f"Saved comparison → {out}")
    click.echo(f"Saved summary   → {summary_path}")
    click.echo("")
    click.echo(f"{'Backbone':<14} {'Category':<12} {'ImgAUC':>8} {'PixAUC':>8} {'PRO':>8} {'P50ms':>8} {'FPS':>8}")
    for r in rows:
        click.echo(
            f"{r['backbone']:<14} {r['category']:<12} "
            f"{r['image_auroc']:>8.4f} {r['pixel_auroc']:>8.4f} {r['pro']:>8.4f} "
            f"{str(r['latency_ms_p50']):>8} {str(r['fps_mean']):>8}"
        )


if __name__ == "__main__":
    main()
