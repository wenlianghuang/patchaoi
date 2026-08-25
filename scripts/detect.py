#!/usr/bin/env python3
"""Detect defects on new images against a good-sample Memory Bank.

Works on a single file or a folder. Does not require an MVTec-style test tree.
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
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchaoi.backbone.factory import backbone_slug, load_backbone  # noqa: E402
from patchaoi.bank import MemoryBank  # noqa: E402
from patchaoi.constants import IMAGE_SIZE  # noqa: E402
from patchaoi.defaults import (  # noqa: E402
    DEFAULT_BACKBONE,
    DEFAULT_CATEGORY,
    default_bank_dir,
    default_config_path,
    resolve_bank_npz,
)
from patchaoi.infer import infer_one  # noqa: E402
from patchaoi.io import list_images, load_rgb  # noqa: E402
from patchaoi.segment import SegmentConfig  # noqa: E402
from patchaoi.shape import shape_config_from_yaml  # noqa: E402
from patchaoi.vis import make_triptych, overlay_heatmap, overlay_mask, save_triptych  # noqa: E402


def _backbone_from_bank(bank: MemoryBank, override: str | None) -> str:
    if override:
        return backbone_slug(override)
    notes = bank.meta.notes or {}
    if notes.get("backbone"):
        return backbone_slug(str(notes["backbone"]))
    key = str(bank.meta.model_key or "").lower()
    if "efficientnet" in key:
        return "efficientnet"
    return DEFAULT_BACKBONE


@click.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Image file or folder of unseen items",
)
@click.option(
    "--bank",
    "bank_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Bank pack dir or bank.npz (default: outputs/phase1/bank/dinov3_<category>)",
)
@click.option(
    "--category",
    type=str,
    default=DEFAULT_CATEGORY,
    show_default=True,
    help="Used only to resolve the default bank path",
)
@click.option(
    "--backbone",
    type=click.Choice(["dinov3", "efficientnet"]),
    default=None,
    help="Override backbone (default: from bank metadata)",
)
@click.option(
    "--threshold",
    type=float,
    default=None,
    help="Override bank-calibrated threshold",
)
@click.option(
    "--out",
    "out_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: outputs/detect/<category>)",
)
@click.option("--image-size", type=int, default=None)
@click.option("--shape/--no-shape", default=None, help="Ellipse/chip rule (default: from config).")
@click.option("--local-files-only/--download", default=True, show_default=True)
def main(
    input_path: Path,
    bank_path: Path | None,
    category: str,
    backbone: str | None,
    threshold: float | None,
    out_dir: Path | None,
    image_size: int | None,
    shape: bool | None,
    local_files_only: bool,
) -> None:
    if bank_path is None:
        bank_path = default_bank_dir(category)
    try:
        npz_path = resolve_bank_npz(bank_path)
    except FileNotFoundError as exc:
        raise click.ClickException(
            f"{exc}. Build first: python3 scripts/build_bank.py --category {category}"
        ) from exc

    bank = MemoryBank.load_npz(npz_path)
    slug = _backbone_from_bank(bank, backbone)
    image_size = image_size or int(bank.meta.image_size or IMAGE_SIZE)
    if out_dir is None:
        out_dir = ROOT / "outputs" / "detect" / category
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_backbone(slug, image_size=image_size, local_files_only=local_files_only)
    paths = list_images(input_path)
    decision_thr = float(threshold) if threshold is not None else float(bank.meta.threshold)
    segment_config = SegmentConfig(threshold=decision_thr, image_size=image_size)
    cfg_path = default_config_path(slug)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    shape_config = shape_config_from_yaml(cfg or {}, category)
    if shape is False:
        shape_config = None
    elif shape is True and shape_config is None:
        from patchaoi.shape import ShapeConfig

        shape_config = ShapeConfig()

    click.echo(f"Bank: {npz_path.parent}  threshold={decision_thr:.6f}  backbone={slug}")
    if shape_config is not None:
        click.echo(f"Shape rule: ellipse chip  ar_deficit>={shape_config.ar_deficit_threshold}")
    click.echo(f"Input: {len(paths)} image(s) from {input_path}")
    click.echo(f"Output: {out_dir}")

    rows: list[dict] = []
    for path in paths:
        image = load_rgb(path)
        result = infer_one(
            model,
            bank,
            image,
            image_size=image_size,
            segment_config=segment_config,
            shape_config=shape_config,
        )
        label = "NG" if result.is_ng else "OK"
        stem = path.stem
        triptych_path = out_dir / f"{stem}_triptych.png"
        heatmap_path = out_dir / f"{stem}_heatmap.png"
        overlay_path = out_dir / f"{stem}_overlay.png"
        mask_path = out_dir / f"{stem}_mask.png"

        triptych = make_triptych(
            image,
            result.anomaly_map_up,
            result.mask,
            title=path.name,
            score=result.image_score,
            threshold=result.threshold,
            is_ng=result.is_ng,
            image_size=image_size,
            note=result.shape_reason if result.shape_ng else "",
            regions=result.regions,
        )
        save_triptych(triptych_path, triptych)
        Image.fromarray(overlay_heatmap(image, result.anomaly_map_up, size=image_size)).save(
            heatmap_path
        )
        Image.fromarray(
            overlay_mask(image, result.mask, size=image_size, regions=result.regions)
        ).save(overlay_path)
        Image.fromarray((np.asarray(result.mask) > 0).astype(np.uint8) * 255).save(mask_path)

        rows.append(
            {
                "file": str(path),
                "score": float(result.image_score),
                "threshold": float(result.threshold),
                "label": label,
                "is_ng": bool(result.is_ng),
                "shape_ng": bool(result.shape_ng),
                "shape_reason": result.shape_reason,
                "n_regions": len(result.regions),
                "regions": [region.to_jsonable() for region in result.regions],
                "triptych": str(triptych_path),
                "heatmap": str(heatmap_path),
                "overlay": str(overlay_path),
                "mask": str(mask_path),
            }
        )
        extra = f"  {result.shape_reason}" if result.shape_ng else ""
        click.echo(
            f"  [{label}] score={result.image_score:.4f}  "
            f"regions={len(result.regions)}  {path.name}{extra}"
        )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "bank": str(npz_path),
        "threshold": decision_thr,
        "backbone": slug,
        "n_images": len(rows),
        "n_ng": sum(1 for r in rows if r["is_ng"]),
        "results": rows,
    }
    summary_path = out_dir / "results.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    click.echo(f"Done. {summary['n_ng']}/{len(rows)} NG  |  {summary_path}")


if __name__ == "__main__":
    main()
