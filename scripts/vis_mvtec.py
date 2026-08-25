#!/usr/bin/env python3
"""Batch-visualize heatmap + mask on a category test set.

Prefer ``scripts/visualize.py``; this file stays as a stable entry point.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchaoi.backbone.dinov3 import load_vits16_wrapper  # noqa: E402
from patchaoi.bank import MemoryBank  # noqa: E402
from patchaoi.constants import IMAGE_SIZE  # noqa: E402
from patchaoi.defaults import DEFAULT_CATEGORY, DEFAULT_DATASET, default_config_path  # noqa: E402
from patchaoi.infer import infer_one  # noqa: E402
from patchaoi.io import dataset_layout, list_images, load_rgb  # noqa: E402
from patchaoi.segment import mask_area_ratio  # noqa: E402
from patchaoi.shape import shape_config_from_yaml  # noqa: E402
from patchaoi.vis import make_triptych, save_triptych  # noqa: E402


def _load_config(config_path: Path | None) -> dict:
    if config_path is None or not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _iter_test_groups(test_root: Path) -> list[tuple[str, list[Path]]]:
    groups: list[tuple[str, list[Path]]] = []
    for sub in sorted(test_root.iterdir()):
        if not sub.is_dir():
            continue
        try:
            paths = list_images(sub)
        except FileNotFoundError:
            continue
        groups.append((sub.name, paths))
    return groups


def _sample_paths(paths: list[Path], n: int, seed: int) -> list[Path]:
    if n <= 0 or n >= len(paths):
        return paths
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(paths), size=n, replace=False)
    return [paths[i] for i in sorted(idx.tolist())]


@click.command()
@click.option("--category", type=str, default=DEFAULT_CATEGORY, show_default=True)
@click.option(
    "--dataset",
    type=str,
    default=DEFAULT_DATASET,
    show_default=True,
    help="Dataset name under data/, e.g. custom or mvtec",
)
@click.option(
    "--bank-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Bank pack dir (default: outputs/phase1/bank/dinov3_<category>)",
)
@click.option(
    "--data-root",
    type=click.Path(path_type=Path),
    default=None,
    help="Override data root (default: data/<dataset>)",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path),
    default=default_config_path(),
    show_default=True,
)
@click.option("--image-size", type=int, default=None)
@click.option(
    "--max-per-defect",
    type=int,
    default=10,
    show_default=True,
    help="Max images per defect type (excluding good)",
)
@click.option(
    "--max-good",
    type=int,
    default=5,
    show_default=True,
    help="Max good test images to visualize",
)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output root (default: outputs/phase1/vis/<category>)",
)
@click.option("--local-files-only/--download", default=True, show_default=True)
def main(
    category: str,
    dataset: str,
    bank_dir: Path | None,
    data_root: Path | None,
    config_path: Path,
    image_size: int | None,
    max_per_defect: int,
    max_good: int,
    seed: int,
    out_dir: Path | None,
    local_files_only: bool,
) -> None:
    cfg = _load_config(config_path if config_path.exists() else None)
    image_size = image_size or int(cfg.get("image_size", IMAGE_SIZE))

    if bank_dir is None:
        bank_dir = ROOT / "outputs" / "phase1" / "bank" / f"dinov3_{category}"
    bank_dir = Path(bank_dir)
    npz_path = bank_dir / "bank.npz"
    if not npz_path.exists():
        raise click.ClickException(f"Missing bank: {npz_path}. Run build_bank.py first.")

    if data_root is None:
        data_root = ROOT / "data" / dataset
    layout = dataset_layout(data_root, category)
    if out_dir is None:
        out_dir = ROOT / "outputs" / "phase1" / "vis" / category
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = MemoryBank.load_npz(npz_path)
    model = load_vits16_wrapper(image_size=image_size, local_files_only=local_files_only)

    click.echo(f"Category: {category}")
    click.echo(f"Bank: {bank_dir}  threshold={bank.meta.threshold:.6f}")
    click.echo(f"Output: {out_dir}")
    shape_config = shape_config_from_yaml(cfg, category)
    if shape_config is not None:
        click.echo("Shape rule: ellipse chip")

    entries: list[dict] = []
    groups = _iter_test_groups(layout.test_root)

    for group_name, paths in groups:
        if group_name == "good":
            selected = _sample_paths(paths, max_good, seed)
        else:
            selected = _sample_paths(paths, max_per_defect, seed + hash(group_name) % 10000)

        for path in selected:
            image = load_rgb(path)
            result = infer_one(
                model, bank, image, image_size=image_size, shape_config=shape_config
            )
            stem = path.stem
            out_name = f"{group_name}_{stem}.png"
            triptych = make_triptych(
                image,
                result.anomaly_map_up,
                result.mask,
                title=f"{category}/{group_name}/{path.name}",
                score=result.image_score,
                threshold=result.threshold,
                is_ng=result.is_ng,
                image_size=image_size,
                note=result.shape_reason if result.shape_ng else "",
                regions=result.regions,
            )
            out_path = out_dir / out_name
            save_triptych(out_path, triptych)

            entry = {
                "image": str(path),
                "group": group_name,
                "output": str(out_path),
                "score": result.image_score,
                "is_ng": result.is_ng,
                "shape_ng": result.shape_ng,
                "shape_reason": result.shape_reason,
                "mask_area_ratio": mask_area_ratio(result.mask),
                "n_regions": len(result.regions),
                "regions": [region.to_jsonable() for region in result.regions],
            }
            entries.append(entry)
            click.echo(
                f"  {group_name}/{path.name}: score={result.image_score:.4f} "
                f"{'NG' if result.is_ng else 'OK'}"
                f"{'  ' + result.shape_reason if result.shape_ng else ''}  "
                f"mask={entry['mask_area_ratio']:.4f}  regions={entry['n_regions']}"
            )

    defect_entries = [e for e in entries if e["group"] != "good"]
    good_entries = [e for e in entries if e["group"] == "good"]
    defect_with_signal = sum(1 for e in defect_entries if e["mask_area_ratio"] > 0.001)
    good_empty = sum(1 for e in good_entries if e["mask_area_ratio"] < 0.02)

    report = {
        "phase": "1B",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "bank_dir": str(bank_dir),
        "threshold": bank.meta.threshold,
        "n_outputs": len(entries),
        "n_defect": len(defect_entries),
        "n_good": len(good_entries),
        "defect_with_mask_signal": defect_with_signal,
        "good_mostly_empty": good_empty,
        "entries": entries,
    }
    report_path = out_dir / "vis_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    click.echo(f"Saved {len(entries)} panels → {out_dir}")
    click.echo(f"Report → {report_path}")


if __name__ == "__main__":
    main()
