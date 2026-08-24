#!/usr/bin/env python3
"""Evaluate a labeled test set — Image/Pixel AUROC, PRO, threshold curves.

Prefer ``scripts/evaluate.py``; this file stays as a stable entry point.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import click
import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchaoi.backbone.factory import backbone_slug, load_backbone  # noqa: E402
from patchaoi.bank import MemoryBank  # noqa: E402
from patchaoi.constants import IMAGE_SIZE  # noqa: E402
from patchaoi.defaults import DEFAULT_CATEGORY, DEFAULT_DATASET, default_config_path  # noqa: E402
from patchaoi.embed import extract_patch_embeddings  # noqa: E402
from patchaoi.io import dataset_layout, iter_test, load_gt_mask, load_rgb  # noqa: E402
from patchaoi.metrics import (  # noqa: E402
    compute_pro,
    curve_to_records,
    image_auroc,
    pixel_auroc,
    threshold_curve_image,
)
from patchaoi.score import image_score  # noqa: E402
from patchaoi.segment import upsample_anomaly_map  # noqa: E402
from patchaoi.shape import evaluate_ellipse_chip, shape_config_from_yaml  # noqa: E402


def _load_config(config_path: Path | None) -> dict:
    if config_path is None or not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _group_by_batch(samples, batch_size: int):
    for i in range(0, len(samples), batch_size):
        yield samples[i : i + batch_size]


@click.command()
@click.option("--category", type=str, default=DEFAULT_CATEGORY, show_default=True)
@click.option(
    "--backbone",
    type=click.Choice(["dinov3", "efficientnet"]),
    default="dinov3",
    show_default=True,
)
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
    help="Bank dir (default: outputs/phase1/bank/<backbone>_<category>)",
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
    default=None,
    help="Config yaml (default depends on --backbone)",
)
@click.option("--image-size", type=int, default=None)
@click.option("--batch-size", type=int, default=8, show_default=True)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Metrics output dir (default: outputs/phase1/metrics)",
)
@click.option("--local-files-only/--download", default=True, show_default=True)
@click.option("--plot/--no-plot", default=True, show_default=True)
def main(
    category: str,
    backbone: str,
    dataset: str,
    bank_dir: Path | None,
    data_root: Path | None,
    config_path: Path,
    image_size: int | None,
    batch_size: int,
    out_dir: Path | None,
    local_files_only: bool,
    plot: bool,
) -> None:
    slug = backbone_slug(backbone)
    if config_path is None:
        config_path = default_config_path(slug)
    cfg = _load_config(config_path if config_path.exists() else None)
    image_size = image_size or int(cfg.get("image_size", IMAGE_SIZE))

    if bank_dir is None:
        bank_dir = ROOT / "outputs" / "phase1" / "bank" / f"{slug}_{category}"
    bank_dir = Path(bank_dir)
    npz_path = bank_dir / "bank.npz"
    if not npz_path.exists():
        raise click.ClickException(f"Missing bank: {npz_path}")

    if out_dir is None:
        out_dir = ROOT / "outputs" / "phase1" / "metrics"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if data_root is None:
        data_root = ROOT / "data" / dataset
    layout = dataset_layout(data_root, category)
    samples = iter_test(layout)
    bank = MemoryBank.load_npz(npz_path)
    model = load_backbone(
        backbone,
        image_size=image_size,
        local_files_only=local_files_only,
    )

    click.echo(f"Evaluating {category} ({slug}): {len(samples)} test images")
    click.echo(f"Bank threshold={bank.meta.threshold:.6f}  score_mode={bank.meta.score_mode}")
    shape_config = shape_config_from_yaml(cfg, category)
    if shape_config is not None:
        click.echo("Shape rule: ellipse chip")

    labels: list[int] = []
    scores: list[float] = []
    pixel_true: list[np.ndarray] = []
    pixel_score: list[np.ndarray] = []
    defect_gt: list[np.ndarray] = []
    defect_amap: list[np.ndarray] = []
    good_amap: list[np.ndarray] = []
    per_image: list[dict] = []

    for batch in tqdm(list(_group_by_batch(samples, batch_size)), desc="eval"):
        imgs = [load_rgb(s.path) for s in batch]
        emb_batch = extract_patch_embeddings(
            model, imgs, image_size=image_size, batch_size=len(imgs), show_progress=False
        )
        for i, sample in enumerate(batch):
            emb = emb_batch[i]
            amap = bank.anomaly_map(emb)
            amap_up = upsample_anomaly_map(amap, size=image_size)
            score = image_score(amap, bank.meta.score_mode)
            shape_ng = False
            shape_reason = ""
            if shape_config is not None:
                shape = evaluate_ellipse_chip(imgs[i], shape_config)
                shape_ng = bool(shape.is_ng)
                shape_reason = shape.reason
            is_ng = score >= bank.meta.threshold or shape_ng

            labels.append(sample.label)
            scores.append(score)
            per_image.append(
                {
                    "path": str(sample.path),
                    "defect_type": sample.defect_type,
                    "label": sample.label,
                    "score": score,
                    "is_ng": is_ng,
                    "shape_ng": shape_ng,
                    "shape_reason": shape_reason,
                }
            )

            if sample.label == 0:
                good_amap.append(amap_up)
                pixel_true.append(np.zeros_like(amap_up, dtype=np.uint8))
                pixel_score.append(amap_up)
            else:
                if sample.gt_mask_path is not None:
                    gt = load_gt_mask(sample.gt_mask_path, image_size)
                    defect_gt.append(gt)
                    defect_amap.append(amap_up)
                    pixel_true.append(gt)
                    pixel_score.append(amap_up)

    labels_arr = np.asarray(labels, dtype=np.int32)
    scores_arr = np.asarray(scores, dtype=np.float64)

    img_auc = image_auroc(labels_arr, scores_arr)
    # Custom datasets often have image-level labels only (no GT masks).
    # Pixel AUROC / PRO require both normal and anomalous pixels.
    has_pixel_gt = bool(defect_gt)
    if has_pixel_gt:
        pix_auc: float | None = pixel_auroc(
            np.concatenate([p.ravel() for p in pixel_true]),
            np.concatenate([p.ravel() for p in pixel_score]),
        )
        pro: float | None = compute_pro(defect_gt, defect_amap, good_amap)
    else:
        pix_auc = None
        pro = None
        click.echo("No pixel GT masks found; skipping Pixel AUROC and PRO")
    curve = threshold_curve_image(labels_arr, scores_arr)
    curve_records = curve_to_records(curve)

    # Operating point at bank threshold
    thr = float(bank.meta.threshold)
    good_mask = labels_arr == 0
    defect_mask = labels_arr == 1
    pred_ng = np.asarray([bool(e["is_ng"]) for e in per_image])
    op_fpr = float(pred_ng[good_mask].mean()) if good_mask.any() else 0.0
    op_fnr = float((~pred_ng[defect_mask]).mean()) if defect_mask.any() else 0.0

    metrics = {
        "phase": "1C",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "backbone": slug,
        "bank_dir": str(bank_dir),
        "n_test": len(samples),
        "n_good": int(good_mask.sum()),
        "n_defect": int(defect_mask.sum()),
        "image_auroc": img_auc,
        "has_pixel_gt": has_pixel_gt,
        "pixel_auroc": pix_auc,
        "pro": pro,
        "threshold": thr,
        "operating_point": {
            "fpr_overkill": op_fpr,
            "fnr_underkill": op_fnr,
        },
        "per_image": per_image,
    }

    json_path = out_dir / f"{slug}_{category}.json"
    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = out_dir / f"overkill_underkill_{slug}_{category}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["threshold", "fpr_overkill", "fnr_underkill", "tpr"]
        )
        writer.writeheader()
        writer.writerows(curve_records)

    click.echo(f"Image AUROC: {img_auc:.4f}")
    if pix_auc is not None and pro is not None:
        click.echo(f"Pixel AUROC: {pix_auc:.4f}")
        click.echo(f"PRO:         {pro:.4f}")
    else:
        click.echo("Pixel AUROC: n/a (no ground-truth masks)")
        click.echo("PRO:         n/a (no ground-truth masks)")
    click.echo(f"@ threshold={thr:.4f}: FPR={op_fpr:.4f}  FNR={op_fnr:.4f}")
    click.echo(f"Saved → {json_path}")
    click.echo(f"Saved → {csv_path}")

    if plot:
        try:
            import os

            mpl_dir = out_dir / ".mpl"
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))

            axes[0].plot(curve.fpr, curve.tpr, label="TPR")
            axes[0].plot(curve.fpr, 1.0 - curve.fnr, label="1-FNR")
            axes[0].axvline(op_fpr, color="gray", ls="--", lw=0.8)
            axes[0].set_xlabel("FPR (Overkill)")
            axes[0].set_ylabel("Rate")
            axes[0].set_title(f"{category} — detection vs FPR")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(curve.thresholds, curve.fpr, label="FPR (Overkill)")
            axes[1].plot(curve.thresholds, curve.fnr, label="FNR (Underkill)")
            axes[1].axvline(thr, color="gray", ls="--", lw=0.8, label="bank thr")
            axes[1].set_xlabel("Threshold")
            axes[1].set_ylabel("Rate")
            axes[1].set_title(f"{category} — Overkill / Underkill")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            fig.tight_layout()
            fig_path = out_dir / f"curves_{slug}_{category}.png"
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
            click.echo(f"Saved → {fig_path}")
        except ImportError:
            click.echo("matplotlib not available; skipped plot")


if __name__ == "__main__":
    main()
