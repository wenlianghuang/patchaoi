#!/usr/bin/env python3
"""Build a Normal Memory Bank from train/good with Coreset sampling.

Dataset root is ``data/<dataset>/`` (default ``data/custom``).
Outputs under outputs/phase1/bank/<backbone>_<category>/:
  bank.npz, meta.json, vectors.bin, build_report.json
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

from patchaoi.backbone.factory import backbone_slug, load_backbone  # noqa: E402
from patchaoi.bank import BankMeta, MemoryBank  # noqa: E402
from patchaoi.constants import IMAGE_SIZE, PATCH_SIZE  # noqa: E402
from patchaoi.coreset import coreset_sampling  # noqa: E402
from patchaoi.defaults import DEFAULT_CATEGORY, DEFAULT_DATASET, default_config_path  # noqa: E402
from patchaoi.embed import extract_patch_embeddings  # noqa: E402
from patchaoi.io import dataset_layout, list_images, load_rgb  # noqa: E402
from patchaoi.score import calibrate_threshold, image_score  # noqa: E402


def _load_config(config_path: Path | None) -> dict:
    if config_path is None:
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _flatten_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """(N, H, W, C) → (N*H*W, C), re-L2-normalize per patch."""
    n, h, w, c = embeddings.shape
    flat = embeddings.reshape(-1, c).astype(np.float32, copy=False)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.clip(norms, 1e-8, None)


@click.command()
@click.option(
    "--category",
    type=str,
    default=DEFAULT_CATEGORY,
    show_default=True,
    help="Category folder name, e.g. medicine",
)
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
@click.option(
    "--backbone",
    type=click.Choice(["dinov3", "efficientnet"]),
    default="dinov3",
    show_default=True,
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Config yaml (default depends on --backbone)",
)
@click.option("--image-size", type=int, default=None)
@click.option("--coreset-size", type=int, default=None, help="Target bank size (default from config)")
@click.option("--seed", type=int, default=None)
@click.option("--batch-size", type=int, default=8, show_default=True)
@click.option("--score-mode", type=str, default=None)
@click.option("--fpr", type=float, default=None, help="Threshold calibration FPR on good images")
@click.option(
    "--calibration-split",
    type=click.Choice(["test_good", "train_good"]),
    default="test_good",
    show_default=True,
    help="Good images used for threshold calibration",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: outputs/phase1/bank/dinov3_<category>)",
)
@click.option("--local-files-only/--download", default=True, show_default=True)
def main(
    category: str,
    dataset: str,
    backbone: str,
    data_root: Path | None,
    config_path: Path | None,
    image_size: int | None,
    coreset_size: int | None,
    seed: int | None,
    batch_size: int,
    score_mode: str | None,
    fpr: float | None,
    calibration_split: str,
    out_dir: Path | None,
    local_files_only: bool,
) -> None:
    slug = backbone_slug(backbone)
    if config_path is None:
        config_path = default_config_path(slug)
    cfg = _load_config(config_path if config_path.exists() else None)
    image_size = image_size or int(cfg.get("image_size", IMAGE_SIZE))
    coreset_size = coreset_size or int(cfg.get("coreset", {}).get("target_size", 2048))
    seed = seed if seed is not None else int(cfg.get("coreset", {}).get("seed", 42))
    score_mode = score_mode or str(cfg.get("score", {}).get("mode", "max"))
    fpr = fpr if fpr is not None else float(cfg.get("score", {}).get("threshold_fpr", 0.05))

    if data_root is None:
        data_root = ROOT / "data" / dataset
    layout = dataset_layout(data_root, category)
    train_paths = list_images(layout.train_good)
    click.echo(f"Dataset: {dataset}  category: {category}  backbone: {slug}")
    click.echo(f"Train good: {len(train_paths)} images from {layout.train_good}")

    model = load_backbone(
        backbone,
        image_size=image_size,
        local_files_only=local_files_only,
    )
    model_key = str(getattr(model, "model_key", slug))
    model_id = str(getattr(model, "model_path", slug))
    train_imgs = [load_rgb(p) for p in train_paths]
    train_emb = extract_patch_embeddings(
        model,
        train_imgs,
        image_size=image_size,
        batch_size=batch_size,
    )
    n_patches_raw = int(train_emb.shape[0] * train_emb.shape[1] * train_emb.shape[2])
    click.echo(
        f"Raw patches: {n_patches_raw} "
        f"({train_emb.shape[0]} images × {train_emb.shape[1]}×{train_emb.shape[2]})"
    )

    flat = _flatten_embeddings(train_emb)
    click.echo(f"Coreset sampling: {flat.shape[0]} → {coreset_size} (seed={seed}) …")
    indices = coreset_sampling(flat, coreset_size, seed=seed, already_normalized=True)
    bank_vectors = np.ascontiguousarray(flat[indices], dtype=np.float32)

    meta = BankMeta(
        model_key=model_key,
        model_id=model_id,
        image_size=image_size,
        patch_size=PATCH_SIZE,
        grid_h=int(train_emb.shape[1]),
        grid_w=int(train_emb.shape[2]),
        embed_dim=int(train_emb.shape[3]),
        n_patches=int(bank_vectors.shape[0]),
        n_source_images=len(train_paths),
        max_patches=coreset_size,
        score_mode=score_mode,
        notes={
            "phase": "1A",
            "backbone": slug,
            "dataset": dataset,
            "category": category,
            "coreset_size": coreset_size,
            "coreset_seed": seed,
            "n_patches_raw": n_patches_raw,
            "coreset_ratio": round(bank_vectors.shape[0] / max(n_patches_raw, 1), 6),
            "train_good_dir": str(layout.train_good),
            "train_files": [p.name for p in train_paths],
        },
    )
    bank = MemoryBank(bank_vectors, meta)

    # Threshold calibration on good images
    if calibration_split == "test_good" and layout.test_good.is_dir():
        try:
            cal_paths = list_images(layout.test_good)
            cal_source = "test_good"
        except FileNotFoundError:
            cal_paths = train_paths
            cal_source = "train_good"
    else:
        cal_paths = train_paths
        cal_source = "train_good"

    click.echo(f"Calibrating threshold on {cal_source}: {len(cal_paths)} images (fpr={fpr})")
    cal_imgs = [load_rgb(p) for p in cal_paths]
    cal_emb = extract_patch_embeddings(
        model,
        cal_imgs,
        image_size=image_size,
        batch_size=batch_size,
        show_progress=False,
    )
    good_scores: list[float] = []
    for i, e in enumerate(cal_emb):
        amap = bank.anomaly_map(e)
        score = image_score(amap, score_mode)
        good_scores.append(score)
        click.echo(f"  good[{cal_paths[i].name}] score={score:.6f}")

    threshold = calibrate_threshold(good_scores, false_positive_rate=fpr)
    bank.meta.threshold = float(threshold)
    bank.meta.notes["calibration"] = {
        "split": cal_source,
        "fpr": fpr,
        "score_mode": score_mode,
        "good_scores": good_scores,
        "threshold": float(threshold),
    }

    if out_dir is None:
        out_dir = ROOT / "outputs" / "phase1" / "bank" / f"{slug}_{category}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pack_paths = bank.save_ipad_pack(out_dir)
    npz_path = out_dir / "bank.npz"
    bank.save_npz(npz_path)

    report = {
        "phase": "1A",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "category": category,
        "backbone": slug,
        "out_dir": str(out_dir),
        "n_source_images": len(train_paths),
        "n_patches_raw": n_patches_raw,
        "n_patches_bank": bank.meta.n_patches,
        "coreset_size": coreset_size,
        "coreset_ratio": bank.meta.notes["coreset_ratio"],
        "embed_dim": bank.meta.embed_dim,
        "threshold": bank.meta.threshold,
        "score_mode": score_mode,
        "calibration_split": cal_source,
        "good_scores": good_scores,
        "files": {
            "npz": str(npz_path),
            "meta": str(pack_paths["meta"]),
            "vectors": str(pack_paths["vectors"]),
        },
    }
    report_path = out_dir / "build_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    click.echo(f"Saved bank → {out_dir}")
    click.echo(
        f"  patches: N={bank.meta.n_patches} C={bank.meta.embed_dim} "
        f"(coreset {bank.meta.notes['coreset_ratio']:.2%} of raw)"
    )
    click.echo(f"  threshold={bank.meta.threshold:.6f}  mode={score_mode}")
    click.echo(f"  report → {report_path}")


if __name__ == "__main__":
    main()
