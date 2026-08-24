#!/usr/bin/env python3
"""Optional: download the public MVTec AD archive for pipeline regression tests."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _venv  # noqa: E402, F401

import click

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_REPO = "micguida1/mvtech_anomaly_detection"
DEFAULT_ARCHIVE = "mvtec_anomaly_detection.tar.xz"
DEFAULT_CATEGORIES = ("metal_nut", "screw")


@click.command()
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=ROOT / "data" / "mvtec",
    show_default=True,
)
@click.option(
    "--category",
    "categories",
    multiple=True,
    default=DEFAULT_CATEGORIES,
    show_default=True,
    help="Categories to extract (repeatable)",
)
@click.option(
    "--repo",
    type=str,
    default=DEFAULT_HF_REPO,
    show_default=True,
)
@click.option(
    "--filename",
    type=str,
    default=DEFAULT_ARCHIVE,
    show_default=True,
)
@click.option(
    "--keep-archive/--no-keep-archive",
    default=False,
    show_default=True,
)
def main(
    out_dir: Path,
    categories: tuple[str, ...],
    repo: str,
    filename: str,
    keep_archive: bool,
) -> None:
    """Download MVTec AD (~5 GB) and extract only requested categories."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise click.ClickException("Install huggingface_hub: pip install huggingface_hub") from exc

    out_dir = Path(out_dir)
    cache_dir = out_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f"Downloading {repo}/{filename} …")
    archive_path = Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
    )
    click.echo(f"Archive: {archive_path} ({archive_path.stat().st_size / 1e9:.2f} GB)")

    extract_root = out_dir / "_extract"
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True)

    click.echo(f"Extracting categories {categories} …")
    import tarfile

    with tarfile.open(archive_path, "r:xz") as tar:
        wanted = set(categories)
        members = []
        for m in tar.getmembers():
            parts = Path(m.name).parts
            if not parts:
                continue
            # Handle mvtec_anomaly_detection/metal_nut/... or metal_nut/...
            for i, part in enumerate(parts):
                if part in wanted and i + 1 < len(parts):
                    members.append(m)
                    break
        if not members:
            raise click.ClickException(
                f"No members matched categories {categories}. "
                f"Sample names: {[m.name for m in tar.getmembers()[:5]]}"
            )
        click.echo(f"Extracting {len(members)} tar members …")
        tar.extractall(path=extract_root, members=members)

    # Normalize layout → out_dir/<category>/train/good/...
    for cat in categories:
        src_candidates = list(extract_root.rglob(cat))
        src = next((p for p in src_candidates if p.is_dir() and p.name == cat), None)
        if src is None:
            raise click.ClickException(f"Category {cat} not found after extract")
        dst = out_dir / cat
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        n_train = len(list((dst / "train" / "good").glob("*"))) if (dst / "train" / "good").is_dir() else 0
        click.echo(f"  {cat}: {n_train} train/good images → {dst}")

    shutil.rmtree(extract_root, ignore_errors=True)
    if not keep_archive:
        shutil.rmtree(cache_dir, ignore_errors=True)

    click.echo(f"Public MVTec AD extract ready under {out_dir}")
    click.echo("Next: python3 scripts/build_bank.py --dataset mvtec --category metal_nut")


if __name__ == "__main__":
    main()
