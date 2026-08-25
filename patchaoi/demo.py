"""Phase 3: demo dashboard assets — charts, gallery, HTML pack."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from patchaoi.bank import MemoryBank
from patchaoi.backbone.dinov3 import load_vits16_wrapper
from patchaoi.constants import IMAGE_SIZE
from patchaoi.defaults import DEFAULT_CATEGORY, default_align_image
from patchaoi.infer import infer_one
from patchaoi.io import load_rgb
from patchaoi.preprocess import PreprocessConfig, preprocess_pil
from patchaoi.score import image_score
from patchaoi.segment import SegmentConfig, segment_anomaly_map, upsample_anomaly_map
from patchaoi.vis import make_triptych, save_triptych

DEFAULT_CATEGORIES = (DEFAULT_CATEGORY,)
DEFAULT_BACKBONES = ("dinov3", "efficientnet")

GALLERY_PICKS: dict[str, list[str]] = {
    "medicine": ["missing_IMG_1395.png", "marker_IMG_1391 copy.png", "good_IMG_1385.png"],
    "metal_nut": ["scratch_000.png", "bent_002.png", "good_001.png"],
    "screw": ["scratch_head_003.png", "manipulated_front_000.png", "good_003.png"],
}

ALIGN_IMAGE = str(default_align_image())


def resolve_torch_device(preferred: str = "auto") -> str:
    import torch

    if preferred == "cpu":
        return "cpu"
    if preferred in ("gpu", "auto", "mps", "cuda"):
        if preferred == "cuda" and torch.cuda.is_available():
            return "cuda"
        if preferred == "mps" and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    return "cpu"


def sync_torch_device(device: str) -> None:
    import torch

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def resolve_cpp_gpu_flag(use_gpu: bool) -> bool:
    if not use_gpu:
        return False
    import onnxruntime as ort

    return "CoreMLExecutionProvider" in ort.get_available_providers()


def _setup_matplotlib(out_dir: Path):
    mpl_dir = out_dir / ".mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _curve_csv_path(metrics_dir: Path, backbone: str, category: str) -> Path:
    slug = backbone
    prefixed = metrics_dir / f"overkill_underkill_{slug}_{category}.csv"
    if prefixed.exists():
        return prefixed
    legacy = metrics_dir / f"overkill_underkill_{category}.csv"
    if legacy.exists() and slug == "dinov3":
        return legacy
    return prefixed


def load_metrics(metrics_dir: Path, backbone: str, category: str) -> dict[str, Any] | None:
    path = metrics_dir / f"{backbone}_{category}.json"
    if not path.exists():
        return None
    return _read_json(path)


def load_compare_rows(compare_csv: Path) -> list[dict[str, Any]]:
    if not compare_csv.exists():
        return []
    with compare_csv.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_curve_records(metrics_dir: Path, backbone: str, category: str) -> list[dict[str, str]]:
    path = _curve_csv_path(metrics_dir, backbone, category)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _python_pipeline_stages(
    model,
    bank: MemoryBank,
    rgb,
    *,
    device: str,
    image_size: int = IMAGE_SIZE,
) -> dict[str, float]:
    """Time preprocess / infer / score / segment from an already-loaded RGB image."""
    import torch

    cfg = PreprocessConfig(image_size=image_size)
    threshold = float(bank.meta.threshold)
    seg_cfg = SegmentConfig(threshold=threshold, image_size=image_size)

    t0 = time.perf_counter()
    pixel_values = preprocess_pil(rgb, cfg).to(device)
    t1 = time.perf_counter()

    with torch.inference_mode():
        emb = model(pixel_values)
        sync_torch_device(device)
        emb_np = emb.detach().float().cpu().numpy()[0]
    t2 = time.perf_counter()

    amap = bank.anomaly_map(emb_np)
    _ = image_score(amap, bank.meta.score_mode)
    t3 = time.perf_counter()

    amap_up = upsample_anomaly_map(amap, size=image_size)
    _ = segment_anomaly_map(amap_up, seg_cfg)
    t4 = time.perf_counter()

    return {
        "preprocess": (t1 - t0) * 1000.0,
        "infer": (t2 - t1) * 1000.0,
        "score": (t3 - t2) * 1000.0,
        "segment": (t4 - t3) * 1000.0,
        "total": (t4 - t0) * 1000.0,
    }


def benchmark_python_pipeline(
    *,
    bank_dir: Path,
    image_path: Path,
    warmup: int = 5,
    runs: int = 30,
    local_files_only: bool = True,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Full-pipeline latency from already-loaded RGB (disk I/O excluded)."""
    device = resolve_torch_device("gpu" if use_gpu else "cpu")
    bank = MemoryBank.load_npz(bank_dir / "bank.npz")
    model = load_vits16_wrapper(
        image_size=IMAGE_SIZE,
        local_files_only=local_files_only,
        device=device,
    )
    # Load once outside the timed window — matches C++ preload + run_bgr.
    rgb = load_rgb(image_path)

    for _ in range(warmup):
        _python_pipeline_stages(model, bank, rgb, device=device)
    sync_torch_device(device)

    totals: list[float] = []
    preprocess: list[float] = []
    infer: list[float] = []
    score: list[float] = []
    segment: list[float] = []
    last_stages: dict[str, float] = {}

    for _ in range(runs):
        stages = _python_pipeline_stages(model, bank, rgb, device=device)
        last_stages = stages
        totals.append(stages["total"])
        preprocess.append(stages["preprocess"])
        infer.append(stages["infer"])
        score.append(stages["score"])
        segment.append(stages["segment"])

    arr = np.asarray(totals, dtype=np.float64)
    return {
        "runtime": "python_full_pipeline",
        "timing_window": "loaded_rgb_to_segment",
        "disk_io_excluded": True,
        "device": device,
        "gpu_enabled": device in ("cuda", "mps"),
        "image": str(image_path),
        "warmup": warmup,
        "runs": runs,
        "latency_ms_mean": float(arr.mean()),
        "latency_ms_p50": float(np.percentile(arr, 50)),
        "latency_ms_p99": float(np.percentile(arr, 99)),
        "fps_mean": float(1000.0 / arr.mean()),
        "breakdown_p50": {
            "preprocess": float(np.percentile(preprocess, 50)),
            "infer": float(np.percentile(infer, 50)),
            "score": float(np.percentile(score, 50)),
            "segment": float(np.percentile(segment, 50)),
        },
        "breakdown_last": {
            "preprocess": last_stages.get("preprocess", 0.0),
            "infer": last_stages.get("infer", 0.0),
            "score": last_stages.get("score", 0.0),
            "segment": last_stages.get("segment", 0.0),
        },
    }


def run_cpp_benchmark(
    *,
    cpp_bin: Path,
    onnx: Path,
    bank_dir: Path,
    image_path: Path,
    warmup: int = 5,
    runs: int = 30,
    use_gpu: bool = True,
) -> dict[str, Any]:
    cmd = [
        str(cpp_bin),
        "--onnx",
        str(onnx),
        "--bank",
        str(bank_dir),
        "--image",
        str(image_path),
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
    ]
    if resolve_cpp_gpu_flag(use_gpu):
        cmd.append("--gpu")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"patchaoi_benchmark failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout)


def run_cpp_infer(
    *,
    cpp_bin: Path,
    onnx: Path,
    bank_dir: Path,
    image_path: Path,
    out_dir: Path,
    json_path: Path,
    use_gpu: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(cpp_bin),
        "--onnx",
        str(onnx),
        "--bank",
        str(bank_dir),
        "--image",
        str(image_path),
        "--out",
        str(out_dir),
        "--json",
        str(json_path),
    ]
    if resolve_cpp_gpu_flag(use_gpu):
        cmd.append("--gpu")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"patchaoi_infer failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(json_path.read_text(encoding="utf-8"))


def _cpp_triptych(image: Image.Image, heatmap_path: Path, mask_path: Path) -> np.ndarray:
    heat_bgr = cv2.imread(str(heatmap_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if heat_bgr is None or mask is None:
        raise FileNotFoundError(f"Missing C++ visuals under {heatmap_path.parent}")

    size = heat_bgr.shape[0]
    original = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    mask_rgb = np.zeros_like(original)
    mask_rgb[mask > 0] = (255, 64, 64)
    masked = (
        0.55 * original.astype(np.float32) + 0.45 * mask_rgb.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    from patchaoi.vis import _label

    return np.concatenate(
        [
            _label(original, "original"),
            _label(heat_rgb, "heatmap"),
            _label(masked, "pred mask"),
        ],
        axis=1,
    )


def build_align_panel(
    *,
    image_path: Path,
    bank_dir: Path,
    cpp_bin: Path,
    onnx: Path,
    out_path: Path,
    local_files_only: bool = True,
    use_gpu: bool = True,
) -> dict[str, Any]:
    device = resolve_torch_device("gpu" if use_gpu else "cpu")
    bank = MemoryBank.load_npz(bank_dir / "bank.npz")
    model = load_vits16_wrapper(
        image_size=IMAGE_SIZE,
        local_files_only=local_files_only,
        device=device,
    )
    rgb = load_rgb(image_path)
    py_result = infer_one(model, bank, rgb, image_size=IMAGE_SIZE)

    py_panel = make_triptych(
        rgb,
        py_result.anomaly_map_up,
        py_result.mask,
        title=image_path.name,
        score=py_result.image_score,
        threshold=py_result.threshold,
        is_ng=py_result.is_ng,
        image_size=IMAGE_SIZE,
        regions=py_result.regions,
    )

    cpp_dir = out_path.parent / "_cpp_tmp"
    cpp_json = cpp_dir / "result.json"
    if cpp_dir.exists():
        shutil.rmtree(cpp_dir)
    cpp_result = run_cpp_infer(
        cpp_bin=cpp_bin,
        onnx=onnx,
        bank_dir=bank_dir,
        image_path=image_path,
        out_dir=cpp_dir,
        json_path=cpp_json,
        use_gpu=use_gpu,
    )
    cpp_panel = _cpp_triptych(rgb, cpp_dir / "heatmap.png", cpp_dir / "mask.png")

    gap = np.full((8, py_panel.shape[1], 3), 240, dtype=np.uint8)
    label_h = 28
    py_labeled = py_panel.copy()
    cpp_labeled = cpp_panel.copy()
    cv2.rectangle(py_labeled, (0, 0), (py_labeled.shape[1], label_h), (32, 64, 128), thickness=-1)
    cv2.putText(
        py_labeled,
        f"Python  score={py_result.image_score:.4f}  {'NG' if py_result.is_ng else 'OK'}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(cpp_labeled, (0, 0), (cpp_labeled.shape[1], label_h), (128, 64, 32), thickness=-1)
    cv2.putText(
        cpp_labeled,
        f"C++ ORT  score={cpp_result['score']:.4f}  {'NG' if cpp_result['is_ng'] else 'OK'}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    canvas = np.concatenate([py_labeled, gap, cpp_labeled], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)
    shutil.rmtree(cpp_dir, ignore_errors=True)

    score_diff = abs(py_result.image_score - float(cpp_result["score"]))
    return {
        "image": str(image_path),
        "python_device": device,
        "cpp_gpu_enabled": resolve_cpp_gpu_flag(use_gpu),
        "python_score": py_result.image_score,
        "cpp_score": float(cpp_result["score"]),
        "score_diff": score_diff,
        "ng_match": py_result.is_ng == bool(cpp_result["is_ng"]),
        "panel": str(out_path),
    }


def _gallery_picks(src_dir: Path, category: str) -> list[str]:
    named = [name for name in GALLERY_PICKS.get(category, []) if (src_dir / name).is_file()]
    if named:
        return named
    files = sorted(
        path.name
        for path in src_dir.glob("*.png")
        if path.name != "vis_report.json"
    )
    defect = [name for name in files if not name.startswith("good_")]
    good = [name for name in files if name.startswith("good_")]
    return (defect[:2] + good[:1]) or files[:3]


def copy_gallery(
    vis_root: Path,
    out_dir: Path,
    categories: tuple[str, ...] = DEFAULT_CATEGORIES,
) -> list[dict[str, str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, str]] = []
    for category in categories:
        src_dir = vis_root / category
        picks = _gallery_picks(src_dir, category)
        for name in picks:
            src = src_dir / name
            if not src.exists():
                continue
            dst = out_dir / f"{category}_{name}"
            shutil.copy2(src, dst)
            entries.append(
                {
                    "category": category,
                    "name": name,
                    "src": str(src),
                    "asset": f"assets/gallery/{dst.name}",
                }
            )
    return entries


def plot_auroc_bars(rows: list[dict[str, Any]], out_path: Path) -> None:
    plt = _setup_matplotlib(out_path.parent)
    categories = sorted({r["category"] for r in rows})
    backbones = [b for b in DEFAULT_BACKBONES if any(r.get("backbone") == b for r in rows)]
    if not backbones:
        backbones = list(DEFAULT_BACKBONES)
    metrics = ["image_auroc", "pixel_auroc", "pro"]
    titles = ["Image AUROC", "Pixel AUROC", "PRO"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = np.arange(len(categories))
    width = 0.35

    for ax, metric, title in zip(axes, metrics, titles):
        for i, backbone in enumerate(backbones):
            vals = []
            for cat in categories:
                match = next(
                    (r for r in rows if r["category"] == cat and r["backbone"] == backbone),
                    None,
                )
                vals.append(float(match[metric]) if match else 0.0)
            offset = (i - 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=backbone)
            for bar, val in zip(bars, vals):
                if val > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01,
                        f"{val:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
        ax.set_xticks(x, categories)
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("DINOv3 vs EfficientNet — MVTec metrics", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_overkill_underkill(
    records: list[dict[str, str]],
    *,
    category: str,
    bank_threshold: float,
    out_path: Path,
) -> None:
    if not records:
        return
    plt = _setup_matplotlib(out_path.parent)
    thresholds = np.asarray([float(r["threshold"]) for r in records], dtype=np.float64)
    fpr = np.asarray([float(r["fpr_overkill"]) for r in records], dtype=np.float64)
    fnr = np.asarray([float(r["fnr_underkill"]) for r in records], dtype=np.float64)
    tpr = np.asarray([float(r["tpr"]) for r in records], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label="TPR")
    axes[0].plot(fpr, 1.0 - fnr, label="1-FNR")
    axes[0].set_xlabel("FPR (Overkill)")
    axes[0].set_ylabel("Rate")
    axes[0].set_title(f"{category} — detection vs FPR")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(thresholds, fpr, label="FPR (Overkill)")
    axes[1].plot(thresholds, fnr, label="FNR (Underkill)")
    axes[1].axvline(bank_threshold, color="gray", ls="--", lw=0.8, label="bank thr")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("Rate")
    axes[1].set_title(f"{category} — Overkill / Underkill")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_latency_overview(
    *,
    python_full: dict[str, Any] | None,
    cpp_full: dict[str, Any] | None,
    out_path: Path,
) -> None:
    """Fair side-by-side: full pipeline only (no Phase-1D CPU backbone bar)."""
    plt = _setup_matplotlib(out_path.parent)
    labels: list[str] = []
    p50: list[float] = []
    p99: list[float] = []
    colors: list[str] = []

    if python_full:
        py_dev = python_full.get("device", "cpu")
        labels.append(f"Python\n({py_dev})")
        p50.append(float(python_full["latency_ms_p50"]))
        p99.append(float(python_full["latency_ms_p99"]))
        colors.append("#72B7B2")
    if cpp_full:
        provider = cpp_full.get("execution_provider", "CPUExecutionProvider")
        short = "CoreML" if "CoreML" in str(provider) else "CPU"
        labels.append(f"C++ ORT\n({short})")
        p50.append(float(cpp_full["latency_ms_p50"]))
        p99.append(float(cpp_full["latency_ms_p99"]))
        colors.append("#F58518")

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars50 = ax.bar(x - width / 2, p50, width, label="P50", color=colors, alpha=0.9)
    bars99 = ax.bar(x + width / 2, p99, width, label="P99", color=colors, alpha=0.45, hatch="//")
    for bar, val in zip(bars50, p50):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar, val in zip(bars99, p99):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#555555",
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Full-pipeline latency (disk I/O excluded) — P50 / P99")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_stage_breakdown(
    *,
    python_full: dict[str, Any] | None,
    cpp_full: dict[str, Any] | None,
    out_path: Path,
) -> None:
    """Grouped bars: preprocess / infer / score / segment for Python vs C++."""
    plt = _setup_matplotlib(out_path.parent)
    stages = ["preprocess", "infer", "score", "segment"]
    py_bd = (python_full or {}).get("breakdown_p50") or (python_full or {}).get("breakdown_last") or {}
    cpp_bd = (cpp_full or {}).get("breakdown_p50") or (cpp_full or {}).get("breakdown_last") or {}
    if not py_bd and not cpp_bd:
        return

    py_vals = [float(py_bd.get(s, 0.0)) for s in stages]
    cpp_vals = [float(cpp_bd.get(s, 0.0)) for s in stages]
    x = np.arange(len(stages))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    py_label = f"Python ({(python_full or {}).get('device', '?')})"
    cpp_ep = (cpp_full or {}).get("execution_provider", "CPU")
    cpp_short = "CoreML" if "CoreML" in str(cpp_ep) else "CPU"
    cpp_label = f"C++ ({cpp_short})"

    bars_py = ax.bar(x - width / 2, py_vals, width, label=py_label, color="#72B7B2")
    bars_cpp = ax.bar(x + width / 2, cpp_vals, width, label=cpp_label, color="#F58518")

    ymax = max(py_vals + cpp_vals + [1.0])
    for bars in (bars_py, bars_cpp):
        for bar in bars:
            h = bar.get_height()
            if h <= 0:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + ymax * 0.02,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x, stages)
    ax.set_ylabel("Latency P50 (ms)")
    ax.set_title("Stage breakdown — same timing window (loaded image → segment)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cpp_breakdown(breakdown: dict[str, float], out_path: Path) -> None:
    plt = _setup_matplotlib(out_path.parent)
    stages = ["preprocess", "infer", "score", "segment"]
    vals = [float(breakdown.get(k, 0.0)) for k in stages]
    colors = ["#4C78A8", "#72B7B2", "#E45756", "#54A24B"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(stages, vals, color=colors)
    total = sum(vals)
    for bar, val in zip(bars, vals):
        pct = 100.0 * val / total if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(total * 0.01, 1.0),
            f"{val:.0f} ms\n({pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"C++ pipeline breakdown (total ≈ {total:.0f} ms)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_ms(value: Any) -> str:
    if value is None or value == "":
        return "—"
    return f"{float(value):.1f} ms"


def render_html(manifest: dict[str, Any]) -> str:
    rows = manifest.get("compare_rows", [])
    align = manifest.get("align", {})
    python_full = manifest.get("latency", {}).get("python_full", {}) or {}
    cpp_full = manifest.get("latency", {}).get("cpp_full", {}) or {}
    gallery = manifest.get("gallery", [])
    charts = manifest.get("charts", {})
    py_device = python_full.get("device", "cpu")
    cpp_provider = cpp_full.get("execution_provider", "CPUExecutionProvider")
    py_bd = python_full.get("breakdown_p50") or python_full.get("breakdown_last") or {}
    cpp_bd = cpp_full.get("breakdown_p50") or cpp_full.get("breakdown_last") or {}
    stage_chart = charts.get("stage_breakdown") or charts.get("cpp_breakdown") or ""

    ng_match = bool(align.get("ng_match"))
    ng_class = "pass" if ng_match else ""
    ng_text = "是" if ng_match else "否"

    def metric_rows_html() -> str:
        lines = []
        for r in rows:
            lines.append(
                "<tr>"
                f"<td>{r['backbone']}</td>"
                f"<td>{r['category']}</td>"
                f"<td>{float(r['image_auroc']):.3f}</td>"
                f"<td>{float(r['pixel_auroc']):.3f}</td>"
                f"<td>{float(r['pro']):.3f}</td>"
                f"<td>{float(r['fpr_overkill']):.3f}</td>"
                f"<td>{float(r['fnr_underkill']):.3f}</td>"
                "</tr>"
            )
        return "\n".join(lines)

    def gallery_html() -> str:
        blocks = []
        for item in gallery:
            blocks.append(
                f'<figure><img src="{item["asset"]}" alt="{item["name"]}"/>'
                f'<figcaption>{item["category"]} — {item["name"]}</figcaption></figure>'
            )
        return "\n".join(blocks)

    def curves_html() -> str:
        parts: list[str] = []
        for cat in manifest.get("categories", []):
            src = charts.get(f"curves_{cat}", "")
            if src:
                parts.append(f'<img src="{src}" alt="{cat} curves" style="margin-top:1rem"/>')
        return "\n".join(parts) or "<p>No curve charts.</p>"

    def stage_rows_html() -> str:
        lines = []
        for s in ("preprocess", "infer", "score", "segment"):
            pv = float(py_bd.get(s, 0) or 0)
            cv = float(cpp_bd.get(s, 0) or 0)
            lines.append(f"<tr><td>{s}</td><td>{pv:.2f}</td><td>{cv:.2f}</td></tr>")
        return "\n".join(lines)

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>PatchAOI Demo Dashboard</title>
  <style>
    :root {{
      --bg: #f6f7fb;
      --card: #ffffff;
      --text: #1f2937;
      --muted: #6b7280;
      --accent: #2563eb;
      --border: #e5e7eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    header {{
      background: linear-gradient(135deg, #1e3a8a, #2563eb);
      color: white;
      padding: 2rem 1.5rem;
    }}
    header h1 {{ margin: 0 0 0.5rem; font-size: 1.75rem; }}
    header p {{ margin: 0; opacity: 0.9; max-width: 60rem; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 1.5rem; }}
    section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      margin-bottom: 1.25rem;
    }}
    h2 {{ margin-top: 0; font-size: 1.15rem; }}
    .note {{
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-radius: 8px;
      padding: 0.75rem 1rem;
      color: #1e3a8a;
      font-size: 0.92rem;
      margin-bottom: 1rem;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 0.75rem;
    }}
    .stat {{
      background: #f9fafb;
      border-radius: 8px;
      padding: 0.75rem;
      border: 1px solid var(--border);
    }}
    .stat .label {{ color: var(--muted); font-size: 0.85rem; }}
    .stat .value {{ font-size: 1.35rem; font-weight: 700; }}
    img {{ max-width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
    th, td {{ border-bottom: 1px solid var(--border); padding: 0.5rem; text-align: left; }}
    th {{ background: #f9fafb; }}
    .gallery {{ display: grid; grid-template-columns: 1fr; gap: 1rem; }}
    figure {{ margin: 0; }}
    figcaption {{ color: var(--muted); font-size: 0.85rem; margin-top: 0.35rem; }}
    .pass {{ color: #059669; font-weight: 600; }}
    footer {{ text-align: center; color: var(--muted); font-size: 0.85rem; padding: 1rem; }}
  </style>
</head>
<body>
  <header>
    <h1>PatchAOI — Few-shot AOI</h1>
    <p>少量良品建庫，對陌生同類物件輸出 OK/NG、heatmap 與 mask。下方含 latency 與 Python / C++ 對齊。</p>
  </header>
  <main>
    <section>
      <h2>計時契約</h2>
      <div class="note">
        <strong>起跑點對齊：</strong>Python 與 C++ 皆在「影像已在記憶體」後開始計時；
        模型／ORT session／bank 載入與 disk read 皆排除。
        Python 走 PyTorch ({py_device})；C++ 走 ONNX Runtime ({cpp_provider})。
        此圖比較的是<strong>部署路徑 latency</strong>，不是「同 kernel 下誰比較快」。
      </div>
      <div class="stats">
        <div class="stat"><div class="label">Python device</div><div class="value">{py_device}</div></div>
        <div class="stat"><div class="label">C++ ORT provider</div><div class="value" style="font-size:1rem">{cpp_provider}</div></div>
        <div class="stat"><div class="label">Python 全管線 P50</div><div class="value">{_fmt_ms(python_full.get('latency_ms_p50'))}</div></div>
        <div class="stat"><div class="label">C++ 全管線 P50</div><div class="value">{_fmt_ms(cpp_full.get('latency_ms_p50'))}</div></div>
        <div class="stat"><div class="label">Py vs C++ score diff</div><div class="value">{float(align.get('score_diff', 0) or 0):.4f}</div></div>
        <div class="stat"><div class="label">OK/NG 一致</div><div class="value {ng_class}">{ng_text}</div></div>
      </div>
    </section>

    <section>
      <h2>全管線 Latency（公平對照）</h2>
      <img src="{charts.get('latency_overview', '')}" alt="latency overview"/>
    </section>

    <section>
      <h2>分項 Breakdown（同一窗口）</h2>
      <img src="{stage_chart}" alt="stage breakdown"/>
      <table>
        <thead><tr><th>Stage</th><th>Python P50 (ms)</th><th>C++ P50 (ms)</th></tr></thead>
        <tbody>{stage_rows_html()}</tbody>
      </table>
    </section>

    <section>
      <h2>AUROC / PRO 對照</h2>
      <img src="{charts.get('auroc_bars', '')}" alt="AUROC bars"/>
      <table>
        <thead><tr><th>Backbone</th><th>Category</th><th>Img AUROC</th><th>Pix AUROC</th><th>PRO</th><th>FPR</th><th>FNR</th></tr></thead>
        <tbody>{metric_rows_html()}</tbody>
      </table>
    </section>

    <section>
      <h2>Overkill / Underkill 曲線</h2>
      {curves_html()}
    </section>

    <section>
      <h2>Python vs C++ 對齊</h2>
      <p>對照圖：<code>{align.get('image', '')}</code> — Python score={float(align.get('python_score', 0) or 0):.4f}，C++ score={float(align.get('cpp_score', 0) or 0):.4f}</p>
      <img src="{charts.get('align_panel', '')}" alt="python vs cpp"/>
    </section>

    <section>
      <h2>Heatmap Gallery</h2>
      <div class="gallery">{gallery_html()}</div>
    </section>
  </main>
  <footer>Generated {manifest.get('timestamp', '')} — PatchAOI Phase 3 (fair timing)</footer>
</body>
</html>
"""


def create_demo_zip(out_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    skip_names = {zip_path.name, ".mpl", "_cpp_tmp"}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(out_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.name in skip_names or any(p.startswith(".") for p in path.relative_to(out_dir).parts):
                continue
            arcname = path.relative_to(out_dir)
            zf.write(path, arcname)


def build_demo_pack(
    *,
    out_dir: Path,
    metrics_dir: Path,
    compare_csv: Path,
    fps_json: Path,
    align_report: Path,
    benchmark_json: Path,
    vis_root: Path,
    onnx: Path,
    bank_dir: Path,
    cpp_bin: Path,
    cpp_benchmark_bin: Path,
    align_image: Path,
    categories: tuple[str, ...] = DEFAULT_CATEGORIES,
    enable_cpp_benchmark: bool = True,
    enable_align_panel: bool = True,
    local_files_only: bool = True,
    use_gpu: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = out_dir / "assets" / "charts"
    gallery_dir = out_dir / "assets" / "gallery"
    charts_dir.mkdir(parents=True, exist_ok=True)

    compare_rows = load_compare_rows(compare_csv)
    if not compare_rows:
        for cat in categories:
            for backbone in DEFAULT_BACKBONES:
                m = load_metrics(metrics_dir, backbone, cat)
                if m is None:
                    continue
                compare_rows.append(
                    {
                        "category": cat,
                        "backbone": backbone,
                        "image_auroc": m["image_auroc"],
                        "pixel_auroc": m["pixel_auroc"],
                        "pro": m["pro"],
                        "fpr_overkill": m["operating_point"]["fpr_overkill"],
                        "fnr_underkill": m["operating_point"]["fnr_underkill"],
                    }
                )

    auroc_path = charts_dir / "auroc_bars.png"
    plot_auroc_bars(compare_rows, auroc_path)

    curve_chart_paths: dict[str, str] = {}
    for cat in categories:
        records = load_curve_records(metrics_dir, "dinov3", cat)
        m = load_metrics(metrics_dir, "dinov3", cat)
        thr = float(m["threshold"]) if m else 0.0
        curve_path = charts_dir / f"curves_{cat}.png"
        plot_overkill_underkill(records, category=cat, bank_threshold=thr, out_path=curve_path)
        curve_chart_paths[cat] = f"assets/charts/{curve_path.name}"

    fps_data = _read_json(fps_json) or {}
    # Phase-1D CPU backbone-only numbers are intentionally NOT mixed into the
    # fair full-pipeline latency chart.

    python_full = benchmark_python_pipeline(
        bank_dir=bank_dir,
        image_path=align_image,
        local_files_only=local_files_only,
        use_gpu=use_gpu,
    )
    (out_dir / "python_full_benchmark.json").write_text(
        json.dumps(python_full, indent=2) + "\n",
        encoding="utf-8",
    )

    cpp_full = _read_json(benchmark_json)
    if enable_cpp_benchmark and cpp_benchmark_bin.exists():
        cpp_full = run_cpp_benchmark(
            cpp_bin=cpp_benchmark_bin,
            onnx=onnx,
            bank_dir=bank_dir,
            image_path=align_image,
            use_gpu=use_gpu,
        )
        (out_dir / "cpp_benchmark.json").write_text(
            json.dumps(cpp_full, indent=2) + "\n",
            encoding="utf-8",
        )

    latency_overview_path = charts_dir / "latency_overview.png"
    plot_latency_overview(
        python_full=python_full,
        cpp_full=cpp_full,
        out_path=latency_overview_path,
    )

    stage_path = charts_dir / "stage_breakdown.png"
    plot_stage_breakdown(
        python_full=python_full,
        cpp_full=cpp_full,
        out_path=stage_path,
    )

    cpp_bd = (cpp_full or {}).get("breakdown_p50") or (cpp_full or {}).get("breakdown_last") or {}
    breakdown_path = charts_dir / "cpp_breakdown.png"
    if cpp_bd:
        plot_cpp_breakdown(cpp_bd, breakdown_path)

    align_info: dict[str, Any] = _read_json(align_report) or {}
    align_panel_path = charts_dir / "align_panel.png"
    if enable_align_panel and cpp_bin.exists():
        align_info = build_align_panel(
            image_path=align_image,
            bank_dir=bank_dir,
            cpp_bin=cpp_bin,
            onnx=onnx,
            out_path=align_panel_path,
            local_files_only=local_files_only,
            use_gpu=use_gpu,
        )
    elif align_panel_path.exists():
        align_info.setdefault("panel", str(align_panel_path))

    gallery = copy_gallery(vis_root, gallery_dir, categories)

    manifest: dict[str, Any] = {
        "phase": "3",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu_mode": {
            "enabled": use_gpu,
            "python_device": python_full.get("device"),
            "cpp_execution_provider": (cpp_full or {}).get("execution_provider"),
            "cpp_gpu_enabled": (cpp_full or {}).get("gpu_enabled"),
        },
        "categories": list(categories),
        "compare_rows": compare_rows,
        "latency": {
            "timing_window": "loaded_image_to_segment",
            "disk_io_excluded": True,
            "python_full": python_full,
            "cpp_full": cpp_full,
            "phase1d_backbone_cpu_reference": next(
                (r for r in fps_data.get("results", []) if r.get("backbone") == "dinov3"),
                None,
            ),
        },
        "align": align_info,
        "gallery": gallery,
        "charts": {
            "auroc_bars": "assets/charts/auroc_bars.png",
            **{f"curves_{cat}": path for cat, path in curve_chart_paths.items()},
            "latency_overview": "assets/charts/latency_overview.png",
            "stage_breakdown": "assets/charts/stage_breakdown.png",
            "cpp_breakdown": "assets/charts/cpp_breakdown.png" if cpp_bd else "",
            "align_panel": "assets/charts/align_panel.png",
        },
    }

    manifest_path = out_dir / "demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    html = render_html(manifest)
    (out_dir / "index.html").write_text(html, encoding="utf-8")

    zip_path = out_dir / "demo_pack.zip"
    create_demo_zip(out_dir, zip_path)
    manifest["demo_pack"] = str(zip_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return manifest
