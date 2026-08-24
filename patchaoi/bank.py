"""Memory bank: Mac (.npz) + iPad/C++ pack (vectors.bin + meta.json)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .constants import IMAGE_SIZE, MODEL_ID, MODEL_KEY, PATCH_SIZE


@dataclass
class BankMeta:
    """Metadata shared by .npz and C++ pack."""

    model_key: str = MODEL_KEY
    model_id: str = MODEL_ID
    image_size: int = IMAGE_SIZE
    patch_size: int = PATCH_SIZE
    grid_h: int = IMAGE_SIZE // PATCH_SIZE
    grid_w: int = IMAGE_SIZE // PATCH_SIZE
    embed_dim: int = 384
    n_patches: int = 0
    n_source_images: int = 0
    max_patches: int = 10000
    score_mode: str = "max"
    threshold: float = 0.35
    vectors_dtype: str = "float32"
    vectors_endian: str = "little"
    vectors_layout: str = "N_C_row_major"
    notes: dict[str, Any] = field(default_factory=dict)

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


class MemoryBank:
    """L2-normalized good-sample patch embeddings (N, C)."""

    def __init__(self, vectors: np.ndarray, meta: BankMeta) -> None:
        if vectors.ndim != 2:
            raise ValueError("vectors must be (N, C)")
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.meta = meta
        if self.meta.n_patches != self.vectors.shape[0]:
            self.meta.n_patches = int(self.vectors.shape[0])
        if self.meta.embed_dim != self.vectors.shape[1]:
            self.meta.embed_dim = int(self.vectors.shape[1])

    @classmethod
    def from_embeddings(
        cls,
        embeddings: np.ndarray,
        *,
        meta: BankMeta | None = None,
        max_patches: int = 10000,
        seed: int = 0,
        n_source_images: int = 0,
        threshold: float = 0.35,
        score_mode: str = "max",
    ) -> "MemoryBank":
        """Flatten (N, H, W, C) patch maps and optionally subsample."""
        if embeddings.ndim != 4:
            raise ValueError("embeddings must be (N, H, W, C)")
        n, h, w, c = embeddings.shape
        flat = embeddings.reshape(-1, c).astype(np.float32, copy=False)

        if max_patches > 0 and flat.shape[0] > max_patches:
            rng = np.random.default_rng(seed)
            idx = rng.choice(flat.shape[0], size=max_patches, replace=False)
            flat = flat[idx]

        norms = np.linalg.norm(flat, axis=1, keepdims=True)
        flat = flat / np.clip(norms, 1e-8, None)

        base = meta or BankMeta()
        base.grid_h = int(h)
        base.grid_w = int(w)
        base.embed_dim = int(c)
        base.n_patches = int(flat.shape[0])
        base.n_source_images = int(n_source_images or n)
        base.max_patches = int(max_patches)
        base.threshold = float(threshold)
        base.score_mode = str(score_mode)
        return cls(flat, base)

    def save_npz(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in self.meta.to_jsonable().items() if k != "notes"}
        payload["notes_json"] = json.dumps(self.meta.notes, ensure_ascii=False)
        np.savez_compressed(path, vectors=self.vectors, **payload)

    @classmethod
    def load_npz(cls, path: Path) -> "MemoryBank":
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        keys = set(data.files)
        notes: dict[str, Any] = {}
        if "notes_json" in keys:
            notes = json.loads(str(data["notes_json"]))
        meta = BankMeta(
            model_key=str(data["model_key"]) if "model_key" in keys else MODEL_KEY,
            model_id=str(data["model_id"]) if "model_id" in keys else MODEL_ID,
            image_size=int(data["image_size"]) if "image_size" in keys else IMAGE_SIZE,
            patch_size=int(data["patch_size"]) if "patch_size" in keys else PATCH_SIZE,
            grid_h=int(data["grid_h"]),
            grid_w=int(data["grid_w"]),
            embed_dim=int(data["embed_dim"]),
            n_patches=int(data["n_patches"]),
            n_source_images=int(data["n_source_images"]),
            max_patches=int(data["max_patches"]),
            score_mode=str(data["score_mode"]) if "score_mode" in keys else "max",
            threshold=float(data["threshold"]) if "threshold" in keys else 0.35,
            vectors_dtype=str(data["vectors_dtype"]) if "vectors_dtype" in keys else "float32",
            vectors_endian=str(data["vectors_endian"]) if "vectors_endian" in keys else "little",
            vectors_layout=str(data["vectors_layout"]) if "vectors_layout" in keys else "N_C_row_major",
            notes=notes,
        )
        return cls(data["vectors"], meta)

    def save_ipad_pack(self, out_dir: Path) -> dict[str, Path]:
        """Write C++/iPad-friendly pack: meta.json + vectors.bin (float32 LE)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        bin_path = out_dir / "vectors.bin"
        meta_path = out_dir / "meta.json"

        vectors = np.ascontiguousarray(self.vectors, dtype="<f4")
        bin_path.write_bytes(vectors.tobytes(order="C"))

        meta = self.meta.to_jsonable()
        meta["vectors_file"] = bin_path.name
        meta["vectors_nbytes"] = int(vectors.nbytes)
        meta["vectors_shape"] = [int(vectors.shape[0]), int(vectors.shape[1])]
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"meta": meta_path, "vectors": bin_path}

    @classmethod
    def load_ipad_pack(cls, pack_dir: Path) -> "MemoryBank":
        pack_dir = Path(pack_dir)
        meta_path = pack_dir / "meta.json"
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
        bin_name = meta_raw.get("vectors_file", "vectors.bin")
        bin_path = pack_dir / bin_name
        n_patches = int(meta_raw["n_patches"])
        embed_dim = int(meta_raw["embed_dim"])
        raw = np.frombuffer(bin_path.read_bytes(), dtype="<f4")
        if raw.size != n_patches * embed_dim:
            raise ValueError(
                f"vectors.bin size mismatch: got {raw.size}, expected {n_patches * embed_dim}"
            )
        vectors = np.ascontiguousarray(raw.reshape(n_patches, embed_dim), dtype=np.float32)
        notes = meta_raw.get("notes") or {}
        meta = BankMeta(
            model_key=str(meta_raw.get("model_key", MODEL_KEY)),
            model_id=str(meta_raw.get("model_id", MODEL_ID)),
            image_size=int(meta_raw.get("image_size", IMAGE_SIZE)),
            patch_size=int(meta_raw.get("patch_size", PATCH_SIZE)),
            grid_h=int(meta_raw["grid_h"]),
            grid_w=int(meta_raw["grid_w"]),
            embed_dim=embed_dim,
            n_patches=n_patches,
            n_source_images=int(meta_raw.get("n_source_images", 0)),
            max_patches=int(meta_raw.get("max_patches", 0)),
            score_mode=str(meta_raw.get("score_mode", "max")),
            threshold=float(meta_raw.get("threshold", 0.35)),
            vectors_dtype=str(meta_raw.get("vectors_dtype", "float32")),
            vectors_endian=str(meta_raw.get("vectors_endian", "little")),
            vectors_layout=str(meta_raw.get("vectors_layout", "N_C_row_major")),
            notes=notes if isinstance(notes, dict) else {},
        )
        return cls(vectors, meta)

    def anomaly_map(self, embeddings: np.ndarray, chunk: int = 4096) -> np.ndarray:
        """Per-patch anomaly = 1 - max cosine similarity to bank.

        embeddings: (H, W, C) or (1, H, W, C)
        """
        if embeddings.ndim == 4:
            if embeddings.shape[0] != 1:
                raise ValueError("Pass a single image embedding map")
            embeddings = embeddings[0]
        if embeddings.ndim != 3:
            raise ValueError("embeddings must be (H, W, C)")

        h, w, c = embeddings.shape
        if c != self.vectors.shape[1]:
            raise ValueError(
                f"Embed dim mismatch: query {c} vs bank {self.vectors.shape[1]}"
            )

        query = embeddings.reshape(-1, c).astype(np.float32, copy=False)
        qn = np.linalg.norm(query, axis=1, keepdims=True)
        query = query / np.clip(qn, 1e-8, None)

        bank = self.vectors
        max_sim = np.empty(query.shape[0], dtype=np.float32)
        for start in range(0, query.shape[0], chunk):
            q = query[start : start + chunk]
            sims = q @ bank.T
            max_sim[start : start + chunk] = sims.max(axis=1)
        return (1.0 - max_sim).reshape(h, w)
