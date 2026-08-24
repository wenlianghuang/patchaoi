"""Coreset sampling (k-center greedy) for Memory Bank compression."""

from __future__ import annotations

import numpy as np


def _l2_normalize(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norms, 1e-8, None)


def coreset_sampling(
    features: np.ndarray,
    n_samples: int,
    *,
    seed: int = 42,
    already_normalized: bool = False,
) -> np.ndarray:
    """K-center greedy coreset on L2-normalized patch features.

    Uses cosine distance proxy ``1 - dot(a, b)`` for unit vectors.
    Returns indices into ``features`` of length ``min(n_samples, N)``.
    """
    if features.ndim != 2:
        raise ValueError(f"features must be (N, C), got {features.shape}")

    n_total = features.shape[0]
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if n_samples >= n_total:
        return np.arange(n_total, dtype=np.int64)

    vectors = features.astype(np.float32, copy=False)
    if not already_normalized:
        vectors = _l2_normalize(vectors)

    rng = np.random.default_rng(seed)
    selected: list[int] = [int(rng.integers(n_total))]
    min_dist = np.full(n_total, np.inf, dtype=np.float32)

    for _ in range(n_samples - 1):
        last = vectors[selected[-1]]
        dist = 1.0 - vectors @ last
        np.minimum(min_dist, dist, out=min_dist)
        min_dist[selected] = -1.0
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)

    return np.asarray(selected, dtype=np.int64)
