"""Numerical conventions shared by live retrieval and the offline evaluation."""

import numpy as np


def unit_vectors(vectors: np.ndarray) -> np.ndarray:
    """Normalize in FP32. Casting vectors normalized in BF16 alone leaves a length bias."""
    values = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Expected nonzero finite embeddings for cosine similarity.")
    return values / norms


def minmax(scores: np.ndarray) -> np.ndarray:
    """Map a modality's scores to [0, 1]. Equal scores provide no ranking signal."""
    values = np.asarray(scores, dtype=np.float32)
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-9:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)
