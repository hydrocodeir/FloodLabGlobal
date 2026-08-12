"""Pure numerical routines used by the dashboard.

Keeping these functions independent from Streamlit and Earth Engine makes the
scientific calculations testable without credentials or network access.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

FACTOR_KEYS = ("hand", "river_distance", "slope", "rainfall_p95", "lulc", "ndvi")
FACTOR_LABELS = {
    "hand": "Height above nearest drainage (HAND)",
    "river_distance": "Distance to drainage network",
    "slope": "Terrain slope",
    "rainfall_p95": "Extreme daily rainfall (P95)",
    "lulc": "Land use / land cover",
    "ndvi": "Vegetation cover (NDVI)",
}


@dataclass(frozen=True)
class AHPResult:
    weights: np.ndarray
    lambda_max: float
    consistency_index: float
    consistency_ratio: float


def build_reciprocal_matrix(upper_values: Sequence[float], n: int) -> np.ndarray:
    """Build an AHP reciprocal matrix from its upper triangle, row-wise."""
    expected = n * (n - 1) // 2
    if len(upper_values) != expected:
        raise ValueError(f"Expected {expected} judgments, received {len(upper_values)}")
    matrix = np.ones((n, n), dtype=float)
    cursor = 0
    for row in range(n):
        for col in range(row + 1, n):
            value = float(upper_values[cursor])
            if not np.isfinite(value) or value <= 0:
                raise ValueError("AHP judgments must be positive finite numbers")
            matrix[row, col] = value
            matrix[col, row] = 1.0 / value
            cursor += 1
    return matrix


def ahp_eigenvector(matrix: Sequence[Sequence[float]]) -> AHPResult:
    """Calculate Saaty's principal-eigenvector weights and consistency ratio."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError("AHP matrix must be square with at least two criteria")
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError("AHP matrix entries must be positive and finite")
    if not np.allclose(np.diag(arr), 1.0) or not np.allclose(arr * arr.T, 1.0, atol=1e-6):
        raise ValueError("AHP matrix must have a unit diagonal and reciprocal entries")

    eigenvalues, eigenvectors = np.linalg.eig(arr)
    principal_index = int(np.argmax(eigenvalues.real))
    lambda_max = float(eigenvalues[principal_index].real)
    vector = np.abs(eigenvectors[:, principal_index].real)
    weights = vector / vector.sum()
    n = arr.shape[0]
    consistency_index = (lambda_max - n) / (n - 1)
    random_index = {
        2: 0.0,
        3: 0.58,
        4: 0.90,
        5: 1.12,
        6: 1.24,
        7: 1.32,
        8: 1.41,
        9: 1.45,
        10: 1.49,
    }.get(n)
    if random_index is None:
        raise ValueError("Consistency ratio is supported for 2 to 10 criteria")
    consistency_ratio = 0.0 if random_index == 0 else consistency_index / random_index
    return AHPResult(weights, lambda_max, consistency_index, consistency_ratio)


def otsu_threshold(histogram: Sequence[float], bucket_means: Sequence[float]) -> float:
    """Return the Otsu threshold that maximizes between-class variance."""
    counts = np.asarray(histogram, dtype=float)
    means = np.asarray(bucket_means, dtype=float)
    if counts.ndim != 1 or means.ndim != 1 or counts.size != means.size or counts.size < 2:
        raise ValueError("Histogram counts and bucket means must be equal-length vectors")
    if np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError("Histogram must contain observations")

    cumulative_count = np.cumsum(counts)
    cumulative_sum = np.cumsum(counts * means)
    total_count = cumulative_count[-1]
    total_sum = cumulative_sum[-1]
    weight_background = cumulative_count[:-1]
    weight_foreground = total_count - weight_background
    valid = (weight_background > 0) & (weight_foreground > 0)
    between = np.full(counts.size - 1, -np.inf)
    mean_background = cumulative_sum[:-1][valid] / weight_background[valid]
    mean_foreground = (total_sum - cumulative_sum[:-1][valid]) / weight_foreground[valid]
    between[valid] = (
        weight_background[valid]
        * weight_foreground[valid]
        * np.square(mean_background - mean_foreground)
    )
    return float(means[int(np.argmax(between))])


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(float(value), upper))


def bootstrap_auc_ci(
    observed: Iterable[int],
    predicted: Iterable[float],
    iterations: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile 95% bootstrap CI for ROC-AUC, stratified by validity."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(list(observed), dtype=int)
    score = np.asarray(list(predicted), dtype=float)
    if y.size != score.size or y.size < 4 or np.unique(y).size != 2:
        raise ValueError("Validation requires at least four samples from both classes")
    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    while len(aucs) < iterations:
        idx = rng.integers(0, y.size, y.size)
        if np.unique(y[idx]).size == 2:
            aucs.append(float(roc_auc_score(y[idx], score[idx])))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))
