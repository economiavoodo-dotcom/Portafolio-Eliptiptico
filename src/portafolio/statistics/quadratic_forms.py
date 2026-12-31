"""Quadratic forms for vector observations and elliptical simulation."""
from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import skew, kurtosis


def quadratic_form(observations: ArrayLike, matrix: ArrayLike, center: ArrayLike | None = None):
    """Compute (x-c)' A (x-c) row-wise; A must be symmetric PSD."""
    x = np.asarray(observations, dtype=float)
    scalar = x.ndim == 1
    if scalar: x = x[None, :]
    a = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or a.shape != (x.shape[1], x.shape[1]):
        raise ValueError("Dimensiones incompatibles o datos no finitos")
    if not np.isfinite(a).all() or not np.allclose(a, a.T, atol=1e-10):
        raise ValueError("matrix debe ser simétrica y finita")
    if np.linalg.eigvalsh((a+a.T)/2).min() < -1e-10:
        raise ValueError("matrix debe ser semidefinida positiva")
    c = np.zeros(x.shape[1]) if center is None else np.asarray(center, dtype=float).reshape(-1)
    if c.size != x.shape[1] or not np.isfinite(c).all(): raise ValueError("center incompatible")
    d = x - c
    q = np.einsum('ni,ij,nj->n', d, a, d)
    return float(q[0]) if scalar else q


def quadratic_form_summary(values: ArrayLike) -> dict[str, float | int]:
    q = np.asarray(values, dtype=float).reshape(-1)
    if q.size == 0 or not np.isfinite(q).all(): raise ValueError("values debe ser no vacío y finito")
    return {"n": int(q.size), "mean": float(q.mean()), "variance": float(q.var(ddof=1)) if q.size > 1 else float('nan'),
            "min": float(q.min()), "median": float(np.median(q)), "max": float(q.max()),
            "skewness": float(skew(q, bias=False)) if q.size > 2 else float('nan'),
            "excess_kurtosis": float(kurtosis(q, fisher=True, bias=False)) if q.size > 3 else float('nan')}


def matrix_rank(matrix: ArrayLike, tolerance: float | None = None) -> int:
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or not np.isfinite(a).all(): raise ValueError("matrix debe ser 2D y finita")
    return int(np.linalg.matrix_rank(a, tol=tolerance))


def simulate_quadratic_form(distribution, matrix: ArrayLike, center: ArrayLike | None = None,
                            size: int = 100_000, random_state: int | None = None) -> NDArray[np.float64]:
    """Monte Carlo distribution of Q. This is numerical, not an exact law."""
    if size < 1: raise ValueError("size debe ser positivo")
    samples = distribution.rvs(size=size, random_state=random_state)
    return np.asarray(quadratic_form(samples, matrix, center), dtype=float)
