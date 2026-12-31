"""Estimators for multivariate elliptical portfolio-return models.

The chapter-7 core is the Gaussian/Student-t likelihood for a sample of
multivariate observations. Scatter is always distinguished from covariance.
Shrinkage and Tyler shape are complementary financial estimators, not claims
about the original book's MLE theorems.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaln

EstimatorName = Literal["normal_mle", "student_t_mle", "sample_unbiased", "ledoit_wolf", "oas", "tyler"]


def _data(values: ArrayLike) -> NDArray[np.float64]:
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("data debe tener forma (observaciones, activos), con al menos 2 filas")
    if not np.isfinite(x).all():
        raise ValueError("data contiene NaN o valores infinitos; no se imputan automáticamente")
    if x.shape[0] <= x.shape[1]:
        raise ValueError("Se requieren más observaciones que activos para una dispersión definida positiva")
    return x


def _positive_definite(matrix: NDArray[np.float64], *, floor: float = 1e-12) -> NDArray[np.float64]:
    matrix = (matrix + matrix.T) / 2
    vals, vecs = np.linalg.eigh(matrix)
    scale = max(float(np.trace(matrix) / matrix.shape[0]), 1.0)
    vals = np.maximum(vals, floor * scale)
    return (vecs * vals) @ vecs.T


def _mahalanobis(x: NDArray[np.float64], loc: NDArray[np.float64], scatter: NDArray[np.float64]) -> NDArray[np.float64]:
    delta = x - loc
    return np.einsum("ij,jk,ik->i", delta, np.linalg.solve(scatter, np.eye(scatter.shape[0])), delta)


@dataclass(frozen=True)
class EllipticalEstimate:
    location: NDArray[np.float64]
    scatter: NDArray[np.float64]
    family: str
    estimator: str
    df: float | None = None
    converged: bool = True
    iterations: int = 1
    log_likelihood: float | None = None
    shrinkage: float | None = None
    notes: tuple[str, ...] = ()

    @property
    def covariance(self) -> NDArray[np.float64] | None:
        if self.family == "normal":
            return self.scatter.copy()
        if self.family == "student_t" and self.df is not None and self.df > 2:
            return self.scatter * self.df / (self.df - 2)
        return None


def _student_t_loglik(x: NDArray[np.float64], loc: NDArray[np.float64], scatter: NDArray[np.float64], df: float) -> float:
    n, p = x.shape
    sign, logdet = np.linalg.slogdet(scatter)
    if sign <= 0:
        return -np.inf
    d2 = _mahalanobis(x, loc, scatter)
    constant = gammaln((df + p) / 2) - gammaln(df / 2) - 0.5 * (p * np.log(df * np.pi) + logdet)
    return float(n * constant - 0.5 * (df + p) * np.log1p(d2 / df).sum())


def estimate_normal(data: ArrayLike, *, unbiased: bool = False) -> EllipticalEstimate:
    """Gaussian MLE (denominator n) or unbiased sample covariance (n-1)."""
    x = _data(data)
    loc = x.mean(axis=0)
    centered = x - loc
    denominator = len(x) - 1 if unbiased else len(x)
    scatter = centered.T @ centered / denominator
    scatter = _positive_definite(scatter)
    family = "normal"
    name = "sample_unbiased" if unbiased else "normal_mle"
    sign, logdet = np.linalg.slogdet(scatter)
    ll = None
    if sign > 0:
        d2 = _mahalanobis(x, loc, scatter)
        ll = float(-0.5 * len(x) * (x.shape[1] * np.log(2*np.pi) + logdet) - 0.5*d2.sum())
    return EllipticalEstimate(loc, scatter, family, name, log_likelihood=ll)


def estimate_student_t(data: ArrayLike, *, df: float = 5.0, max_iter: int = 500,
                       tol: float = 1e-8) -> EllipticalEstimate:
    """Joint location/scatter Student-t MLE by fixed-point/ECM updates.

    Degrees of freedom are fixed by the caller. The returned matrix is the
    Student-t scatter parameter, not its covariance.
    """
    x = _data(data)
    if not np.isfinite(df) or df <= 0:
        raise ValueError("df debe ser positivo y finito")
    if max_iter < 1 or tol <= 0:
        raise ValueError("max_iter y tol deben ser positivos")
    n, p = x.shape
    loc = np.median(x, axis=0)
    centered = x - loc
    scatter = _positive_definite(centered.T @ centered / n)
    converged = False
    for iteration in range(1, max_iter + 1):
        d2 = np.maximum(_mahalanobis(x, loc, scatter), 0.0)
        weights = (df + p) / (df + d2)
        new_loc = np.average(x, axis=0, weights=weights)
        residuals = x - new_loc
        new_scatter = (residuals.T * weights) @ residuals / n
        new_scatter = _positive_definite(new_scatter)
        loc_change = np.linalg.norm(new_loc - loc) / (1 + np.linalg.norm(loc))
        scale_change = np.linalg.norm(new_scatter - scatter, ord="fro") / (1 + np.linalg.norm(scatter, ord="fro"))
        loc, scatter = new_loc, new_scatter
        if max(loc_change, scale_change) < tol:
            converged = True
            break
    ll = _student_t_loglik(x, loc, scatter, df)
    return EllipticalEstimate(loc, scatter, "student_t", "student_t_mle", df,
                              converged, iteration, ll,
                              notes=("df se mantiene fijo; no se estima automáticamente.",
                                     "scatter no equivale a covarianza; esta existe solo si df > 2."))


def estimate_ledoit_wolf(data: ArrayLike) -> EllipticalEstimate:
    """Ledoit-Wolf linear shrinkage toward a scaled identity target."""
    x = _data(data)
    try:
        from sklearn.covariance import ledoit_wolf
    except ImportError as exc:  # pragma: no cover - depends on optional installation
        raise ImportError("Instala scikit-learn para utilizar Ledoit-Wolf") from exc
    loc = x.mean(axis=0)
    scatter, shrinkage = ledoit_wolf(x, assume_centered=False)
    scatter = _positive_definite(np.asarray(scatter, dtype=float))
    return EllipticalEstimate(loc, scatter, "normal", "ledoit_wolf", shrinkage=float(shrinkage),
                              notes=("Estimador regularizado; no es la covarianza muestral.",))


def estimate_oas(data: ArrayLike) -> EllipticalEstimate:
    """Oracle Approximating Shrinkage covariance estimator."""
    x = _data(data)
    n, p = x.shape
    loc = x.mean(axis=0)
    centered = x - loc
    emp = centered.T @ centered / n
    mu = float(np.trace(emp) / p)
    alpha = float(np.mean(emp ** 2))
    numerator = alpha + mu ** 2
    denominator = (n + 1.0) * (alpha - (mu ** 2) / p)
    shrinkage = 1.0 if denominator <= 0 else min(numerator / denominator, 1.0)
    scatter = (1.0 - shrinkage) * emp + shrinkage * mu * np.eye(p)
    scatter = _positive_definite(scatter)
    return EllipticalEstimate(loc, scatter, "normal", "oas", shrinkage=shrinkage,
                              notes=("Estimador regularizado; no es la covarianza muestral.",))


def estimate_tyler(data: ArrayLike, *, max_iter: int = 1000, tol: float = 1e-8) -> EllipticalEstimate:
    """Tyler's M-estimator of scatter shape, with trace normalized to p.

    It estimates shape only: absolute scale and finite covariance are not
    identified by this estimator. The sample must be in general position.
    """
    x = _data(data)
    n, p = x.shape
    loc = np.median(x, axis=0)
    centered = x - loc
    scatter = np.cov(centered, rowvar=False, bias=True)
    scatter = _positive_definite(np.atleast_2d(scatter))
    scatter *= p / np.trace(scatter)
    converged = False
    for iteration in range(1, max_iter + 1):
        d2 = np.maximum(_mahalanobis(x, loc, scatter), 1e-12)
        weights = p / d2
        updated = (centered.T * weights) @ centered / n
        updated = _positive_definite(updated)
        updated *= p / np.trace(updated)
        change = np.linalg.norm(updated - scatter, ord="fro") / (1 + np.linalg.norm(scatter, ord="fro"))
        scatter = updated
        if change < tol:
            converged = True
            break
    return EllipticalEstimate(loc, scatter, "elliptical_shape", "tyler", converged=converged,
                              iterations=iteration,
                              notes=("Matriz de forma normalizada a traza p; no estima escala absoluta.",
                                     "No interpretar como covarianza ni usarla como tal sin una escala externa."))


def estimate(data: ArrayLike, method: EstimatorName = "normal_mle", **kwargs) -> EllipticalEstimate:
    """Dispatch to an explicitly selected estimator; no silent fallback."""
    methods = {
        "normal_mle": estimate_normal,
        "sample_unbiased": lambda values, **kw: estimate_normal(values, unbiased=True),
        "student_t_mle": estimate_student_t,
        "ledoit_wolf": estimate_ledoit_wolf,
        "oas": estimate_oas,
        "tyler": estimate_tyler,
    }
    if method not in methods:
        raise ValueError(f"Método desconocido: {method}")
    return methods[method](data, **kwargs)


def matrix_variate_scatter_mle(observations: ArrayLike, location: ArrayLike,
                               column_scale: ArrayLike, *, radial_mode: float) -> NDArray[np.float64]:
    """Chapter-7 matrix-variate elliptical MLE for row scatter.

    For X (p x n), known M and column-scale Phi, the book's result is
    Sigma_hat = (p / z_h) (X-M) Phi^{-1} (X-M)'. Here ``radial_mode`` is z_h,
    the positive maximizer of z**(p*n/2) h(z). It must be supplied for the
    chosen generator; it is not guessed from the family name.
    """
    x = np.asarray(observations, dtype=float)
    m = np.asarray(location, dtype=float)
    phi = np.asarray(column_scale, dtype=float)
    if x.ndim != 2 or m.shape != x.shape:
        raise ValueError("observations y location deben tener la misma forma (p, n)")
    p, n = x.shape
    if n < p:
        raise ValueError("El resultado requiere n >= p")
    if phi.shape != (n, n) or not np.isfinite(phi).all() or not np.isfinite(x).all() or not np.isfinite(m).all():
        raise ValueError("column_scale debe ser finita y de dimensión n x n")
    if not np.allclose(phi, phi.T) or np.linalg.eigvalsh(phi).min() <= 0:
        raise ValueError("column_scale debe ser definida positiva")
    if not np.isfinite(radial_mode) or radial_mode <= 0:
        raise ValueError("radial_mode z_h debe ser positivo y finito")
    residual = x - m
    result = (p / radial_mode) * residual @ np.linalg.solve(phi, residual.T)
    return _positive_definite(result)


def matrix_variate_location_mle(observations: ArrayLike) -> NDArray[np.float64]:
    """Unrestricted matrix location MLE: M_hat = X (Chapter 7, Theorem 7.1a)."""
    x = np.asarray(observations, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("observations debe ser una matriz finita")
    return x.copy()


def matrix_variate_common_location_mle(observations: ArrayLike, column_scale: ArrayLike,
                                       direction: ArrayLike) -> NDArray[np.float64]:
    """MLE of mu when M=mu v' and Phi is known (Chapter 7, Theorem 7.1b)."""
    x = np.asarray(observations, dtype=float)
    phi = np.asarray(column_scale, dtype=float)
    v = np.asarray(direction, dtype=float).reshape(-1)
    if x.ndim != 2 or phi.shape != (x.shape[1], x.shape[1]) or v.size != x.shape[1]:
        raise ValueError("Dimensiones incompatibles entre X, Phi y v")
    if not np.isfinite(x).all() or not np.isfinite(phi).all() or not np.isfinite(v).all():
        raise ValueError("Los argumentos deben ser finitos")
    if not np.allclose(phi, phi.T) or np.linalg.eigvalsh(phi).min() <= 0:
        raise ValueError("Phi debe ser definida positiva")
    phi_inv_v = np.linalg.solve(phi, v)
    denominator = float(v @ phi_inv_v)
    if denominator <= 0:
        raise ValueError("v no puede ser el vector cero")
    return x @ phi_inv_v / denominator
