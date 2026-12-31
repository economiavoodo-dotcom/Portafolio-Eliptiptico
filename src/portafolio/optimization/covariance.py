"""Covariance estimators and diagnostics for portfolio optimization."""
from __future__ import annotations
import warnings
import numpy as np
from numpy.typing import ArrayLike
from sklearn.covariance import LedoitWolf, OAS, MinCovDet


def estimate_covariance(returns: ArrayLike, method: str = "sample", *, support_fraction: float | None = None,
                        random_state: int | None = 0) -> dict:
    """Estimate a covariance matrix from an (observations, assets) return matrix.

    Methods: sample (unbiased), ledoit_wolf, oas, robust_mcd. No silent
    regularization or estimator fallback is performed.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("returns debe ser una matriz finita (n,k)")
    n, k = x.shape
    if k < 1 or n <= k:
        raise ValueError("Se requiere n > k >= 1")
    if np.any(np.std(x, axis=0, ddof=1) <= 1e-14):
        raise ValueError("No se permiten activos constantes")
    key = str(method).lower().strip()
    if key not in {"sample", "ledoit_wolf", "oas", "robust_mcd"}:
        raise ValueError(f"Estimador no soportado: {method}")
    diagnostics = []
    shrinkage = None
    if key == "sample":
        cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
        mean = x.mean(axis=0)
    elif key == "ledoit_wolf":
        model = LedoitWolf(assume_centered=False).fit(x)
        cov, mean, shrinkage = model.covariance_, model.location_, float(model.shrinkage_)
    elif key == "oas":
        model = OAS(assume_centered=False).fit(x)
        cov, mean, shrinkage = model.covariance_, model.location_, float(model.shrinkage_)
    else:
        if n < 2 * k + 1:
            raise ValueError("robust_mcd requiere al menos 2*k+1 observaciones; use otro estimador o amplíe la ventana")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = MinCovDet(support_fraction=support_fraction, random_state=random_state).fit(x)
        cov, mean = model.covariance_, model.location_
        diagnostics.extend(str(w.message) for w in caught)
    cov = np.asarray(cov, dtype=float)
    cov = (cov + cov.T) / 2
    if cov.shape != (k, k) or not np.isfinite(cov).all():
        raise ValueError("El estimador produjo una covarianza no válida")
    eig = np.linalg.eigvalsh(cov)
    scale = max(1.0, float(np.max(np.abs(eig))))
    positive_definite = bool(eig.min() > scale * 1e-12)
    if not positive_definite:
        diagnostics.append("La matriz estimada no es definida positiva; el optimizador GMVP la rechazará.")
    condition = float(np.linalg.cond(cov)) if positive_definite else float("inf")
    return {"covariance": cov, "mean_returns": np.asarray(mean, dtype=float),
            "estimator": key, "n_observations": n, "n_assets": k,
            "condition_number": condition, "minimum_eigenvalue": float(eig.min()),
            "maximum_eigenvalue": float(eig.max()), "positive_definite": positive_definite,
            "shrinkage": shrinkage, "diagnostics": diagnostics}
