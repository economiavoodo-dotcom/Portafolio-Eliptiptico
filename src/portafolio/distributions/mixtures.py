"""Normal scale mixtures and finite Gaussian mixtures.

A scalar positive scale mixture preserves elliptical symmetry when all components
share a location and a common scatter matrix scaled by the same positive scalar.
A generic finite Gaussian mixture need not be elliptical.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp
from scipy.stats import multivariate_normal


def _positive_weights(weights: ArrayLike, n: int) -> NDArray[np.float64]:
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size != n or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights debe contener pesos finitos, no negativos y suma positiva")
    return w / w.sum()


@dataclass(frozen=True)
class NormalScaleMixture:
    """X | Z=z ~ N(location, scatter / z), with positive scalar Z."""
    location: ArrayLike
    scatter: ArrayLike
    mixing_rvs: Callable[[int, np.random.Generator], ArrayLike]
    mixing_name: str = "custom"

    def __post_init__(self):
        mu = np.asarray(self.location, dtype=float).reshape(-1)
        s = np.asarray(self.scatter, dtype=float)
        if mu.size == 0 or not np.isfinite(mu).all() or s.shape != (mu.size, mu.size):
            raise ValueError("location/scatter incompatibles")
        if not np.isfinite(s).all() or not np.allclose(s, s.T) or np.linalg.eigvalsh(s).min() <= 0:
            raise ValueError("scatter debe ser simétrica definida positiva")
        if not callable(self.mixing_rvs):
            raise ValueError("mixing_rvs debe ser una función")
        object.__setattr__(self, "location", mu.copy())
        object.__setattr__(self, "scatter", s.copy())

    @property
    def dimension(self) -> int:
        return self.location.size

    def rvs(self, size: int = 1, random_state: int | None = None) -> NDArray[np.float64]:
        if size < 1:
            raise ValueError("size debe ser positivo")
        rng = np.random.default_rng(random_state)
        z = np.asarray(self.mixing_rvs(size, rng), dtype=float).reshape(-1)
        if z.size != size or not np.isfinite(z).all() or np.any(z <= 0):
            raise ValueError("La mezcla debe generar exactamente size escalas positivas y finitas")
        g = rng.multivariate_normal(np.zeros(self.dimension), self.scatter, size=size)
        return self.location + g / np.sqrt(z[:, None])


@dataclass(frozen=True)
class FiniteNormalMixture:
    """Finite mixture of multivariate normals; not necessarily elliptical."""
    weights: ArrayLike
    locations: ArrayLike
    covariances: ArrayLike

    def __post_init__(self):
        means = np.asarray(self.locations, dtype=float)
        covs = np.asarray(self.covariances, dtype=float)
        if means.ndim != 2 or means.shape[0] == 0 or not np.isfinite(means).all():
            raise ValueError("locations debe tener forma (componentes, dimensión)")
        if covs.shape != (means.shape[0], means.shape[1], means.shape[1]):
            raise ValueError("covariances debe tener forma (componentes, dimensión, dimensión)")
        for c in covs:
            if not np.isfinite(c).all() or not np.allclose(c, c.T) or np.linalg.eigvalsh(c).min() <= 0:
                raise ValueError("Cada covarianza debe ser simétrica definida positiva")
        w = _positive_weights(self.weights, means.shape[0])
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "locations", means.copy())
        object.__setattr__(self, "covariances", covs.copy())

    @property
    def dimension(self) -> int:
        return self.locations.shape[1]

    @property
    def mean(self) -> NDArray[np.float64]:
        return self.weights @ self.locations

    @property
    def covariance(self) -> NDArray[np.float64]:
        delta = self.locations - self.mean
        return sum(w * (c + np.outer(d, d)) for w, c, d in zip(self.weights, self.covariances, delta))

    def logpdf(self, observations: ArrayLike):
        x = np.asarray(observations, dtype=float)
        scalar = x.ndim == 1
        if scalar: x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError("observations debe tener forma (n, dimensión) y ser finito")
        terms = np.column_stack([
            np.log(w) + multivariate_normal.logpdf(x, mean=m, cov=c)
            for w, m, c in zip(self.weights, self.locations, self.covariances) if w > 0
        ])
        out = logsumexp(terms, axis=1)
        return float(out[0]) if scalar else out

    def rvs(self, size: int = 1, random_state: int | None = None) -> NDArray[np.float64]:
        if size < 1: raise ValueError("size debe ser positivo")
        rng = np.random.default_rng(random_state)
        labels = rng.choice(len(self.weights), size=size, p=self.weights)
        out = np.empty((size, self.dimension))
        for k in np.unique(labels):
            mask = labels == k
            out[mask] = rng.multivariate_normal(self.locations[k], self.covariances[k], size=mask.sum())
        return out
