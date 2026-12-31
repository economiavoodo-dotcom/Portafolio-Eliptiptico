"""Multivariate elliptical distributions used by the portfolio engine.

Parameterization:
- ``scale`` is the elliptical scatter matrix.
- For the multivariate normal, scale equals covariance.
- For Student t(df=nu), covariance exists only for nu > 2 and is
  nu/(nu-2) * scale.  Student t with nu=1 is multivariate Cauchy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaln
from scipy.stats import multivariate_normal, multivariate_t

Family = Literal["normal", "student_t"]


def _vector(value: ArrayLike, name: str) -> NDArray[np.float64]:
    out = np.asarray(value, dtype=float).reshape(-1)
    if out.size == 0 or not np.isfinite(out).all():
        raise ValueError(f"{name} debe ser un vector no vacío y finito")
    return out


def _scale_matrix(value: ArrayLike, dimension: int) -> NDArray[np.float64]:
    out = np.asarray(value, dtype=float)
    if out.shape != (dimension, dimension):
        raise ValueError("La matriz scale debe ser cuadrada y compatible con la localización")
    if not np.isfinite(out).all():
        raise ValueError("La matriz scale contiene valores no finitos")
    if not np.allclose(out, out.T, atol=1e-10, rtol=1e-10):
        raise ValueError("La matriz scale debe ser simétrica")
    out = (out + out.T) / 2
    eigenvalues = np.linalg.eigvalsh(out)
    if eigenvalues.min() <= 0:
        raise ValueError("La matriz scale debe ser definida positiva para esta implementación")
    return out


@dataclass(frozen=True)
class EllipticalDistribution:
    """Normal or multivariate Student-t elliptical distribution."""

    location: ArrayLike
    scale: ArrayLike
    family: Family = "normal"
    df: float | None = None

    def __post_init__(self) -> None:
        loc = _vector(self.location, "location")
        scale = _scale_matrix(self.scale, loc.size)
        if self.family not in ("normal", "student_t"):
            raise ValueError("family debe ser 'normal' o 'student_t'")
        if self.family == "student_t":
            if self.df is None or not np.isfinite(self.df) or self.df <= 0:
                raise ValueError("df debe ser positivo y finito para Student-t")
        elif self.df is not None:
            raise ValueError("df solo se utiliza con family='student_t'")
        object.__setattr__(self, "location", loc.copy())
        object.__setattr__(self, "scale", scale.copy())

    @property
    def dimension(self) -> int:
        return int(len(self.location))

    @property
    def scatter(self) -> NDArray[np.float64]:
        """Return the scatter matrix (not necessarily the covariance)."""
        return self.scale.copy()

    @property
    def mean(self) -> NDArray[np.float64] | None:
        if self.family == "normal" or self.df > 1:
            return self.location.copy()
        return None

    @property
    def covariance(self) -> NDArray[np.float64] | None:
        if self.family == "normal":
            return self.scale.copy()
        if self.df > 2:
            return self.scale * (self.df / (self.df - 2))
        return None

    def moment_existence(self) -> dict[str, bool]:
        if self.family == "normal":
            return {"mean": True, "covariance": True}
        return {"mean": bool(self.df > 1), "covariance": bool(self.df > 2)}

    def logpdf(self, observations: ArrayLike) -> NDArray[np.float64] | float:
        x = np.asarray(observations, dtype=float)
        scalar = x.ndim == 1
        if scalar:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.dimension:
            raise ValueError("Las observaciones deben tener forma (n_observaciones, dimensión)")
        if not np.isfinite(x).all():
            raise ValueError("Las observaciones contienen valores no finitos")
        if self.family == "normal":
            result = multivariate_normal.logpdf(x, mean=self.location, cov=self.scale)
        else:
            result = multivariate_t.logpdf(x, loc=self.location, shape=self.scale, df=self.df)
        return float(result) if scalar else np.asarray(result)

    def pdf(self, observations: ArrayLike) -> NDArray[np.float64] | float:
        result = np.exp(self.logpdf(observations))
        return float(result) if np.ndim(result) == 0 else result

    def rvs(self, size: int = 1, random_state: int | np.random.Generator | None = None) -> NDArray[np.float64]:
        if size < 1:
            raise ValueError("size debe ser al menos 1")
        if self.family == "normal":
            return np.asarray(multivariate_normal.rvs(mean=self.location, cov=self.scale,
                                                       size=size, random_state=random_state)) .reshape(size, self.dimension)
        return np.asarray(multivariate_t.rvs(loc=self.location, shape=self.scale, df=self.df,
                                              size=size, random_state=random_state)).reshape(size, self.dimension)

    def marginal(self, indices: ArrayLike) -> "EllipticalDistribution":
        idx = np.asarray(indices, dtype=int).reshape(-1)
        if idx.size == 0 or len(np.unique(idx)) != idx.size:
            raise ValueError("indices debe contener índices únicos y no estar vacío")
        if np.any(idx < 0) or np.any(idx >= self.dimension):
            raise IndexError("Índice marginal fuera de rango")
        return EllipticalDistribution(self.location[idx], self.scale[np.ix_(idx, idx)],
                                      self.family, self.df)

    def affine_transform(self, matrix: ArrayLike, shift: ArrayLike | None = None) -> "EllipticalDistribution":
        """Return distribution of A X + b; A must have full row rank."""
        a = np.asarray(matrix, dtype=float)
        if a.ndim != 2 or a.shape[1] != self.dimension or not np.isfinite(a).all():
            raise ValueError("matrix debe tener forma (q, dimensión) y valores finitos")
        if np.linalg.matrix_rank(a) != a.shape[0]:
            raise ValueError("matrix debe tener rango fila completo; la nueva escala sería singular")
        b = np.zeros(a.shape[0]) if shift is None else _vector(shift, "shift")
        if b.size != a.shape[0]:
            raise ValueError("shift debe tener una entrada por fila de matrix")
        return EllipticalDistribution(a @ self.location + b, a @ self.scale @ a.T,
                                      self.family, self.df)

    def conditional(self, given_indices: ArrayLike, given_values: ArrayLike) -> "EllipticalDistribution":
        """Conditional law of remaining coordinates given selected coordinates.

        For Student-t, conditional df increases by the number of conditioned
        coordinates and its scale is multiplied by (df + Mahalanobis distance)/(df + k).
        """
        given = np.asarray(given_indices, dtype=int).reshape(-1)
        if given.size == 0 or len(np.unique(given)) != given.size:
            raise ValueError("given_indices debe ser no vacío y contener índices únicos")
        if np.any(given < 0) or np.any(given >= self.dimension):
            raise IndexError("Índice condicionado fuera de rango")
        remaining = np.array([i for i in range(self.dimension) if i not in set(given)], dtype=int)
        if remaining.size == 0:
            raise ValueError("Debe quedar al menos una variable no condicionada")
        value = _vector(given_values, "given_values")
        if value.size != given.size:
            raise ValueError("given_values debe tener la misma longitud que given_indices")
        s11 = self.scale[np.ix_(remaining, remaining)]
        s12 = self.scale[np.ix_(remaining, given)]
        s21 = self.scale[np.ix_(given, remaining)]
        s22 = self.scale[np.ix_(given, given)]
        delta_x = value - self.location[given]
        solved_delta = np.linalg.solve(s22, delta_x)
        loc = self.location[remaining] + s12 @ solved_delta
        schur = s11 - s12 @ np.linalg.solve(s22, s21)
        schur = (schur + schur.T) / 2
        if self.family == "normal":
            new_scale, new_df = schur, None
        else:
            k = given.size
            mahalanobis = float(delta_x @ solved_delta)
            new_df = self.df + k
            new_scale = schur * (self.df + mahalanobis) / new_df
        return EllipticalDistribution(loc, new_scale, self.family, new_df)
