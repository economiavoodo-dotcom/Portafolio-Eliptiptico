"""Chapter 8 hypothesis tests for multivariate elliptical models.

Observations are rows (n observations x p variables). Exact null calibrations
are used only where the chapter establishes the normal-theory equivalence.
Approximations and statistics without a generic p-value are labelled explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import f as f_dist, t as t_dist, norm, chi2


@dataclass(frozen=True)
class TestResult:
    name: str
    statistic: float
    p_value: float | None
    reject: bool | None
    alpha: float
    degrees_of_freedom: tuple[float, ...] | None
    calibration: str
    null_hypothesis: str
    notes: tuple[str, ...] = ()


def _sample(data: ArrayLike, *, min_n: int = 2) -> NDArray[np.float64]:
    x = np.asarray(data, dtype=float)
    if x.ndim != 2 or x.shape[0] < min_n or x.shape[1] < 1:
        raise ValueError("data debe tener forma (observaciones, variables) y dimensiones suficientes")
    if not np.isfinite(x).all():
        raise ValueError("data contiene NaN o infinitos; no se imputan automáticamente")
    return x


def _spd(matrix: NDArray[np.float64], name: str = "matriz") -> None:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} debe ser cuadrada")
    if not np.allclose(matrix, matrix.T, rtol=1e-9, atol=1e-11):
        raise ValueError(f"{name} debe ser simétrica")
    if np.linalg.eigvalsh(matrix).min() <= 0:
        raise ValueError(f"{name} debe ser definida positiva")


def _logdet(matrix: NDArray[np.float64]) -> float:
    sign, value = np.linalg.slogdet(matrix)
    if sign <= 0 or not np.isfinite(value):
        raise ValueError("la matriz debe ser definida positiva; revise rango y tamaño muestral")
    return float(value)


def hotelling_one_sample(data: ArrayLike, mean0: ArrayLike, *, alpha: float = 0.05) -> TestResult:
    """Chapter 8.3.1: H0: mu=mu0; exact F calibration under Model I."""
    x = _sample(data, min_n=3)
    n, p = x.shape
    mu0 = np.asarray(mean0, dtype=float)
    if mu0.shape != (p,) or not np.isfinite(mu0).all():
        raise ValueError("mean0 debe tener una entrada finita por variable")
    if n <= p:
        raise ValueError("Hotelling T² requiere n > p")
    if not 0 < alpha < 1:
        raise ValueError("alpha debe estar entre 0 y 1")
    centered = x - x.mean(axis=0)
    a = centered.T @ centered  # A in the book; denominator is not applied.
    delta = x.mean(axis=0) - mu0
    t2 = float(n * (n - 1) * delta @ np.linalg.solve(a, delta))
    f_value = (n - p) * t2 / (p * (n - 1))
    p_value = float(f_dist.sf(f_value, p, n - p))
    return TestResult("Hotelling T² de una muestra", t2, p_value, p_value < alpha, alpha,
                      (float(p), float(n-p)), "F exacta bajo H0; equivalencia elíptica del capítulo 8",
                      "H0: μ = μ0", (f"F transformada = {f_value:.10g}",))


def correlation_test(data: ArrayLike, rho0: float = 0.0, *, alpha: float = 0.05) -> TestResult:
    """Chapter 8.3.7: correlation test; exact t for rho0=0, Fisher-z otherwise."""
    x = _sample(data, min_n=4)
    if x.shape[1] != 2:
        raise ValueError("la prueba de correlación simple requiere exactamente dos variables")
    if not np.isfinite(rho0) or abs(rho0) >= 1:
        raise ValueError("rho0 debe estar estrictamente entre -1 y 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha debe estar entre 0 y 1")
    r = float(np.corrcoef(x, rowvar=False)[0, 1])
    n = len(x)
    if abs(r) >= 1:
        raise ValueError("correlación muestral degenerada; revise colinealidad")
    if rho0 == 0:
        stat = r * np.sqrt((n - 2) / (1 - r*r))
        p_value = float(2 * t_dist.sf(abs(stat), n - 2))
        calibration = "t exacta bilateral para H0: ρ=0; resultado de invariancia del capítulo 8"
        dfs = (float(n-2),)
    else:
        # The book permits Fisher's z procedure via the normal-theory equivalence;
        # this is the standard large-sample calibration, not an exact finite-n test.
        stat = float((np.arctanh(r) - np.arctanh(rho0)) * np.sqrt(n - 3))
        p_value = float(2 * norm.sf(abs(stat)))
        calibration = "Fisher z asintótica; no es calibración exacta en muestra finita"
        dfs = (float(n-3),)
    return TestResult("Prueba de correlación", float(stat), p_value, p_value < alpha, alpha, dfs,
                      calibration, f"H0: ρ = {rho0:g}", (f"correlación muestral r = {r:.10g}",))


def partial_correlation_test(data: ArrayLike, *, alpha: float = 0.05) -> TestResult:
    """Chapter 8.3.8: H0 partial correlation of columns 0 and 1 given others is zero."""
    x = _sample(data, min_n=5)
    n, p = x.shape
    if p < 3:
        raise ValueError("se requieren al menos tres variables: dos de interés y controles")
    if n <= p:
        raise ValueError("la prueba requiere n > p")
    if not 0 < alpha < 1:
        raise ValueError("alpha debe estar entre 0 y 1")
    controls = np.column_stack([np.ones(n), x[:, 2:]])
    residuals = x[:, :2] - controls @ np.linalg.lstsq(controls, x[:, :2], rcond=None)[0]
    r = float(np.corrcoef(residuals, rowvar=False)[0, 1])
    if abs(r) >= 1:
        raise ValueError("correlación parcial degenerada")
    df = n - p
    stat = r * np.sqrt(df / (1-r*r))
    p_value = float(2 * t_dist.sf(abs(stat), df))
    return TestResult("Prueba de correlación parcial", float(stat), p_value, p_value < alpha,
                      alpha, (float(df),), "t exacta para H0: ρ parcial=0 bajo el modelo del capítulo",
                      "H0: correlación parcial entre las dos primeras variables, condicionada a las restantes, es cero",
                      (f"correlación parcial estimada = {r:.10g}",))


def multiple_correlation_test(data: ArrayLike, *, response: int = 0, alpha: float = 0.05) -> TestResult:
    """Chapter 8.3.9: test that one variable has zero multiple correlation with the rest."""
    x = _sample(data, min_n=4)
    n, p = x.shape
    if p < 2 or n <= p:
        raise ValueError("se requieren p>=2 y n>p")
    if not 0 <= response < p:
        raise ValueError("response fuera del rango de columnas")
    if not 0 < alpha < 1:
        raise ValueError("alpha debe estar entre 0 y 1")
    y = x[:, response]
    z = np.delete(x, response, axis=1)
    design = np.column_stack([np.ones(n), z])
    fitted = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    ss_total = float(((y-y.mean())**2).sum())
    ss_resid = float(((y-fitted)**2).sum())
    r2 = float(np.clip(1 - ss_resid/ss_total, 0, 1))
    df1, df2 = p-1, n-p
    f_value = (r2/df1) / ((1-r2)/df2) if r2 < 1 else np.inf
    p_value = 0.0 if np.isinf(f_value) else float(f_dist.sf(f_value, df1, df2))
    return TestResult("Prueba de correlación múltiple", float(f_value), p_value, p_value < alpha,
                      alpha, (float(df1), float(df2)), "F exacta bajo H0 según Teorema 8.14",
                      f"H0: correlación múltiple de la variable {response} con las demás es cero",
                      (f"R² múltiple = {r2:.10g}",))


def covariance_proportionality_statistic(data: ArrayLike, target: ArrayLike) -> TestResult:
    """Chapter 8.3.3: invariant LRT statistic for Sigma = sigma² * target.

    The book states the null law equals the normal-theory law but does not give
    a universal finite-sample critical value here. Therefore no p-value is fabricated.
    """
    x = _sample(data, min_n=3)
    n, p = x.shape
    if n <= p:
        raise ValueError("se requiere n > p para una matriz de dispersión no singular")
    s0 = np.asarray(target, dtype=float)
    if s0.shape != (p, p) or not np.isfinite(s0).all():
        raise ValueError("target debe ser una matriz p x p finita")
    _spd(s0, "target")
    a = (x-x.mean(axis=0)).T @ (x-x.mean(axis=0))
    transformed = np.linalg.solve(s0, a)
    sign, logdet = np.linalg.slogdet(transformed)
    if sign <= 0:
        raise ValueError("Σ0^-1 A no tiene determinante positivo; revise datos")
    trace = float(np.trace(transformed))
    tau_log = 0.5*n*logdet - 0.5*p*n*np.log(trace/p)
    return TestResult("Proporcionalidad de covarianza (LRT)", float(np.exp(np.clip(tau_log, -745, 709)),),
                      None, None, 0.05, None,
                      "Estadístico LRT; distribución nula igual a la normal según Teorema 8.8; calibración no incluida",
                      "H0: Σ = σ² Σ0", (f"log(τ) = {tau_log:.10g}",
                      "No se informa p-valor: requiere cuantiles/calibración de la distribución normal de referencia."))


def block_independence_statistic(data: ArrayLike, block_sizes: Sequence[int]) -> TestResult:
    """Chapter 8.3.6: Wilks LRT for zero cross-covariance blocks."""
    x = _sample(data, min_n=3)
    n, p = x.shape
    sizes = tuple(int(v) for v in block_sizes)
    if len(sizes) < 2 or any(v <= 0 for v in sizes) or sum(sizes) != p:
        raise ValueError("block_sizes debe contener al menos dos tamaños positivos que sumen p")
    if n <= p:
        raise ValueError("se requiere n > p para determinantes no singulares")
    a = (x-x.mean(axis=0)).T @ (x-x.mean(axis=0))
    total_logdet = _logdet(a)
    start = 0
    sum_block_logdet = 0.0
    for size in sizes:
        block = a[start:start+size, start:start+size]
        sum_block_logdet += _logdet(block)
        start += size
    log_lambda = total_logdet - sum_block_logdet
    return TestResult("Independencia entre bloques (Wilks LRT)", float(np.exp(log_lambda)), None, None,
                      0.05, None,
                      "Estadístico LRT; distribución nula igual a la normal según Teorema 8.11; sin p-valor genérico",
                      "H0: las covarianzas cruzadas entre todos los bloques son cero",
                      (f"log(Λ) = {log_lambda:.10g}",
                       "La calibración requiere los grados de libertad y cuantiles de la referencia normal."))


def _group_samples(groups: Sequence[ArrayLike]) -> list[NDArray[np.float64]]:
    if len(groups) < 2:
        raise ValueError("se requieren al menos dos grupos")
    arrays = [_sample(g, min_n=2) for g in groups]
    p = arrays[0].shape[1]
    if any(g.shape[1] != p for g in arrays):
        raise ValueError("todos los grupos deben tener el mismo número de variables")
    if any(g.shape[0] <= p for g in arrays):
        raise ValueError("cada grupo debe tener más observaciones que variables")
    return arrays


def equality_of_means(groups: Sequence[ArrayLike], *, alpha: float = 0.05) -> TestResult:
    """Chapter 8.3.10: one-way MANOVA Wilks LRT with Bartlett chi-square approximation."""
    gs = _group_samples(groups)
    q, p = len(gs), gs[0].shape[1]
    ns = [len(g) for g in gs]
    total = sum(ns)
    grand = sum(n*g.mean(axis=0) for n, g in zip(ns, gs)) / total
    w = sum((g-g.mean(axis=0)).T @ (g-g.mean(axis=0)) for g in gs)
    h = sum(n*np.outer(g.mean(axis=0)-grand, g.mean(axis=0)-grand) for n, g in zip(ns, gs))
    log_lambda = _logdet(w) - _logdet(w+h)
    lam = float(np.exp(log_lambda))
    df = p*(q-1)
    correction = total - 1 - (p+q)/2
    if correction <= 0:
        raise ValueError("muestra insuficiente para la aproximación Bartlett de Wilks")
    chi_stat = -correction*log_lambda
    p_value = float(chi2.sf(chi_stat, df))
    return TestResult("Igualdad de medias multivariantes (Wilks)", lam, p_value, p_value < alpha,
                      alpha, (float(df),), "Aproximación chi-cuadrado de Bartlett a Wilks; referencia normal del Teorema 8.15",
                      "H0: μ1 = μ2 = ... = μq", (f"χ² aproximada = {chi_stat:.10g}",
                      "El capítulo identifica la ley U de referencia; el p-valor aquí usa aproximación Bartlett."))


def equality_of_covariances(groups: Sequence[ArrayLike], *, alpha: float = 0.05) -> TestResult:
    """Chapter 8.3.11: Box M LRT with Bartlett chi-square approximation."""
    gs = _group_samples(groups)
    q, p = len(gs), gs[0].shape[1]
    ns = [len(g) for g in gs]
    total = sum(ns)
    covs = [(g-g.mean(axis=0)).T @ (g-g.mean(axis=0))/(len(g)-1) for g in gs]
    pooled = sum((n-1)*s for n, s in zip(ns, covs))/(total-q)
    m_stat = (total-q)*_logdet(pooled) - sum((n-1)*_logdet(s) for n, s in zip(ns, covs))
    sum_recip = sum(1/(n-1) for n in ns) - 1/(total-q)
    correction = 1 - ((2*p*p+3*p-1)/(6*(p+1)*(q-1)))*sum_recip
    if correction <= 0:
        raise ValueError("corrección Bartlett no positiva; muestra insuficiente")
    chi_stat = correction*m_stat
    df = (q-1)*p*(p+1)/2
    p_value = float(chi2.sf(chi_stat, df))
    return TestResult("Igualdad de matrices de covarianza (Box M)", float(m_stat), p_value,
                      p_value < alpha, alpha, (float(df),),
                      "Aproximación chi-cuadrado Bartlett del LRT; ley nula normal equivalente según Teorema 8.16",
                      "H0: Σ1 = Σ2 = ... = Σq", (f"χ² corregida = {chi_stat:.10g}",))


def equality_of_means_and_covariances(groups: Sequence[ArrayLike]) -> TestResult:
    """Chapter 8.3.12: joint LRT statistic for equality of group means and scatters.

    The chapter states the null law is the same as in the normal case. This
    implementation returns the likelihood-ratio statistic only; it does not
    substitute an unverified finite-sample approximation for the U-law.
    """
    gs = _group_samples(groups)
    q, p = len(gs), gs[0].shape[1]
    ns = [len(g) for g in gs]
    total = sum(ns)
    grand = sum(n*g.mean(axis=0) for n, g in zip(ns, gs)) / total
    within_logdet = 0.0
    for n, g in zip(ns, gs):
        scatter = (g-g.mean(axis=0)).T @ (g-g.mean(axis=0))
        within_logdet += 0.5*n*_logdet(scatter)
    total_scatter = sum((g-grand).T @ (g-grand) for g in gs)
    sample_norm = 0.5*p*(total*np.log(total) - sum(n*np.log(n) for n in ns))
    log_tau = within_logdet - 0.5*total*_logdet(total_scatter) + sample_norm
    return TestResult("Igualdad conjunta de medias y covarianzas", float(np.exp(np.clip(log_tau, -745, 709))),
                      None, None, 0.05, None,
                      "Estadístico LRT; ley nula igual a la normal según Teorema 8.17; cuantiles no implementados",
                      "H0: μ1=...=μq y Σ1=...=Σq",
                      (f"log(τ) = {log_tau:.10g}",
                       "No se informa p-valor hasta implementar la calibración U de referencia."))
