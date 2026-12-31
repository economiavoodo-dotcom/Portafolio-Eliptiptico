"""Modelado paramétrico asimétrico de rendimientos de cartera MN1.

Implementa la distribución skew-normal de Azzalini sobre el rendimiento de
cartera (no una skew-normal multivariante de los activos). La inferencia se
realiza por máxima verosimilitud en cada cartera; requiere muestras >= 36.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import skewnorm

from .mean_variance import _bounds, _groups, _feasible, InfeasiblePortfolioError


def _validate_returns(monthly_returns):
    x = np.asarray(monthly_returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 36 or x.shape[1] < 2:
        raise ValueError("monthly_returns debe contener al menos 36 meses y 2 activos")
    if not np.isfinite(x).all() or np.any(x <= -1.0):
        raise ValueError("monthly_returns debe ser finito y contener rendimientos > -100%")
    if np.any(np.std(x, axis=0, ddof=1) <= 1e-12):
        raise ValueError("No se admiten activos con varianza nula")
    return x


def _fit_skew_normal(portfolio_returns: np.ndarray, confidence: float):
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence debe estar entre 0 y 1")
    shape, loc, scale = skewnorm.fit(portfolio_returns)
    if not np.isfinite([shape, loc, scale]).all() or scale <= 1e-12:
        raise ValueError("El ajuste skew-normal no produjo parámetros válidos")
    alpha = 1.0 - confidence
    q_return = float(skewnorm.ppf(alpha, shape, loc=loc, scale=scale))
    conditional_return = float(skewnorm.expect(
        lambda value: value, args=(shape,), loc=loc, scale=scale,
        lb=-np.inf, ub=q_return
    ) / alpha)
    return {
        "shape": float(shape), "location": float(loc), "scale": float(scale),
        "var_loss": -q_return, "cvar_loss": -conditional_return,
        "return_quantile": q_return, "conditional_tail_return": conditional_return,
        "confidence": float(confidence),
    }


def evaluate_skew_normal_distribution(monthly_returns, weights, *, confidence: float = 0.95) -> dict:
    """Ajusta skew-normal a rendimientos ponderados y estima VaR/CVaR de pérdidas."""
    x = _validate_returns(monthly_returns)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.shape != (x.shape[1],) or not np.isfinite(w).all():
        raise ValueError("weights debe contener un peso finito por activo")
    if not np.isclose(w.sum(), 1.0, atol=1e-7):
        raise ValueError("Los pesos deben sumar uno")
    path = x @ w
    if np.std(path, ddof=1) <= 1e-12:
        raise ValueError("La cartera tiene volatilidad nula")
    fit = _fit_skew_normal(path, confidence)
    centered = (path - path.mean()) / path.std(ddof=0)
    fit.update({
        "n_observations": int(len(path)),
        "mean_monthly_empirical": float(path.mean()),
        "volatility_monthly_empirical": float(path.std(ddof=1)),
        "skewness_empirical": float(np.mean(centered ** 3)),
        "excess_kurtosis_empirical": float(np.mean(centered ** 4) - 3.0),
        "monthly_portfolio_returns": path,
        "family": "Azzalini skew-normal univariante de cartera",
        "scope_note": "Ajuste univariante sobre el rendimiento ponderado; no es una distribución skew-normal multivariante de los activos.",
    })
    return fit


def optimize_portfolio_skew_normal_cvar(monthly_returns, *, confidence: float = 0.95,
                                         min_weight: float = 0.0, max_weight: float = 1.0,
                                         asset_bounds=None, group_constraints=None,
                                         allow_short: bool = False, maxiter: int = 1500) -> dict:
    """Minimiza CVaR skew-normal ajustando la distribución de cada cartera candidata."""
    x = _validate_returns(monthly_returns)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence debe estar entre 0 y 1")
    n = x.shape[1]
    bounds = _bounds(n, min_weight, max_weight, asset_bounds, allow_short)
    groups = _groups(group_constraints, n)
    x0 = _feasible(bounds, groups, n)
    constraints = [{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}]
    for group in groups:
        ix, lo, hi = group["indices"], group["min"], group["max"]
        if np.isfinite(lo):
            constraints.append({"type": "ineq", "fun": lambda w, ix=ix, lo=lo: float(w[ix].sum() - lo)})
        if np.isfinite(hi):
            constraints.append({"type": "ineq", "fun": lambda w, ix=ix, hi=hi: float(hi - w[ix].sum())})

    def objective(weights):
        try:
            return _fit_skew_normal(x @ weights, confidence)["cvar_loss"]
        except (ValueError, FloatingPointError):
            return 1e6

    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints,
                      options={"maxiter": int(maxiter), "ftol": 1e-9, "disp": False})
    if not result.success:
        raise InfeasiblePortfolioError(f"No se encontró solución CVaR skew-normal: {result.message}")
    weights = np.asarray(result.x, dtype=float)
    if not np.isclose(weights.sum(), 1.0, atol=1e-7):
        raise RuntimeError("Los pesos optimizados no suman uno")
    report = evaluate_skew_normal_distribution(x, weights, confidence=confidence)
    exposures = {g["name"]: float(weights[g["indices"]].sum()) for g in groups}
    return {
        "weights": weights, "family": "skew_normal", "confidence": float(confidence),
        "parametric_var_loss": report["var_loss"], "parametric_cvar_loss": report["cvar_loss"],
        "shape": report["shape"], "location": report["location"], "scale": report["scale"],
        "skewness_empirical": report["skewness_empirical"],
        "expected_return_monthly": float(np.mean(x @ weights)),
        "volatility_monthly": float(np.std(x @ weights, ddof=1)),
        "group_exposures": exposures, "converged": bool(result.success),
        "optimizer_message": str(result.message),
        "fit_scope": "Ajuste skew-normal univariante de cada cartera candidata por máxima verosimilitud.",
    }
