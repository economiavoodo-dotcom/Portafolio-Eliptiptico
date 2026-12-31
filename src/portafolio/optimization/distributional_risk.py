"""Riesgo distributivo empírico y elíptico para carteras MN1.

Las distribuciones paramétricas se calibran con la media y covarianza muestral.
Para Student-t se convierte covarianza a matriz de escala; requiere df > 2.
No se presupone asimetría en familias elípticas: sus marginales son simétricas.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, t

from .mean_variance import _bounds, _groups, _feasible, InfeasiblePortfolioError


def _validate_inputs(monthly_returns, weights, confidence: float):
    x = np.asarray(monthly_returns, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[0] < 12 or x.shape[1] < 2:
        raise ValueError("monthly_returns debe tener al menos 12 meses y 2 activos")
    if not np.isfinite(x).all() or np.any(x <= -1.0):
        raise ValueError("monthly_returns debe ser finito y contener rendimientos > -100%")
    if w.shape != (x.shape[1],) or not np.isfinite(w).all():
        raise ValueError("weights debe contener un peso finito por activo")
    if not np.isclose(w.sum(), 1.0, atol=1e-7):
        raise ValueError("Los pesos deben sumar uno")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence debe estar entre 0 y 1")
    return x, w


def _empirical_tail(losses: np.ndarray, confidence: float) -> tuple[float, float]:
    var = float(np.quantile(losses, confidence, method="linear"))
    ordered = np.sort(losses)[::-1]
    mass = (1.0 - confidence) * len(ordered)
    whole = int(np.floor(mass))
    frac = mass - whole
    total = float(ordered[:whole].sum()) if whole else 0.0
    if frac > 1e-12 and whole < len(ordered):
        total += frac * float(ordered[whole])
    return var, float(total / mass)


def _parametric_tail(location: float, scale: float, confidence: float, family: str,
                     df: float | None = None) -> tuple[float, float]:
    """VaR y ES de pérdidas para -R, usando cuantiles de cola superior."""
    if scale < 0 or not np.isfinite(scale):
        raise ValueError("scale debe ser finita y no negativa")
    if family == "normal":
        q = float(norm.ppf(confidence))
        density = float(norm.pdf(q))
        return location + scale * q, location + scale * density / (1.0 - confidence)
    q = float(t.ppf(confidence, df))
    density = float(t.pdf(q, df))
    es_multiplier = ((df + q * q) / (df - 1.0)) * density / (1.0 - confidence)
    return location + scale * q, location + scale * es_multiplier


def evaluate_portfolio_distribution(monthly_returns, weights, *, confidence: float = 0.95,
                                     student_t_df: float = 5.0) -> dict:
    """Compara colas empíricas, normales y Student-t para una cartera fija.

    Las estimaciones normal y Student-t comparten media/covarianza muestral.
    Student-t exige df > 2 para que la covarianza exista y pueda calibrarse.
    """
    x, w = _validate_inputs(monthly_returns, weights, confidence)
    if not np.isfinite(student_t_df) or student_t_df <= 2.0:
        raise ValueError("student_t_df debe ser > 2 para calibrar la covarianza")
    path = x @ w
    losses = -path
    mean = float(path.mean())
    sd = float(path.std(ddof=1))
    if sd <= 1e-14:
        raise ValueError("La cartera tiene volatilidad nula")
    empirical_var, empirical_es = _empirical_tail(losses, confidence)
    cov = np.cov(x, rowvar=False, ddof=1)
    portfolio_variance = float(w @ cov @ w)
    if portfolio_variance <= 0:
        raise ValueError("La varianza de cartera debe ser positiva")
    # La escala t se calibra para que Var(R) coincida con la covarianza muestral.
    t_scale = float(np.sqrt(portfolio_variance * (student_t_df - 2.0) / student_t_df))
    normal_var, normal_es = _parametric_tail(-mean, float(np.sqrt(portfolio_variance)), confidence, "normal")
    t_var, t_es = _parametric_tail(-mean, t_scale, confidence, "student_t", student_t_df)
    centered = (path - mean) / sd
    empirical_skew = float(np.mean(centered ** 3))
    empirical_excess = float(np.mean(centered ** 4) - 3.0)
    downside = np.minimum(path, 0.0)
    upside = np.maximum(path, 0.0)
    return {
        "n_observations": int(len(path)), "confidence": float(confidence),
        "mean_monthly": mean, "volatility_monthly": sd,
        "empirical": {"var_loss": empirical_var, "cvar_loss": empirical_es,
                      "skewness": empirical_skew, "excess_kurtosis": empirical_excess,
                      "downside_deviation": float(np.sqrt(np.mean(downside ** 2))),
                      "upside_deviation": float(np.sqrt(np.mean(upside ** 2)))},
        "normal": {"var_loss": normal_var, "cvar_loss": normal_es,
                   "skewness": 0.0, "excess_kurtosis": 0.0,
                   "scale_monthly": float(np.sqrt(portfolio_variance))},
        "student_t": {"df": float(student_t_df), "var_loss": t_var, "cvar_loss": t_es,
                      "skewness": 0.0,
                      "excess_kurtosis": float(6.0 / (student_t_df - 4.0)) if student_t_df > 4 else float("inf"),
                      "scale_monthly": t_scale},
        "monthly_portfolio_returns": path,
        "interpretation": "Las familias elípticas son simétricas; Student-t añade colas más pesadas, no asimetría.",
    }


def optimize_portfolio_elliptical_cvar(monthly_returns, *, family: str = "student_t",
                                       confidence: float = 0.95, student_t_df: float = 5.0,
                                       min_weight: float = 0.0, max_weight: float = 1.0,
                                       asset_bounds=None, group_constraints=None,
                                       allow_short: bool = False, maxiter: int = 5000) -> dict:
    """Minimiza CVaR paramétrico normal o Student-t con restricciones explícitas."""
    x = np.asarray(monthly_returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 12 or x.shape[1] < 2 or not np.isfinite(x).all() or np.any(x <= -1):
        raise ValueError("monthly_returns debe ser una matriz finita válida con >=12 meses y >=2 activos")
    if family not in {"normal", "student_t"}:
        raise ValueError("family debe ser 'normal' o 'student_t'")
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1")
    if family == "student_t" and (not np.isfinite(student_t_df) or student_t_df <= 2):
        raise ValueError("student_t_df debe ser > 2")
    mu = x.mean(axis=0)
    cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    eig = np.linalg.eigvalsh((cov + cov.T) / 2)
    if eig.min() <= max(1.0, float(np.max(np.abs(eig)))) * 1e-12:
        raise ValueError("Covarianza no definida positiva; revise universo/ventana o use shrinkage")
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
    z = float(norm.ppf(confidence)) if family == "normal" else float(t.ppf(confidence, student_t_df))
    if family == "normal":
        multiplier = float(norm.pdf(z) / (1.0 - confidence))
        var_multiplier = z
    else:
        multiplier = float(((student_t_df + z*z) / (student_t_df - 1.0)) * t.pdf(z, student_t_df) / (1.0-confidence)
                           * np.sqrt((student_t_df - 2.0) / student_t_df))
        var_multiplier = z * np.sqrt((student_t_df - 2.0) / student_t_df)
    def cvar(w):
        variance = float(w @ cov @ w)
        if variance <= 0:
            return float("inf")
        return float(-(w @ mu) + multiplier * np.sqrt(variance))
    result = minimize(cvar, x0, method="SLSQP", bounds=bounds, constraints=constraints,
                      options={"maxiter": int(maxiter), "ftol": 1e-11, "disp": False})
    if not result.success:
        raise InfeasiblePortfolioError(f"No se encontró solución CVaR {family}: {result.message}")
    weights = np.asarray(result.x, dtype=float)
    if not np.isclose(weights.sum(), 1.0, atol=1e-7):
        raise RuntimeError("Los pesos optimizados no suman uno")
    exposures = {g["name"]: float(weights[g["indices"]].sum()) for g in groups}
    sigma = float(np.sqrt(weights @ cov @ weights))
    mean = float(weights @ mu)
    return {"weights": weights, "family": family, "confidence": float(confidence),
            "student_t_df": float(student_t_df) if family == "student_t" else None,
            "parametric_var_loss": float(-mean + var_multiplier * sigma),
            "parametric_cvar_loss": float(cvar(weights)), "expected_return_monthly": mean,
            "volatility_monthly": sigma,
            "group_exposures": exposures, "converged": bool(result.success),
            "optimizer_message": str(result.message)}


def evaluate_tail_forecast(realized_monthly_returns, weights, forecast: dict) -> dict:
    """Contrasta VaR/CVaR pronosticados en entrenamiento con pérdidas realizadas OOS."""
    x, w = _validate_inputs(realized_monthly_returns, weights, float(forecast.get("confidence", 0.95)))
    if "parametric_var_loss" not in forecast or "parametric_cvar_loss" not in forecast:
        raise ValueError("forecast debe proceder de optimize_portfolio_elliptical_cvar")
    losses = -(x @ w)
    var = float(forecast["parametric_var_loss"])
    breaches = losses > var
    tail_losses = losses[breaches]
    return {"n_observations": int(len(losses)), "confidence": float(forecast["confidence"]),
            "forecast_var_loss": var, "forecast_cvar_loss": float(forecast["parametric_cvar_loss"]),
            "realized_breach_rate": float(breaches.mean()),
            "nominal_breach_rate": float(1.0 - forecast["confidence"]),
            "realized_mean_tail_loss": float(tail_losses.mean()) if len(tail_losses) else float("nan"),
            "breach_count": int(breaches.sum()), "realized_losses": losses}
