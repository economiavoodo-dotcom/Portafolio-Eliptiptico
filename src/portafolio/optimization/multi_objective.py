"""Optimización multiobjetivo de carteras con rendimientos mensuales observados.

Los retornos se reciben como matriz (meses, activos), en decimales simples.
No se anualizan las entradas; la anualización se aplica únicamente a métricas
informativas de salida. No se relajan restricciones automáticamente.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .mean_variance import _bounds, _groups, _feasible, InfeasiblePortfolioError


def _max_drawdown(returns: np.ndarray) -> float:
    wealth = np.r_[1.0, np.cumprod(1.0 + returns)]
    peaks = np.maximum.accumulate(wealth)
    return float(np.min(wealth / peaks - 1.0))


def _empirical_cvar(losses: np.ndarray, confidence: float) -> tuple[float, float]:
    """VaR y CVaR empíricos; CVaR promedia la cola superior observada."""
    var = float(np.quantile(losses, confidence, method="linear"))
    ordered = np.sort(np.asarray(losses, dtype=float))[::-1]
    tail_mass = (1.0 - confidence) * ordered.size
    full = int(np.floor(tail_mass))
    fraction = tail_mass - full
    total = float(ordered[:full].sum()) if full else 0.0
    if fraction > 1e-12 and full < ordered.size:
        total += fraction * float(ordered[full])
    cvar = total / max(tail_mass, 1e-12)
    return var, float(cvar)


def _validate_returns(monthly_returns) -> np.ndarray:
    x = np.asarray(monthly_returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 12 or x.shape[1] < 2:
        raise ValueError("monthly_returns debe tener al menos 12 meses y 2 activos")
    if not np.isfinite(x).all():
        raise ValueError("monthly_returns contiene valores ausentes o no finitos")
    if np.any(x <= -1.0):
        raise ValueError("Los rendimientos simples mensuales deben ser mayores que -100%")
    if np.any(np.std(x, axis=0, ddof=1) <= 1e-14):
        raise ValueError("No se permiten activos con rendimiento constante")
    return x


def optimize_portfolio_multiobjective(
    monthly_returns,
    *,
    objective: str = "min_cvar",
    confidence: float = 0.95,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    asset_bounds=None,
    group_constraints=None,
    allow_short: bool = False,
    risk_free_rate_monthly: float = 0.0,
    risk_aversion: float = 5.0,
    reference_weights=None,
    turnover_penalty: float = 0.0,
    max_turnover: float | None = None,
    risk_budgets=None,
    periods_per_year: int = 12,
    maxiter: int = 5000,
) -> dict:
    """Optimiza una cartera según un objetivo configurable.

    Objetivos:
      - ``min_cvar``: minimiza CVaR histórico de pérdidas.
      - ``max_diversification``: maximiza el ratio de diversificación.
      - ``risk_parity``: aproxima contribuciones de riesgo a presupuestos dados.
      - ``max_sortino``: maximiza Sortino histórico.
      - ``max_utility``: maximiza media - lambda*varianza - penalización de turnover.

    ``turnover`` usa convención de una vía: 0.5 * sum(abs(w - w_anterior)).
    ``risk_free_rate_monthly`` está expresado por mes, no anual.
    """
    x = _validate_returns(monthly_returns)
    n_obs, n_assets = x.shape
    key = str(objective).strip().lower()
    supported = {"min_cvar", "max_diversification", "risk_parity", "max_sortino", "max_utility"}
    if key not in supported:
        raise ValueError(f"Objetivo no soportado: {objective}. Opciones: {sorted(supported)}")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence debe estar entre 0 y 1")
    if not np.isfinite(risk_free_rate_monthly):
        raise ValueError("risk_free_rate_monthly debe ser finito")
    if not np.isfinite(risk_aversion) or risk_aversion < 0:
        raise ValueError("risk_aversion debe ser finito y no negativo")
    if not np.isfinite(turnover_penalty) or turnover_penalty < 0:
        raise ValueError("turnover_penalty debe ser finito y no negativo")
    if periods_per_year < 1:
        raise ValueError("periods_per_year debe ser positivo")

    mu = x.mean(axis=0)
    cov = np.cov(x, rowvar=False, ddof=1)
    cov = np.atleast_2d((cov + cov.T) / 2.0)
    eig = np.linalg.eigvalsh(cov)
    if eig.min() <= max(1.0, float(np.max(np.abs(eig)))) * 1e-12:
        raise ValueError("Covarianza no definida positiva; revise universo/ventana o use shrinkage")

    bounds = _bounds(n_assets, min_weight, max_weight, asset_bounds, allow_short)
    groups = _groups(group_constraints, n_assets)
    x0 = _feasible(bounds, groups, n_assets)
    if key == "risk_parity":
        equal = np.full(n_assets, 1.0 / n_assets)
        within_bounds = all(lo - 1e-10 <= equal[i] <= hi + 1e-10 for i, (lo, hi) in enumerate(bounds))
        within_groups = all(g["min"] - 1e-10 <= equal[g["indices"]].sum() <= g["max"] + 1e-10 for g in groups)
        if within_bounds and within_groups:
            x0 = equal

    prev = None
    if reference_weights is not None:
        prev = np.asarray(reference_weights, dtype=float)
        if prev.shape != (n_assets,) or not np.isfinite(prev).all():
            raise ValueError("reference_weights debe contener un peso finito por activo")
        if not np.isclose(prev.sum(), 1.0, atol=1e-7):
            raise ValueError("reference_weights debe sumar uno")
    if (turnover_penalty > 0 or max_turnover is not None) and prev is None:
        raise ValueError("Se requieren reference_weights para penalizar/limitar turnover")
    if max_turnover is not None and (not np.isfinite(max_turnover) or max_turnover < 0):
        raise ValueError("max_turnover debe ser finito y no negativo")

    if key in {"risk_parity", "max_diversification"}:
        if allow_short or any(lo < -1e-12 for lo, _ in bounds):
            raise ValueError(f"{key} requiere posiciones largas; no admite pesos negativos")
        budgets = np.ones(n_assets) / n_assets if risk_budgets is None else np.asarray(risk_budgets, float)
        if budgets.shape != (n_assets,) or not np.isfinite(budgets).all() or np.any(budgets <= 0):
            raise ValueError("risk_budgets debe ser positivo y tener un valor por activo")
        budgets = budgets / budgets.sum()
    else:
        budgets = None

    constraints = [{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}]
    for group in groups:
        ix, lo, hi = group["indices"], group["min"], group["max"]
        if np.isfinite(lo):
            constraints.append({"type": "ineq", "fun": lambda w, ix=ix, lo=lo: float(w[ix].sum() - lo)})
        if np.isfinite(hi):
            constraints.append({"type": "ineq", "fun": lambda w, ix=ix, hi=hi: float(hi - w[ix].sum())})
    if max_turnover is not None:
        constraints.append({"type": "ineq", "fun": lambda w: float(max_turnover - 0.5 * np.abs(w - prev).sum())})

    def portfolio_path(w):
        return x @ w

    def variance(w):
        return float(w @ cov @ w)

    def objective_fn(w):
        path = portfolio_path(w)
        turnover = 0.0 if prev is None else 0.5 * float(np.abs(w - prev).sum())
        if key == "min_cvar":
            return _empirical_cvar(-path, confidence)[1]
        if key == "max_diversification":
            denominator = np.sqrt(max(variance(w), 1e-18))
            return -float(np.dot(w, np.sqrt(np.diag(cov))) / denominator)
        if key == "risk_parity":
            marginal = cov @ w
            contributions = w * marginal
            total = max(float(contributions.sum()), 1e-18)
            shares = contributions / total
            return float(np.sum((shares - budgets) ** 2))
        if key == "max_sortino":
            downside = np.minimum(path - risk_free_rate_monthly, 0.0)
            downside_dev = float(np.sqrt(np.mean(downside ** 2)))
            excess = float(path.mean() - risk_free_rate_monthly)
            return -excess / max(downside_dev, 1e-12)
        utility = float(path.mean() - risk_aversion * variance(w) - turnover_penalty * turnover)
        return -utility

    result = minimize(objective_fn, x0, method="SLSQP", bounds=bounds, constraints=constraints,
                      options={"maxiter": int(maxiter), "ftol": 1e-11, "disp": False})
    if not result.success:
        raise InfeasiblePortfolioError(f"No se encontró solución para {key}: {result.message}")
    weights = np.asarray(result.x, float)
    if abs(weights.sum() - 1.0) > 1e-7:
        raise RuntimeError("Los pesos optimizados no suman uno")
    if any(weights[i] < lo - 1e-7 or weights[i] > hi + 1e-7 for i, (lo, hi) in enumerate(bounds)):
        raise RuntimeError("La solución viola límites individuales")

    path = portfolio_path(weights)
    vol_m = float(np.std(path, ddof=1))
    mean_m = float(path.mean())
    downside = np.minimum(path - risk_free_rate_monthly, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    var_loss, cvar_loss = _empirical_cvar(-path, confidence)
    wealth = np.cumprod(1.0 + path)
    geometric_monthly = float(wealth[-1] ** (1.0 / n_obs) - 1.0)
    annualized_return = float((1.0 + geometric_monthly) ** periods_per_year - 1.0)
    annualized_vol = float(vol_m * np.sqrt(periods_per_year))
    sharpe = float((mean_m - risk_free_rate_monthly) / vol_m * np.sqrt(periods_per_year)) if vol_m > 0 else float("nan")
    sortino = float((mean_m - risk_free_rate_monthly) / downside_dev * np.sqrt(periods_per_year)) if downside_dev > 0 else float("nan")
    risk_contrib = weights * (cov @ weights)
    total_var = max(float(weights @ cov @ weights), 1e-18)
    risk_shares = risk_contrib / total_var
    turnover = 0.0 if prev is None else 0.5 * float(np.abs(weights - prev).sum())
    group_exposures = {g["name"]: float(weights[g["indices"]].sum()) for g in groups}
    individual_vols = np.sqrt(np.diag(cov))
    diversification_ratio = float(np.dot(weights, individual_vols) / max(np.sqrt(variance(weights)), 1e-18))

    return {
        "weights": weights,
        "objective": key,
        "objective_value": float(result.fun),
        "n_observations": int(n_obs),
        "n_assets": int(n_assets),
        "expected_return_monthly": mean_m,
        "geometric_return_annualized": annualized_return,
        "volatility_monthly": vol_m,
        "volatility_annualized": annualized_vol,
        "sharpe_annualized": sharpe,
        "sortino_annualized": sortino,
        "variance_monthly": variance(weights),
        "var_loss_historical": var_loss,
        "cvar_loss_historical": cvar_loss,
        "cvar_confidence": confidence,
        "max_drawdown_historical": _max_drawdown(path),
        "skewness_historical": float(np.mean(((path - mean_m) / max(vol_m, 1e-18)) ** 3)),
        "excess_kurtosis_historical": float(np.mean(((path - mean_m) / max(vol_m, 1e-18)) ** 4) - 3.0),
        "diversification_ratio": diversification_ratio,
        "risk_contributions": risk_contrib,
        "risk_contribution_shares": risk_shares,
        "turnover_one_way": turnover,
        "group_exposures": group_exposures,
        "gross_exposure": float(np.abs(weights).sum()),
        "net_exposure": float(weights.sum()),
        "short_exposure": float(np.abs(weights[weights < 0]).sum()),
        "monthly_portfolio_returns": path,
        "converged": bool(result.success),
        "optimizer_message": str(result.message),
    }
