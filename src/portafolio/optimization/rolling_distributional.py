"""Backtest rolling OOS de modelos distributivos con costes explícitos.

Cada cartera se estima solo con una ventana histórica anterior y se mantiene
un mes. Todas las familias comparten fechas OOS. Costes en bps sobre turnover
unidireccional; financiación larga anual se prorratea por mes. No se infieren
costes del broker.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .asymmetric_risk import optimize_portfolio_skew_normal_cvar
from .distributional_risk import optimize_portfolio_elliptical_cvar
from .execution import ExecutionCostModel, estimate_execution_costs


def rolling_distributional_backtest(
    monthly_returns,
    *,
    model_families=("normal", "student_t", "skew_normal"),
    window: int = 60,
    final_holdout_months: int = 12,
    confidence: float = 0.95,
    student_t_df: float = 5.0,
    dates=None,
    initial_weights=None,
    cost_model: ExecutionCostModel | None = None,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    asset_bounds=None,
    group_constraints=None,
) -> dict[str, pd.DataFrame]:
    """Compara modelos mediante reoptimización mensual y rendimiento neto OOS.

    ``monthly_returns`` contiene rendimientos simples (meses x activos). Los
    costes variables se aplican al turnover de una vía. La financiación larga
    se calcula sobre exposición larga y días equivalentes a un mes. El valor
    nocional inicial se normaliza a 1; comisiones fijas se interpretan en esa
    misma unidad de cuenta.
    """
    x = np.asarray(monthly_returns, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all() or np.any(x <= -1):
        raise ValueError("monthly_returns debe ser una matriz finita válida (meses x activos), con retornos > -100%")
    if not isinstance(window, int) or window < 36:
        raise ValueError("window debe ser un entero >=36")
    if not isinstance(final_holdout_months, int) or final_holdout_months < 0:
        raise ValueError("final_holdout_months debe ser un entero no negativo")
    if x.shape[0] <= window + final_holdout_months:
        raise ValueError("Se requieren observaciones posteriores a la ventana y al holdout final reservado")
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1")
    if not np.isfinite(student_t_df) or student_t_df <= 2:
        raise ValueError("student_t_df debe ser >2")
    families = tuple(dict.fromkeys(str(v).lower() for v in model_families))
    allowed = {"normal", "student_t", "skew_normal"}
    if not families or set(families) - allowed:
        raise ValueError(f"model_families debe contener elementos de {sorted(allowed)}")
    if "skew_normal" in families and window < 36:
        raise ValueError("skew_normal requiere ventana mínima de 36 meses")
    idx = pd.RangeIndex(x.shape[0]) if dates is None else pd.Index(dates)
    if len(idx) != x.shape[0] or pd.Index(idx).has_duplicates:
        raise ValueError("dates debe tener una fecha/etiqueta única por observación")
    costs = cost_model or ExecutionCostModel()
    prev0 = np.full(x.shape[1], 1.0 / x.shape[1]) if initial_weights is None else np.asarray(initial_weights, float)
    if prev0.shape != (x.shape[1],) or not np.isfinite(prev0).all() or not np.isclose(prev0.sum(), 1.0, atol=1e-7):
        raise ValueError("initial_weights debe ser finito, tener un peso por activo y sumar uno")

    records: list[dict] = []
    weights_records: list[dict] = []
    for family in families:
        previous = prev0.copy()
        for test_i in range(window, len(x)):
            train = x[test_i-window:test_i]
            realized = x[test_i]
            try:
                if family == "skew_normal":
                    fit = optimize_portfolio_skew_normal_cvar(
                        train, confidence=confidence, min_weight=min_weight, max_weight=max_weight,
                        asset_bounds=asset_bounds, group_constraints=group_constraints)
                    var_forecast = float(fit["parametric_var_loss"])
                    cvar_forecast = float(fit["parametric_cvar_loss"])
                else:
                    fit = optimize_portfolio_elliptical_cvar(
                        train, family=family, confidence=confidence, student_t_df=student_t_df,
                        min_weight=min_weight, max_weight=max_weight,
                        asset_bounds=asset_bounds, group_constraints=group_constraints)
                    var_forecast = float(fit["parametric_var_loss"])
                    cvar_forecast = float(fit["parametric_cvar_loss"])
            except Exception as exc:
                raise RuntimeError(
                    f"Falló el ajuste {family} en fecha OOS {idx[test_i]} con ventana [{idx[test_i-window]}, {idx[test_i-1]}]: {exc}"
                ) from exc
            weights = np.asarray(fit["weights"], dtype=float)
            turnover = 0.5 * float(np.abs(weights - previous).sum())
            long_exposure = float(np.maximum(weights, 0.0).sum())
            short_exposure = float(np.maximum(-weights, 0.0).sum())
            cost = estimate_execution_costs(
                turnover, long_exposure=long_exposure, short_exposure=short_exposure,
                model=ExecutionCostModel(
                    spread_bps=costs.spread_bps, slippage_bps=costs.slippage_bps,
                    commission_bps=costs.commission_bps,
                    fixed_commission_per_order=costs.fixed_commission_per_order,
                    orders=int(np.count_nonzero(np.abs(weights - previous) > 1e-10)),
                    long_financing_annual=costs.long_financing_annual,
                    short_financing_annual=costs.short_financing_annual,
                    financing_days=365.25 / 12.0,
                ),
            )
            gross_return = float(realized @ weights)
            net_return = gross_return - float(cost["total"])
            realized_loss = -gross_return
            segment = "final_holdout" if final_holdout_months and test_i >= len(x) - final_holdout_months else "rolling_validation"
            records.append({
                "date": idx[test_i], "evaluation_segment": segment, "model": family, "gross_return": gross_return,
                "net_return": net_return, "turnover_one_way": turnover,
                "transaction_cost": float(cost["spread"] + cost["slippage"] + cost["commission"]),
                "financing_cost": float(cost["financing_long"] + cost["financing_short"]),
                "total_cost": float(cost["total"]), "forecast_var_loss": var_forecast,
                "forecast_cvar_loss": cvar_forecast, "realized_gross_loss": realized_loss,
                "realized_net_loss": -net_return,
                "fitted_mean_monthly": float(fit.get("expected_return_monthly", np.mean(train @ weights))),
                "fitted_volatility_monthly": float(fit.get("volatility_monthly", np.std(train @ weights, ddof=1))),
                "skew_shape": float(fit.get("shape", np.nan)),
                "var_breach_gross": bool(realized_loss > var_forecast),
                "window_start": idx[test_i-window], "window_end": idx[test_i-1],
            })
            weight_row = {"date": idx[test_i], "model": family}
            weight_row.update({f"asset_{j}": float(v) for j, v in enumerate(weights)})
            weights_records.append(weight_row)
            previous = weights.copy()

    detail = pd.DataFrame.from_records(records)
    summary_rows = []
    for family, frame in detail.groupby("model", sort=False):
        r = frame["net_return"].to_numpy(float)
        wealth = np.r_[1.0, np.cumprod(1.0 + r)]
        drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
        total_return = float(wealth[-1] - 1.0)
        n = len(r)
        annualized_geo = float(wealth[-1] ** (12.0 / n) - 1.0) if wealth[-1] > 0 else float("nan")
        summary_rows.append({
            "model": family, "oos_months": n, "total_net_return": total_return,
            "annualized_geometric_return": annualized_geo,
            "annualized_volatility": float(np.std(r, ddof=1) * np.sqrt(12.0)) if n > 1 else float("nan"),
            "max_drawdown": float(np.min(drawdown)),
            "average_monthly_turnover": float(frame["turnover_one_way"].mean()),
            "cumulative_cost": float(frame["total_cost"].sum()),
            "var_breach_rate_gross": float(frame["var_breach_gross"].mean()),
            "nominal_var_breach_rate": float(1.0-confidence),
            "average_realized_tail_loss_on_breaches": float(frame.loc[frame["var_breach_gross"], "realized_gross_loss"].mean()) if frame["var_breach_gross"].any() else float("nan"),
            "average_forecast_cvar": float(frame["forecast_cvar_loss"].mean()),
        })
    summary = pd.DataFrame(summary_rows).set_index("model")
    segment_rows = []
    for (family, segment), frame in detail.groupby(["model", "evaluation_segment"], sort=False):
        r = frame["net_return"].to_numpy(float)
        wealth = np.r_[1.0, np.cumprod(1.0 + r)]
        dd = wealth / np.maximum.accumulate(wealth) - 1.0
        segment_rows.append({
            "model": family, "evaluation_segment": segment, "oos_months": len(r),
            "total_net_return": float(wealth[-1] - 1.0),
            "annualized_geometric_return": float(wealth[-1] ** (12.0 / len(r)) - 1.0) if wealth[-1] > 0 else float("nan"),
            "max_drawdown": float(np.min(dd)), "var_breach_rate_gross": float(frame["var_breach_gross"].mean()),
            "average_turnover": float(frame["turnover_one_way"].mean()),
            "cumulative_cost": float(frame["total_cost"].sum()),
        })
    segment_summary = pd.DataFrame(segment_rows).set_index(["model", "evaluation_segment"])
    weights_frame = pd.DataFrame.from_records(weights_records)
    asset_columns = [c for c in weights_frame.columns if c.startswith("asset_")]
    stability_rows = []
    for family, frame in weights_frame.groupby("model", sort=False):
        for col in asset_columns:
            vals = frame[col].to_numpy(float)
            stability_rows.append({"model": family, "asset": col, "mean_weight": float(vals.mean()),
                                   "std_weight": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                                   "min_weight": float(vals.min()), "max_weight": float(vals.max())})
    weight_stability = pd.DataFrame(stability_rows).set_index(["model", "asset"])
    parameter_stability = detail.groupby("model", sort=False).agg(
        fitted_mean_monthly_mean=("fitted_mean_monthly", "mean"),
        fitted_mean_monthly_std=("fitted_mean_monthly", "std"),
        fitted_volatility_monthly_mean=("fitted_volatility_monthly", "mean"),
        fitted_volatility_monthly_std=("fitted_volatility_monthly", "std"),
        skew_shape_mean=("skew_shape", "mean"), skew_shape_std=("skew_shape", "std"),
        forecast_var_std=("forecast_var_loss", "std"), forecast_cvar_std=("forecast_cvar_loss", "std"),
    )
    return {"summary": summary, "segment_summary": segment_summary, "monthly": detail,
            "weights": weights_frame, "weight_stability": weight_stability,
            "parameter_stability": parameter_stability,
            "methodology": pd.DataFrame([{
                "window_months": window, "final_holdout_months": final_holdout_months,
                "confidence": confidence, "student_t_df": student_t_df,
                "oos_start": detail.date.min(), "oos_end": detail.date.max(),
                "cost_convention": "bps sobre turnover de una vía; financiación larga anual prorrateada por mes; NAV inicial normalizado a 1",
                "comparison": "todas las familias usan exactamente las mismas fechas OOS",
                "holdout_policy": "los últimos final_holdout_months se reportan por separado; no deben usarse para elegir el modelo",
            }])}
