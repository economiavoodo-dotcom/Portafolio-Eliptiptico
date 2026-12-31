"""Carteras con apalancamiento y costo por plazo, y comparación lado a lado.

Unidades: rendimientos SIMPLES mensuales; tasas anuales en fracción; spread,
slippage y comisión en puntos básicos de ida y vuelta.
El costo único se reparte entre los meses de la operación, por lo que el plazo
cambia las proporciones cuando los costos difieren entre activos.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student_t

from .data.quality import validate_ohlc
from .optimization.mean_variance import (constraints_from_portfolio_config, _bounds,
                                         _feasible, InfeasiblePortfolioError)
from .statistics.returns import close_matrix, calculate_returns

MAX_PORTFOLIOS = 5


def constant_correlation_shrinkage(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) hacia correlación constante. Devuelve (matriz, delta)."""
    x = np.asarray(x, float)
    n, k = x.shape
    if n < 3 or k < 2:
        raise ValueError("Se requieren n>=3 y k>=2")
    y = x - x.mean(0)
    s = y.T @ y / n
    var = np.diag(s)
    if (var <= 1e-20).any():
        raise ValueError("No se permiten activos constantes")
    sd = np.sqrt(var)
    r = s / np.outer(sd, sd)
    rbar = (r.sum() - k) / (k * (k - 1))
    f = rbar * np.outer(sd, sd)
    np.fill_diagonal(f, var)
    pi_mat = (y**2).T @ (y**2) / n - s**2
    theta = (y**3).T @ y / n - var[:, None] * s
    np.fill_diagonal(theta, 0.0)
    rho = np.trace(pi_mat) + rbar * np.sum(np.outer(1 / sd, sd) * theta)
    gamma = np.sum((f - s) ** 2)
    delta = float(np.clip((pi_mat.sum() - rho) / gamma / n, 0, 1)) if gamma > 1e-12 * np.sum(s**2) else 0.0
    cov = delta * f + (1 - delta) * s
    return cov * n / (n - 1), delta


def covariance_for(x: np.ndarray, method: str) -> tuple[np.ndarray, float | None]:
    if method == "constant_correlation":
        cov, delta = constant_correlation_shrinkage(x)
    elif method == "sample":
        if len(x) <= x.shape[1]:
            raise ValueError(f"Covarianza singular: {len(x)} meses para {x.shape[1]} activos. "
                             "Use covariance_estimator: constant_correlation")
        cov, delta = np.cov(x, rowvar=False, ddof=1), None
    else:
        raise ValueError(f"Estimador no soportado: {method}")
    eig = np.linalg.eigvalsh(cov)
    if eig.min() <= eig.max() * 1e-10:
        raise ValueError("La matriz de covarianza es singular o casi singular")
    return cov, delta


def _leverage_settings(p: dict, symbols: list[str]) -> dict:
    lv = p.get("leverage") or {}
    mult = float(lv.get("multiple", 1.0))
    months = float(lv.get("holding_months", 12))
    basis = lv.get("financing_basis", "notional")
    if mult < 1 or months <= 0:
        raise ValueError("leverage.multiple debe ser >=1 y holding_months >0")
    if basis not in {"notional", "borrowed"}:
        raise ValueError("financing_basis debe ser 'notional' (CFD) o 'borrowed'")
    if (mult > 1 or basis == "notional" and lv) and not {"long_rate", "short_rate"} <= set(lv):
        raise ValueError("Con apalancamiento declare long_rate y short_rate (0 si no hay costo)")
    per = lv.get("per_symbol") or {}
    unknown = set(per) - set(symbols)
    if unknown:
        raise ValueError(f"Símbolos desconocidos en leverage.per_symbol: {sorted(unknown)}")
    get = lambda s, key: float(per.get(s, {}).get(key, lv.get(key, 0.0)))
    long_rate = np.array([get(s, "long_rate") for s in symbols])
    short_rate = np.array([get(s, "short_rate") for s in symbols])
    trading = np.array([get(s, "roundtrip_bps") for s in symbols]) / 10_000
    if (trading < 0).any():
        raise ValueError("roundtrip_bps no puede ser negativo")
    if basis == "borrowed" and (np.ptp(long_rate) or np.ptp(short_rate) or p.get("constraints", {}).get("allow_short")):
        raise ValueError("'borrowed' admite solo carteras largas con una tasa única")
    return {"multiple": mult, "months": months, "basis": basis, "long_rate": long_rate,
            "short_rate": short_rate, "trading": trading,
            "margin_rate": lv.get("margin_rate")}


def solve_portfolio(returns: pd.DataFrame, p: dict) -> dict:
    """Optimiza una cartera. Los pesos suman 1 (proporción); la exposición es peso x apalancamiento."""
    symbols = list(returns.columns)
    x = returns.to_numpy(float)
    n, k = x.shape
    c = constraints_from_portfolio_config(p, symbols)
    short = c["allow_short"]
    cfg = p.get("constraints") or {}
    bounds = _bounds(k, cfg.get("min_weight", 0), cfg.get("max_weight", 1), c["asset_bounds"], short)
    groups = c["group_constraints"]
    cov, delta = covariance_for(x, p.get("covariance_estimator", "constant_correlation"))
    mu = x.mean(0)
    lv = _leverage_settings(p, symbols)
    L, T, basis = lv["multiple"], lv["months"], lv["basis"]
    once = lv["trading"] / T                     # costo de entrada/salida por mes
    rf = float(p.get("risk_free_rate", 0.0)) / 12
    if basis == "notional":
        cost_long = lv["long_rate"] / 12 + once
        cost_short = lv["short_rate"] / 12 + once
        hurdle = rf / L
        fixed = 0.0
    else:
        cost_long = cost_short = once
        borrow = lv["long_rate"][0] / 12 * (L - 1)
        hurdle = (borrow + rf) / L
        fixed = borrow

    # variables: parte larga y parte corta de cada peso
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    vb = [(max(a, 0), max(b, 0)) for a, b in zip(lo, hi)]
    if short:
        if (cost_long + cost_short < 0).any():
            raise ValueError("long_rate + short_rate no puede ser negativo para un mismo activo")
        vb += [(max(-b, 0), None if not np.isfinite(a) else max(-a, 0)) for a, b in zip(lo, hi)]
        vb = [(a, None if b is None or not np.isfinite(b) else b) for a, b in vb]
    to_w = (lambda z: z[:k] - z[k:]) if short else (lambda z: z)
    cost = (lambda z: float(cost_long @ z[:k] + cost_short @ z[k:])) if short else (lambda z: float(cost_long @ z))
    cons = [{"type": "eq", "fun": lambda z: to_w(z).sum() - 1}]
    for g in groups:
        ix = g["indices"]
        if np.isfinite(g["min"]):
            cons.append({"type": "ineq", "fun": lambda z, ix=ix, v=g["min"]: to_w(z)[ix].sum() - v})
        if np.isfinite(g["max"]):
            cons.append({"type": "ineq", "fun": lambda z, ix=ix, v=g["max"]: v - to_w(z)[ix].sum()})
    max_gross = p.get("max_gross_exposure")
    if max_gross is not None:
        cons.append({"type": "ineq", "fun": lambda z: float(max_gross) / L - z.sum()})

    w0 = _feasible(bounds, groups, k)
    z0 = np.r_[np.maximum(w0, 0), np.maximum(-w0, 0)] if short else w0
    variance = lambda z: float(to_w(z) @ cov @ to_w(z))
    objective = p.get("objective", "gmvp")
    if objective == "gmvp":
        fun = lambda z: variance(z) * 1e3
    elif objective == "max_sharpe":
        fun = lambda z: -(to_w(z) @ mu - cost(z) - hurdle) / np.sqrt(max(variance(z), 1e-18))
    elif objective == "target_return":
        target = p.get("target_return")
        if target is None:
            raise ValueError("target_return (mensual, neto y apalancado) es obligatorio")
        cons.append({"type": "eq", "fun": lambda z: L * (to_w(z) @ mu - cost(z)) - fixed - float(target)})
        fun = lambda z: variance(z) * 1e3
    else:
        raise ValueError(f"Objetivo no soportado: {objective}")
    res = minimize(fun, z0, method="SLSQP", bounds=vb, constraints=cons,
                   options={"maxiter": 3000, "ftol": 1e-12})
    bad = any(abs(q["fun"](res.x)) > 1e-6 if q["type"] == "eq" else q["fun"](res.x) < -1e-6 for q in cons)
    if not res.success or bad:
        raise InfeasiblePortfolioError(f"No se encontró solución factible: {res.message}")
    w = to_w(res.x)
    w[np.abs(w) < 1e-10] = 0.0

    nu = int(p.get("student_t_df", 5))
    if nu != float(p.get("student_t_df", 5)) or nu <= 2:
        raise ValueError("student_t_df debe ser un entero mayor que 2")
    cost_m = float(cost_long @ np.maximum(w, 0) + cost_short @ np.maximum(-w, 0))
    gross_m = float(L * (w @ mu))
    cost_total = float(L * cost_m + fixed)
    net = gross_m - cost_total
    vol = float(L * np.sqrt(w @ cov @ w))
    var95 = float(-(net + vol * np.sqrt((nu - 2) / nu) * student_t.ppf(0.05, nu)))
    gross_exp = float(L * np.abs(w).sum())
    rate = lv["margin_rate"]
    if rate is not None and not 0 < float(rate) <= 1:
        raise ValueError("margin_rate debe estar en (0, 1]")
    warnings = []
    if objective == "max_sharpe" and net <= rf:
        warnings.append("Ninguna combinación supera el costo: el Sharpe neto no es positivo")
    if rate is not None and gross_exp * float(rate) > 1:
        warnings.append("El margen requerido supera el capital")
    metrics = {
        "objetivo": objective, "estimador": p.get("covariance_estimator", "constant_correlation"),
        "delta": delta, "activos": k, "meses_muestra": n, "apalancamiento": L,
        "plazo_meses": T, "exposicion_bruta": gross_exp,
        "margen_usado": None if rate is None else gross_exp * float(rate),
        "retorno_bruto_mensual": gross_m, "costo_mensual": cost_total,
        "retorno_neto_mensual": net, "costo_del_plazo": cost_total * T,
        "retorno_neto_del_plazo_aprox": net * T, "volatilidad_mensual": vol,
        "VaR95_mensual_t": var95, "sharpe_neto_mensual": (net - rf) / vol,
        "avisos": "; ".join(warnings),
    }
    return {"symbols": symbols, "weights": w, "metrics": metrics}


def drop_incomplete_month(data: pd.DataFrame, today=None) -> pd.DataFrame:
    month = pd.to_datetime(data["date"], utc=True).dt.strftime("%Y-%m")
    now = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="UTC")
    return data[month < now.strftime("%Y-%m")].copy()


def returns_for(data: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Rendimientos simples con casos completos, sin rellenar precios."""
    missing = set(symbols) - set(data["symbol"])
    if missing:
        raise ValueError(f"Sin históricos para: {sorted(missing)}")
    d = data[data["symbol"].isin(symbols)].copy()
    bad = validate_ohlc(d)
    bad = bad[bad["count"] > 0]
    if len(bad):
        raise ValueError(f"Datos inválidos: {bad.to_dict('records')}")
    d["date"] = pd.to_datetime(d["date"], utc=True).dt.strftime("%Y-%m-01")
    if d.duplicated(["symbol", "date"]).any():
        raise ValueError("Hay más de una barra por símbolo y mes")
    prices = close_matrix(d, "close").reindex(columns=symbols)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.asfreq("MS")   # un mes faltante no se convierte en un retorno de dos meses
    return calculate_returns(prices, "simple").dropna(how="any")


def compare_portfolios(data: pd.DataFrame, cfg: dict, portfolio_ids=None) -> dict:
    """Resuelve hasta 5 carteras sobre las mismas fechas."""
    ports = cfg["portfolios"]
    if portfolio_ids:
        by_id = {p["id"]: p for p in ports}
        ports = [by_id[i] for i in portfolio_ids]
    if not 1 <= len(ports) <= MAX_PORTFOLIOS:
        raise ValueError(f"Compare entre 1 y {MAX_PORTFOLIOS} carteras (hay {len(ports)})")
    ids = [p["id"] for p in ports]
    if len(set(ids)) != len(ids):
        raise ValueError("Los id de cartera deben ser únicos")
    universes = {u["id"]: u["symbols"] for u in cfg["universes"]}
    rets = [returns_for(data, universes[p["universe_id"]]) for p in ports]
    common = rets[0].index
    for r in rets[1:]:
        common = common.intersection(r.index)
    if len(common) < 12:
        raise ValueError(f"Solo hay {len(common)} meses comunes; se requieren 12")
    table, weights = {}, {}
    for p, r in zip(ports, rets):
        try:
            out = solve_portfolio(r.loc[common], p)
        except ValueError as exc:
            raise ValueError(f"Cartera '{p['id']}': {exc}") from exc
        table[p["id"]] = out["metrics"]
        weights[p["id"]] = pd.Series(out["weights"], index=out["symbols"])
    return {"table": pd.DataFrame(table), "weights": pd.DataFrame(weights),
            "start": common.min().date(), "end": common.max().date()}


def export_comparison(result: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    result["table"].to_csv(out / "comparacion_metricas.csv")
    result["weights"].to_csv(out / "comparacion_pesos.csv")
    html = (f"<meta charset='utf-8'><h1>Comparación de carteras</h1><p>Muestra común: {result['start']} a "
            f"{result['end']}. Resultados dentro de muestra, no son un pronóstico.</p>"
            f"<h2>Métricas</h2>{result['table'].to_html(na_rep='—')}"
            f"<h2>Proporciones (suman 100%)</h2>{result['weights'].to_html(na_rep='—', float_format='{:.2%}'.format)}")
    path = out / "comparacion.html"
    path.write_text(html, encoding="utf-8")
    return path
