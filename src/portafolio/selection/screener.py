from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

# Fundamental data are snapshots with explicit publication/availability dates.
FUNDAMENTAL_METRICS = (
    "pe_ttm", "pe_forward", "peg", "ev_ebitda", "price_to_sales",
    "price_to_book", "roe", "roa", "roic", "gross_margin", "operating_margin",
    "net_margin", "revenue_growth_yoy", "eps_growth_yoy", "fcf_margin",
    "debt_to_equity", "net_debt_to_ebitda", "interest_coverage", "current_ratio",
)
STATISTICAL_METRICS = (
    "observations", "annualized_geometric_return", "annualized_volatility",
    "annualized_downside_deviation", "max_drawdown", "skewness", "excess_kurtosis",
    "positive_month_fraction", "best_month", "worst_month",
)


@dataclass(frozen=True)
class SelectionResult:
    """Auditable screener output; candidates include rejected rows and reasons."""
    candidates: pd.DataFrame
    selected: pd.DataFrame
    as_of_date: str
    metadata_source: str
    fundamentals_source: str
    returns_source: str


def _date(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def latest_fundamentals_asof(
    fundamentals: pd.DataFrame,
    as_of_date: str | pd.Timestamp,
    *,
    symbol_col: str = "symbol",
    available_col: str = "available_date",
) -> pd.DataFrame:
    """Select the latest known fundamental snapshot per symbol, without look-ahead.

    ``available_date`` means the date the information became publicly available,
    not the fiscal period end. Rows published after the screening date are excluded.
    """
    required = {symbol_col, available_col}
    missing = required.difference(fundamentals.columns)
    if missing:
        raise ValueError(f"Faltan columnas fundamentales obligatorias: {sorted(missing)}")
    data = fundamentals.copy()
    data[available_col] = pd.to_datetime(data[available_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    if data[available_col].isna().any():
        raise ValueError("available_date contiene fechas nulas o inválidas")
    if data[symbol_col].isna().any():
        raise ValueError("fundamentals contiene símbolos nulos")
    cutoff = _date(as_of_date)
    data = data.loc[data[available_col] <= cutoff].copy()
    if data.empty:
        return data
    if data.duplicated([symbol_col, available_col]).any():
        raise ValueError("Hay más de un snapshot por símbolo y available_date; resuelve la ambigüedad en origen")
    return data.sort_values([symbol_col, available_col]).groupby(symbol_col, as_index=False).tail(1).reset_index(drop=True)


def compute_return_statistics(
    returns: pd.DataFrame,
    *,
    periods_per_year: int = 12,
    min_observations: int = 24,
) -> pd.DataFrame:
    """Compute per-instrument statistics from aligned monthly simple returns.

    The input must contain decimal simple returns (e.g. 0.03 = 3%). Missing
    observations are not imputed. A symbol with insufficient observations is
    retained with NaN metrics and its actual observation count.
    """
    if periods_per_year < 1 or min_observations < 2:
        raise ValueError("periods_per_year debe ser positivo y min_observations >= 2")
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns debe ser un DataFrame no vacío de rendimientos")
    if returns.columns.has_duplicates:
        raise ValueError("Hay símbolos duplicados en las columnas de returns")
    numeric = returns.apply(pd.to_numeric, errors="coerce")
    finite_values = numeric.to_numpy(dtype=float)
    if np.isinf(finite_values).any():
        raise ValueError("returns contiene valores infinitos; corrige la fuente antes del análisis")
    out: list[dict[str, Any]] = []
    for symbol in numeric.columns:
        x = numeric[symbol].dropna().astype(float)
        row: dict[str, Any] = {"symbol": symbol, "observations": int(x.size)}
        for metric in STATISTICAL_METRICS:
            if metric != "observations":
                row[metric] = np.nan
        if x.size >= min_observations:
            if (x <= -1).any():
                raise ValueError(f"{symbol}: rendimiento simple <= -100%; no se puede calcular riqueza geométrica")
            wealth = (1.0 + x).cumprod()
            peak = wealth.cummax()
            drawdown = wealth / peak - 1.0
            row.update({
                "annualized_geometric_return": float(wealth.iloc[-1] ** (periods_per_year / x.size) - 1.0),
                "annualized_volatility": float(x.std(ddof=1) * np.sqrt(periods_per_year)),
                "annualized_downside_deviation": float(np.sqrt(np.mean(np.minimum(x.to_numpy(), 0.0) ** 2)) * np.sqrt(periods_per_year)),
                "max_drawdown": float(drawdown.min()),
                "skewness": (float(skew(x, bias=False)) if x.size >= 3 and x.std(ddof=1) > 1e-12 else np.nan),
                "excess_kurtosis": (float(kurtosis(x, fisher=True, bias=False)) if x.size >= 4 and x.std(ddof=1) > 1e-12 else np.nan),
                "positive_month_fraction": float((x > 0).mean()),
                "best_month": float(x.max()),
                "worst_month": float(x.min()),
            })
        out.append(row)
    return pd.DataFrame(out)


def _apply_filters(frame: pd.DataFrame, filters: dict[str, Any], missing_policy: str) -> tuple[pd.Series, pd.Series]:
    passed = pd.Series(True, index=frame.index)
    reasons = pd.Series("", index=frame.index, dtype=object)
    for column, rule in filters.items():
        if column not in frame.columns:
            raise ValueError(f"El filtro solicita una columna inexistente: {column}")
        if isinstance(rule, dict) and ("min" in rule or "max" in rule):
            values = pd.to_numeric(frame[column], errors="coerce")
            missing = values.isna()
            if missing_policy == "error" and missing.any():
                raise ValueError(f"Hay valores faltantes en la métrica filtrada {column}")
            ok = pd.Series(True, index=frame.index)
            if "min" in rule:
                ok &= values >= float(rule["min"])
            if "max" in rule:
                ok &= values <= float(rule["max"])
            if missing_policy == "allow":
                ok |= missing
            passed &= ok
            reasons.loc[~ok] = reasons.loc[~ok].map(lambda s, col=column: (s + ";" if s else "") + f"{col}: fuera de umbral o faltante")
        else:
            allowed = rule if isinstance(rule, (list, tuple, set)) else [rule]
            ok = frame[column].isin(list(allowed))
            passed &= ok
            reasons.loc[~ok] = reasons.loc[~ok].map(lambda s, col=column: (s + ";" if s else "") + f"{col}: no coincide")
    return passed, reasons


def build_selection_universe(
    instrument_master: pd.DataFrame,
    fundamentals: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    as_of_date: str | pd.Timestamp,
    sectors: list[str] | None = None,
    industries: list[str] | None = None,
    fundamental_filters: dict[str, dict[str, float]] | None = None,
    statistical_filters: dict[str, dict[str, float]] | None = None,
    ranking_weights: dict[str, float] | None = None,
    ranking_directions: dict[str, str] | None = None,
    missing_policy: str = "exclude",
    min_observations: int = 24,
    periods_per_year: int = 12,
    top_n: int | None = None,
    metadata_source: str = "user/provider supplied",
    fundamentals_source: str = "user/provider supplied",
    returns_source: str = "MT5 MN1",
) -> SelectionResult:
    """Join classification, point-in-time fundamentals and monthly statistics.

    Ranking is a weighted average of cross-sectional percentile ranks. It is a
    screening score, not an expected return or an optimizer objective.
    """
    if missing_policy not in {"exclude", "allow", "error"}:
        raise ValueError("missing_policy debe ser exclude, allow o error")
    if top_n is not None and top_n < 1:
        raise ValueError("top_n debe ser >= 1")
    if "symbol" not in instrument_master or instrument_master["symbol"].isna().any():
        raise ValueError("instrument_master requiere columna symbol sin nulos")
    if instrument_master["symbol"].duplicated().any():
        raise ValueError("instrument_master debe tener un único registro por símbolo")
    for col in ("sector", "industry"):
        if col not in instrument_master.columns:
            raise ValueError(f"instrument_master requiere columna {col}")

    cutoff = _date(as_of_date)
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns debe tener DatetimeIndex para aplicar el corte temporal sin look-ahead")
    return_dates = returns.index
    if return_dates.tz is not None:
        return_dates = return_dates.tz_convert("UTC").tz_localize(None)
    returns_point_in_time = returns.copy()
    returns_point_in_time.index = return_dates
    returns_point_in_time = returns_point_in_time.loc[returns_point_in_time.index.normalize() <= cutoff].sort_index()
    if returns_point_in_time.empty:
        raise ValueError("No hay rendimientos disponibles en o antes de as_of_date")
    if returns_point_in_time.index.to_period("M").duplicated().any():
        raise ValueError("returns contiene más de una observación por mes; se requiere frecuencia mensual MN1")
    matching_symbols = returns_point_in_time.columns.intersection(instrument_master["symbol"])
    if len(matching_symbols) == 0:
        raise ValueError("No hay símbolos en común entre instrument_master y returns")
    f = latest_fundamentals_asof(fundamentals, cutoff)
    stats = compute_return_statistics(returns_point_in_time.loc[:, matching_symbols],
                                      periods_per_year=periods_per_year,
                                      min_observations=min_observations)
    frame = instrument_master.copy().merge(f, on="symbol", how="left", validate="one_to_one", suffixes=("", "_fund"))
    frame = frame.merge(stats, on="symbol", how="left", validate="one_to_one")

    sector_ok = frame["sector"].isin(sectors) if sectors else pd.Series(True, index=frame.index)
    industry_ok = frame["industry"].isin(industries) if industries else pd.Series(True, index=frame.index)
    frame["selection_score"] = np.nan
    weights = ranking_weights or {}
    directions = ranking_directions or {}
    if any((not np.isfinite(float(w)) or float(w) < 0) for w in weights.values()) or (weights and sum(weights.values()) <= 0):
        raise ValueError("Los pesos de ranking deben ser finitos, no negativos y sumar más de cero")
    for metric, direction in directions.items():
        if direction not in {"higher", "lower"}:
            raise ValueError(f"Dirección inválida para {metric}: usa higher o lower")
    if weights:
        score_parts, score_weights = [], []
        for metric, weight in weights.items():
            if metric not in frame.columns:
                raise ValueError(f"Métrica de ranking inexistente: {metric}")
            if metric not in directions:
                raise ValueError(f"Falta ranking_directions para {metric}")
            values = pd.to_numeric(frame[metric], errors="coerce")
            rank = values.rank(pct=True, ascending=(directions[metric] == "higher"), na_option="keep")
            score_parts.append(rank * float(weight))
            score_weights.append(pd.Series(float(weight), index=frame.index).where(rank.notna(), 0.0))
        numerator = pd.concat(score_parts, axis=1).sum(axis=1, min_count=1)
        denominator = pd.concat(score_weights, axis=1).sum(axis=1)
        frame["selection_score"] = numerator / denominator.replace(0, np.nan)

    f_ok, f_reasons = _apply_filters(frame, fundamental_filters or {}, missing_policy)
    s_ok, s_reasons = _apply_filters(frame, statistical_filters or {}, missing_policy)
    frame["eligible"] = sector_ok & industry_ok & f_ok & s_ok
    frame["rejection_reason"] = ""
    conditions = [
        (~sector_ok, "sector: no coincide"), (~industry_ok, "industry: no coincide"),
        (~f_ok, f_reasons), (~s_ok, s_reasons),
    ]
    for mask, reason in conditions:
        if isinstance(reason, str):
            frame.loc[mask, "rejection_reason"] = frame.loc[mask, "rejection_reason"].map(lambda s, r=reason: (s + ";" if s else "") + r)
        else:
            frame.loc[mask, "rejection_reason"] = frame.loc[mask, "rejection_reason"] + reason.loc[mask].map(lambda s: (s + ";") if s else "")
    selected = frame.loc[frame["eligible"]].copy()
    if weights:
        selected = selected.sort_values(["selection_score", "symbol"], ascending=[False, True], na_position="last")
    else:
        selected = selected.sort_values("symbol")
    if top_n is not None:
        selected = selected.head(top_n)
    return SelectionResult(
        candidates=frame.sort_values("symbol").reset_index(drop=True),
        selected=selected.reset_index(drop=True),
        as_of_date=cutoff.date().isoformat(),
        metadata_source=metadata_source,
        fundamentals_source=fundamentals_source,
        returns_source=returns_source,
    )
