from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
import math

import numpy as np


@dataclass(frozen=True)
class ExecutionCostModel:
    """Costos explícitos sobre notional negociado; tasas en puntos básicos."""
    spread_bps: float = 0.0
    slippage_bps: float = 0.0
    commission_bps: float = 0.0
    fixed_commission_per_order: float = 0.0
    orders: int = 0
    long_financing_annual: float = 0.0
    short_financing_annual: float = 0.0
    financing_days: float = 0.0

    def __post_init__(self):
        for name in ("spread_bps", "slippage_bps", "commission_bps", "fixed_commission_per_order",
                     "orders", "long_financing_annual", "short_financing_annual", "financing_days"):
            value = getattr(self, name)
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} debe ser finito y no negativo")


def estimate_execution_costs(
    traded_notional: float,
    *,
    long_exposure: float = 0.0,
    short_exposure: float = 0.0,
    model: ExecutionCostModel,
) -> dict[str, float]:
    """Estima costos monetarios. Notional/exposiciones se expresan en moneda de cuenta.

    spread_bps es el costo total estimado de cruzar bid/ask (no medio-spread).
    No usarlo si los precios de ejecución ya incorporan el spread.
    """
    vals = (traded_notional, long_exposure, short_exposure)
    if any(not math.isfinite(float(x)) or x < 0 for x in vals):
        raise ValueError("Notionales y exposiciones deben ser finitos y no negativos")
    traded = float(traded_notional)
    spread = traded * model.spread_bps / 10_000
    slippage = traded * model.slippage_bps / 10_000
    commission = traded * model.commission_bps / 10_000 + model.fixed_commission_per_order * model.orders
    financing_long = long_exposure * model.long_financing_annual * model.financing_days / 365
    financing_short = short_exposure * model.short_financing_annual * model.financing_days / 365
    total = spread + slippage + commission + financing_long + financing_short
    return {
        "spread": spread, "slippage": slippage, "commission": commission,
        "financing_long": financing_long, "financing_short": financing_short,
        "total": total,
    }


def estimate_margin(
    notionals: Mapping[str, float],
    *,
    margin_rates: Mapping[str, float] | None = None,
    leverage: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Calcula margen requerido por símbolo con tasa directa o apalancamiento.

    margin_rates son fracciones del notional (p.ej. 0.10 = 10%).
    leverage es múltiplo (p.ej. 10 = 10:1). Debe existir exactamente una
    especificación para cada símbolo; no se infieren valores del broker.
    """
    margin_rates = dict(margin_rates or {})
    leverage = dict(leverage or {})
    result: dict[str, float] = {}
    for symbol, notional in notionals.items():
        if not math.isfinite(float(notional)) or notional < 0:
            raise ValueError(f"Notional inválido para {symbol}")
        has_rate, has_lev = symbol in margin_rates, symbol in leverage
        if has_rate == has_lev:
            raise ValueError(f"{symbol}: indique exactamente margin_rate o leverage")
        if has_rate:
            rate = float(margin_rates[symbol])
            if not 0 < rate <= 1:
                raise ValueError(f"margin_rate inválida para {symbol}")
        else:
            lev = float(leverage[symbol])
            if not math.isfinite(lev) or lev <= 0:
                raise ValueError(f"leverage inválido para {symbol}")
            rate = 1.0 / lev
        result[symbol] = float(notional) * rate
    return {"by_symbol": result, "total_margin": float(sum(result.values()))}


def exposure_report(
    weights: Mapping[str, float],
    *,
    max_gross: float | None = None,
    net_bounds: tuple[float, float] | None = None,
    max_short: float | None = None,
    asset_abs_max: Mapping[str, float] | None = None,
    margin_fraction: float | None = None,
    max_margin_fraction: float | None = None,
) -> dict:
    """Resume exposiciones y valida límites; pesos negativos representan cortos."""
    w = {str(k): float(v) for k, v in weights.items()}
    if not w or any(not math.isfinite(v) for v in w.values()):
        raise ValueError("weights debe contener pesos finitos")
    gross = sum(abs(v) for v in w.values())
    net = sum(w.values())
    short = sum(-v for v in w.values() if v < 0)
    violations = []
    if max_gross is not None and gross > max_gross + 1e-9:
        violations.append(f"gross_exposure {gross:.8g} > {max_gross:.8g}")
    if net_bounds is not None and not (net_bounds[0] - 1e-9 <= net <= net_bounds[1] + 1e-9):
        violations.append(f"net_exposure {net:.8g} fuera de {net_bounds}")
    if max_short is not None and short > max_short + 1e-9:
        violations.append(f"short_exposure {short:.8g} > {max_short:.8g}")
    for symbol, limit in (asset_abs_max or {}).items():
        if abs(w.get(symbol, 0.0)) > limit + 1e-9:
            violations.append(f"|weight[{symbol}]| excede {limit:.8g}")
    if margin_fraction is not None and max_margin_fraction is not None and margin_fraction > max_margin_fraction + 1e-9:
        violations.append(f"margin_fraction {margin_fraction:.8g} > {max_margin_fraction:.8g}")
    return {"gross_exposure": gross, "net_exposure": net, "short_exposure": short,
            "margin_fraction": margin_fraction, "within_limits": not violations, "violations": violations}
