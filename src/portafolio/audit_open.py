"""Auditoría de posiciones abiertas desde reportes Excel de MetaTrader 5.

Lee el reporte estándar ``ReportTrade-*.xlsx`` (pestaña Operaciones -> Guardar
informe) de forma 100% local y calcula:
- Exposición real en USD (larga, corta, neta y solapada/hedge) por activo.
- Apalancamiento natural real (nocional bruto / equity y proyectado con órdenes
  pendientes).
- Coste estimado de financiación/swap mensual y anual, y fuga por modo Hedge.
- Alertas claras de concentración y posiciones sin Stop Loss.
- Opcionalmente, volatilidad mensual y VaR/CVaR 95% (normal y Student-t) de la
  cartera abierta real si se proporcionan históricos MN1 descargados de MT5.
"""
from __future__ import annotations

from datetime import datetime
import html
from pathlib import Path
from typing import Mapping

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import norm, t as student_t


def _parse_float(value) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value) if np.isfinite(value) else None
    text = str(value).strip().replace(",", "").replace(" ", "")
    if not text:
        return None
    try:
        out = float(text)
    except ValueError:
        return None
    return out if np.isfinite(out) else None


def _parse_unfilled_volume(value) -> float:
    """Convierte cadenas MT5 como '2 / 0' en volumen pendiente (2.0)."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return max(float(value), 0.0)
    text = str(value).strip()
    if "/" in text:
        parts = [p.strip() for p in text.split("/", 1)]
        total = _parse_float(parts[0]) or 0.0
        filled = _parse_float(parts[1]) or 0.0
        return max(total - filled, 0.0)
    return max(_parse_float(text) or 0.0, 0.0)


def _parse_dt(value) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if value is None:
        return None
    text = str(value).strip()
    for fmt in ("%Y.%m.%d %H:%M:%S", "%Y.%m.%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _infer_fx_rates(rows: list[tuple], overrides: Mapping[str, float] | None = None) -> tuple[dict[str, float], list[str]]:
    """Extrae factores de conversión a USD desde la tabla Exposure del reporte MT5."""
    rates: dict[str, float] = {}
    notes: list[str] = []
    in_exposure = False
    for row in rows:
        label = str(row[2]).strip() if len(row) > 2 and row[2] is not None else ""
        if label == "Exposure":
            in_exposure = True
            continue
        if in_exposure and label == "Assets":
            continue
        if in_exposure:
            if not label:
                continue
            if label == "USD":
                break
            rate = _parse_float(row[6]) if len(row) > 6 else None
            margin_usd = _parse_float(row[8]) if len(row) > 8 else None
            if rate is not None and margin_usd is not None and margin_usd > 0 and 0.001 < rate < 20.0:
                rates[label] = rate
            elif rate is not None and (rate >= 20.0 or rate <= 0.001):
                notes.append(f"{label}: tasa Exposure ({rate:g}) ignorada por no ser un tipo FX razonable; se usó 1.0 USD.")
    if overrides:
        for sym, val in overrides.items():
            fval = float(val)
            if not np.isfinite(fval) or fval <= 0:
                raise ValueError(f"Tipo FX inválido para {sym}: {val}")
            rates[str(sym)] = fval
    return rates, notes


def parse_mt5_open_report(
    report_path: str | Path,
    *,
    fx_rates: Mapping[str, float] | None = None,
) -> dict:
    """Lee un archivo ``ReportTrade-*.xlsx`` de MetaTrader 5."""
    path = Path(report_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        rows = [tuple(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()

    if not rows:
        raise ValueError("El archivo Excel está vacío.")
    title = str(rows[0][0] or "").strip()
    if "Trade History" in title or "Historial" in title:
        raise ValueError(
            "Este archivo parece ser el historial cerrado (ReportHistory). "
            "Para auditar tu cartera abierta exporta el reporte de operaciones abiertas (ReportTrade-*.xlsx)."
        )

    account: dict[str, object] = {}
    report_dt: datetime | None = None
    for row in rows[:8]:
        k = str(row[0] or "").strip().rstrip(":")
        val = next((x for x in row[1:] if x is not None), None)
        if k == "Date":
            report_dt = _parse_dt(val)
            account["report_date"] = str(val)
        elif k in {"Account", "Company"}:
            account[k.lower()] = str(val) if val is not None else ""

    # Buscar Balance, Equity, Margin, Free Margin, Floating P/L, Margin Level
    for row in rows:
        for col_idx in (0, 6):
            if len(row) <= col_idx:
                continue
            key = str(row[col_idx] or "").strip().rstrip(":")
            if key not in {"Balance", "Credit Facility", "Floating P/L", "Equity", "Free Margin", "Margin", "Margin Level"}:
                continue
            val = next((_parse_float(x) for x in row[col_idx + 1:col_idx + 5] if x is not None), None)
            if val is not None:
                norm_key = key.lower().replace(" ", "_").replace("/", "")
                account[norm_key] = val

    fx_map, fx_notes = _infer_fx_rates(rows, overrides=fx_rates)

    section = None
    positions_records: list[dict] = []
    orders_records: list[dict] = []
    for row in rows:
        first = str(row[0] or "").strip() if len(row) > 0 and row[0] is not None else ""
        if first in {"Positions", "Orders", "Balance:"}:
            section = first if first in {"Positions", "Orders"} else None
            continue
        if section == "Positions":
            if not first or first == "Symbol":
                continue
            sym = first
            side = str(row[3] or "").strip().lower() if len(row) > 3 else ""
            if side not in {"buy", "sell"}:
                continue
            open_dt = _parse_dt(row[2]) if len(row) > 2 else None
            vol = _parse_float(row[4]) or 0.0
            open_price = _parse_float(row[5]) or 0.0
            sl = _parse_float(row[6]) if len(row) > 6 else None
            tp = _parse_float(row[7]) if len(row) > 7 else None
            market_price = _parse_float(row[8]) if len(row) > 8 else open_price
            swap = _parse_float(row[9]) or 0.0 if len(row) > 9 else 0.0
            profit = _parse_float(row[10]) or 0.0 if len(row) > 10 else 0.0
            fx = float(fx_map.get(sym, 1.0))
            notional_usd = vol * market_price * fx
            days = (
                max((report_dt - open_dt).total_seconds() / 86400.0, 0.0)
                if report_dt is not None and open_dt is not None
                else np.nan
            )
            positions_records.append({
                "symbol": sym,
                "position_id": row[1],
                "open_time": open_dt,
                "side": side,
                "volume": vol,
                "open_price": open_price,
                "sl": sl,
                "tp": tp,
                "market_price": market_price,
                "fx_rate": fx,
                "notional_usd": notional_usd,
                "days_open": days,
                "swap": swap,
                "floating_pnl": profit,
                "has_sl": sl is not None and sl > 0,
            })
        elif section == "Orders":
            if not first or first == "Symbol":
                continue
            sym = first
            order_type = str(row[3] or "").strip().lower() if len(row) > 3 else ""
            if not order_type:
                continue
            unfilled = _parse_unfilled_volume(row[4] if len(row) > 4 else None)
            order_price = _parse_float(row[5]) or 0.0
            market_price = _parse_float(row[8]) or order_price
            fx = float(fx_map.get(sym, 1.0))
            orders_records.append({
                "symbol": sym,
                "order_id": row[1],
                "open_time": _parse_dt(row[2]) if len(row) > 2 else None,
                "order_type": order_type,
                "pending_volume": unfilled,
                "order_price": order_price,
                "market_price": market_price,
                "fx_rate": fx,
                "pending_notional_usd": unfilled * order_price * fx,
                "state": str(row[9] or "").strip() if len(row) > 9 else "",
            })

    positions = pd.DataFrame.from_records(positions_records)
    orders = pd.DataFrame.from_records(orders_records)
    if positions.empty:
        raise ValueError("No se encontraron posiciones abiertas en el reporte Excel.")
    return {"account": account, "positions": positions, "orders": orders, "fx_rates": fx_map, "notes": fx_notes}


def _estimate_side_rate(sub: pd.DataFrame, *, min_rate_days: float, fallback: float) -> tuple[float, str]:
    """Tasa anualizada de financiación (positiva = coste, negativa = crédito)."""
    if sub.empty:
        return 0.0, "sin_exposicion"
    usable = sub.loc[sub["days_open"].notna() & (sub["days_open"] >= min_rate_days) & (sub["notional_usd"] > 0)]
    if not usable.empty:
        annualized_cost = float(((-usable["swap"]) * (365.0 / usable["days_open"])).sum())
        notional = float(usable["notional_usd"].sum())
        return annualized_cost / notional, "estimada_reporte"
    return fallback, "referencia_cartera"


def _compute_open_risk(
    by_symbol: pd.DataFrame,
    equity: float,
    returns_df: pd.DataFrame,
    *,
    student_t_df: float = 5.0,
) -> dict:
    """Calcula volatilidad, VaR/CVaR 95% y correlaciones reales de la cartera abierta."""
    if not np.isfinite(student_t_df) or student_t_df <= 2.0:
        raise ValueError("student_t_df debe ser > 2")
    open_symbols = by_symbol["symbol"].tolist()
    available = [s for s in open_symbols if s in returns_df.columns]
    missing = [s for s in open_symbols if s not in returns_df.columns]
    if len(available) < 2:
        return {
            "available": False,
            "missing_symbols": missing,
            "message": "Se necesitan históricos MN1 de al menos 2 símbolos abiertos para estimar riesgo y correlación.",
        }
    aligned = returns_df[available].dropna(how="any")
    if len(aligned) < 12:
        return {
            "available": False,
            "missing_symbols": missing,
            "message": f"Solo hay {len(aligned)} meses comunes; se requieren al menos 12.",
        }
    net_map = by_symbol.set_index("symbol")["net_notional_usd"]
    net_vec = np.array([float(net_map[s]) for s in available], dtype=float)
    exposure_weights = net_vec / equity  # Exposición neta respecto al equity real (incluye apalancamiento natural)
    cov = np.cov(aligned.to_numpy(float), rowvar=False, ddof=1)
    port_var = float(exposure_weights @ cov @ exposure_weights)
    port_vol_m = float(np.sqrt(max(port_var, 0.0)))
    port_mean_m = float(exposure_weights @ aligned.mean().to_numpy(float))

    z_n = float(norm.ppf(0.95))
    var95_n = -(port_mean_m - z_n * port_vol_m)
    cvar95_n = -(port_mean_m - port_vol_m * float(norm.pdf(z_n)) / 0.05)

    z_t = float(student_t.ppf(0.95, student_t_df))
    scale_t = port_vol_m * np.sqrt((student_t_df - 2.0) / student_t_df)
    var95_t = -(port_mean_m - z_t * scale_t)
    es_mult_t = ((student_t_df + z_t * z_t) / (student_t_df - 1.0)) * float(student_t.pdf(z_t, student_t_df)) / 0.05
    cvar95_t = -(port_mean_m - scale_t * es_mult_t)

    corr = aligned.corr()
    pairs = []
    for i in range(len(available)):
        for j in range(i + 1, len(available)):
            c = float(corr.iloc[i, j])
            if abs(c) >= 0.65:
                pairs.append({"activo_1": available[i], "activo_2": available[j], "correlacion": c})
    pairs_df = pd.DataFrame(pairs).sort_values("correlacion", ascending=False, key=lambda s: s.abs()) if pairs else pd.DataFrame(columns=["activo_1", "activo_2", "correlacion"])

    covered_notional = float(by_symbol.loc[by_symbol["symbol"].isin(available), "gross_notional_usd"].sum())
    total_gross = float(by_symbol["gross_notional_usd"].sum())
    return {
        "available": True,
        "months": int(len(aligned)),
        "date_start": str(aligned.index.min().date()),
        "date_end": str(aligned.index.max().date()),
        "covered_symbols": available,
        "missing_symbols": missing,
        "covered_gross_pct": covered_notional / total_gross * 100.0 if total_gross > 0 else 0.0,
        "monthly_volatility_pct_equity": port_vol_m * 100.0,
        "annualized_volatility_pct_equity": port_vol_m * np.sqrt(12.0) * 100.0,
        "var95_monthly_normal_pct": var95_n * 100.0,
        "var95_monthly_normal_usd": var95_n * equity,
        "cvar95_monthly_normal_usd": cvar95_n * equity,
        "student_t_df": float(student_t_df),
        "var95_monthly_t_pct": var95_t * 100.0,
        "var95_monthly_t_usd": var95_t * equity,
        "cvar95_monthly_t_usd": cvar95_t * equity,
        "high_correlation_pairs": pairs_df,
    }


def audit_open_positions(
    report_path: str | Path,
    *,
    returns_df: pd.DataFrame | None = None,
    fx_rates: Mapping[str, float] | None = None,
    groups: Mapping[str, list[str]] | None = None,
    min_rate_days: float = 5.0,
    student_t_df: float = 5.0,
) -> dict:
    """Audita las posiciones abiertas de ``ReportTrade-*.xlsx`` y genera alertas claras."""
    parsed = parse_mt5_open_report(report_path, fx_rates=fx_rates)
    account = parsed["account"]
    pos = parsed["positions"].copy()
    orders = parsed["orders"].copy()
    notes = list(parsed["notes"])

    equity = float(account.get("equity") or 0.0)
    balance = float(account.get("balance") or 0.0)
    margin = float(account.get("margin") or 0.0)
    free_margin = float(account.get("free_margin") or 0.0)
    if equity <= 0:
        raise ValueError("El equity de la cuenta debe ser positivo para calcular apalancamiento natural.")

    gross_long = float(pos.loc[pos["side"] == "buy", "notional_usd"].sum())
    gross_short = float(pos.loc[pos["side"] == "sell", "notional_usd"].sum())
    gross_total = gross_long + gross_short
    net_total = gross_long - gross_short
    pending_total = float(orders["pending_notional_usd"].sum()) if not orders.empty else 0.0
    total_swap = float(pos["swap"].sum())
    total_pnl = float(pos["floating_pnl"].sum())

    # Tasas de referencia de la propia cartera (ponderadas por nocional, >= min_rate_days)
    long_pos = pos.loc[pos["side"] == "buy"]
    short_pos = pos.loc[pos["side"] == "sell"]
    fallback_long, _ = _estimate_side_rate(long_pos, min_rate_days=min_rate_days, fallback=0.0)
    fallback_short, _ = _estimate_side_rate(short_pos, min_rate_days=min_rate_days, fallback=0.0)

    sym_rows: list[dict] = []
    for sym, g in pos.groupby("symbol", sort=False):
        gl = g.loc[g["side"] == "buy"]
        gs = g.loc[g["side"] == "sell"]
        l_not = float(gl["notional_usd"].sum())
        s_not = float(gs["notional_usd"].sum())
        g_not = l_not + s_not
        n_not = l_not - s_not
        hedged = min(l_not, s_not)
        l_rate, l_src = _estimate_side_rate(gl, min_rate_days=min_rate_days, fallback=fallback_long)
        s_rate, s_src = _estimate_side_rate(gs, min_rate_days=min_rate_days, fallback=fallback_short)
        annual_swap_cost = l_not * l_rate + s_not * s_rate
        hedge_bleed = hedged * (l_rate + s_rate) if hedged > 0 else 0.0
        sym_rows.append({
            "symbol": sym,
            "positions": int(len(g)),
            "long_notional_usd": l_not,
            "short_notional_usd": s_not,
            "net_notional_usd": n_not,
            "gross_notional_usd": g_not,
            "hedged_notional_usd": hedged,
            "gross_weight_pct": g_not / gross_total * 100.0 if gross_total > 0 else 0.0,
            "net_weight_equity": n_not / equity,
            "swap_accrued_usd": float(g["swap"].sum()),
            "floating_pnl_usd": float(g["floating_pnl"].sum()),
            "implied_long_rate_annual": l_rate,
            "implied_short_rate_annual": s_rate,
            "rate_source": l_src if l_not >= s_not else s_src,
            "est_annual_swap_usd": annual_swap_cost,
            "est_monthly_swap_usd": annual_swap_cost / 12.0,
            "est_annual_hedge_bleed_usd": hedge_bleed,
            "positions_without_sl": int((~g["has_sl"]).sum()),
        })
    by_symbol = pd.DataFrame(sym_rows).sort_values("gross_notional_usd", ascending=False).reset_index(drop=True)

    # Concentración por grupo
    group_map: dict[str, str] = {}
    if groups:
        for gname, syms in groups.items():
            for s in syms:
                group_map[s] = gname
    by_symbol["group"] = by_symbol["symbol"].map(
        lambda s: group_map.get(s, "Índices" if s.startswith("#") else "Acciones/Otros CFDs")
    )
    by_group = (
        by_symbol.groupby("group", as_index=False)
        .agg(gross_notional_usd=("gross_notional_usd", "sum"), net_notional_usd=("net_notional_usd", "sum"))
        .assign(gross_weight_pct=lambda d: d["gross_notional_usd"] / gross_total * 100.0 if gross_total > 0 else 0.0)
        .sort_values("gross_notional_usd", ascending=False)
        .reset_index(drop=True)
    )

    est_annual_swap = float(by_symbol["est_annual_swap_usd"].sum())
    est_annual_hedge_bleed = float(by_symbol["est_annual_hedge_bleed_usd"].sum())
    without_sl = int((~pos["has_sl"]).sum())
    summary = {
        "balance_usd": balance,
        "equity_usd": equity,
        "margin_used_usd": margin,
        "free_margin_usd": free_margin,
        "margin_level_pct": (equity / margin * 100.0) if margin > 0 else float("inf"),
        "open_positions": int(len(pos)),
        "open_symbols": int(len(by_symbol)),
        "pending_orders": int(len(orders)),
        "gross_long_usd": gross_long,
        "gross_short_usd": gross_short,
        "gross_notional_usd": gross_total,
        "net_notional_usd": net_total,
        "pending_notional_usd": pending_total,
        "natural_leverage_equity": gross_total / equity,
        "natural_leverage_balance": (gross_total / balance) if balance > 0 else float("nan"),
        "net_leverage_equity": net_total / equity,
        "projected_leverage_with_pending": (gross_total + pending_total) / equity,
        "floating_pnl_usd": total_pnl,
        "swap_accrued_usd": total_swap,
        "net_open_usd": total_pnl + total_swap,
        "est_monthly_swap_usd": est_annual_swap / 12.0,
        "est_annual_swap_usd": est_annual_swap,
        "est_annual_swap_pct_equity": est_annual_swap / equity * 100.0,
        "est_annual_hedge_bleed_usd": est_annual_hedge_bleed,
        "positions_without_sl": without_sl,
        "reference_long_rate_annual": fallback_long,
        "reference_short_rate_annual": fallback_short,
    }

    alerts: list[dict] = []
    if without_sl > 0:
        alerts.append({
            "nivel": "ALTA",
            "tema": "Stop Loss ausente",
            "detalle": f"{without_sl} de {len(pos)} posiciones abiertas no tienen S/L configurado.",
        })
    if est_annual_swap / equity >= 0.15:
        alerts.append({
            "nivel": "ALTA",
            "tema": "Desgaste anual por swap",
            "detalle": (
                f"Mantener la exposición actual cuesta ~${est_annual_swap:,.0f}/año "
                f"(~{est_annual_swap / equity * 100:.1f}% de tu equity; ~${est_annual_swap / 12:,.0f}/mes)."
            ),
        })
    for _, row in by_symbol.loc[by_symbol["hedged_notional_usd"] > 0].iterrows():
        alerts.append({
            "nivel": "MEDIA",
            "tema": f"Hedge simultáneo ({row['symbol']})",
            "detalle": (
                f"Tienes ${row['hedged_notional_usd']:,.2f} largos y cortos a la vez; "
                f"el diferencial de financiación cuesta ~${row['est_annual_hedge_bleed_usd']:,.2f}/año sin exposición direccional."
            ),
        })
    for _, row in by_symbol.loc[by_symbol["gross_weight_pct"] >= 15.0].iterrows():
        alerts.append({
            "nivel": "MEDIA",
            "tema": f"Concentración en {row['symbol']}",
            "detalle": f"Representa el {row['gross_weight_pct']:.1f}% de tu exposición bruta (${row['gross_notional_usd']:,.2f}).",
        })
    idx_row = by_group.loc[by_group["group"] == "Índices"]
    if not idx_row.empty and float(idx_row["gross_weight_pct"].iloc[0]) >= 40.0:
        alerts.append({
            "nivel": "MEDIA",
            "tema": "Concentración en índices",
            "detalle": f"Los índices suman el {float(idx_row['gross_weight_pct'].iloc[0]):.1f}% de tu exposición bruta.",
        })
    if summary["natural_leverage_equity"] >= 5.0:
        alerts.append({
            "nivel": "ALTA",
            "tema": "Apalancamiento natural elevado",
            "detalle": (
                f"Tu apalancamiento natural actual es {summary['natural_leverage_equity']:.2f}x "
                f"(proyectado con órdenes pendientes: {summary['projected_leverage_with_pending']:.2f}x)."
            ),
        })
    alerts_df = pd.DataFrame(alerts) if alerts else pd.DataFrame(columns=["nivel", "tema", "detalle"])

    risk = (
        _compute_open_risk(by_symbol, equity, returns_df, student_t_df=student_t_df)
        if returns_df is not None
        else {"available": False, "missing_symbols": [], "message": "Sin históricos MN1 cargados: se omitió el cálculo de volatilidad, VaR y correlación."}
    )
    if risk.get("available") and risk["missing_symbols"]:
        notes.append(f"Riesgo calculado solo sobre {risk['covered_gross_pct']:.1f}% de la exposición bruta; faltan MN1 para: {', '.join(risk['missing_symbols'])}.")

    return {
        "account": account,
        "summary": summary,
        "by_symbol": by_symbol,
        "by_group": by_group,
        "positions": pos,
        "orders": orders,
        "alerts": alerts_df,
        "risk": risk,
        "notes": notes,
    }


def format_audit_summary(audit: dict) -> str:
    """Resumen en español claro listo para consola o interfaz visual."""
    s = audit["summary"]
    lines = [
        "=== AUDITORÍA DE CARTERA ABIERTA (MT5) ===",
        f"Balance: ${s['balance_usd']:,.2f} | Equity: ${s['equity_usd']:,.2f} | Margen usado: ${s['margin_used_usd']:,.2f} ({s['margin_level_pct']:.1f}%)",
        f"Exposición larga: ${s['gross_long_usd']:,.2f} | corta: ${s['gross_short_usd']:,.2f} | bruta: ${s['gross_notional_usd']:,.2f}",
        f"Apalancamiento natural real: {s['natural_leverage_equity']:.2f}x (sobre equity) | neto: {s['net_leverage_equity']:.2f}x",
        f"Órdenes pendientes ({s['pending_orders']}): +${s['pending_notional_usd']:,.2f} -> apalancamiento proyectado: {s['projected_leverage_with_pending']:.2f}x",
        f"P/L flotante: ${s['floating_pnl_usd']:,.2f} | Swap acumulado: ${s['swap_accrued_usd']:,.2f} | Neto abierto: ${s['net_open_usd']:,.2f}",
        f"Coste estimado de swap: ~${s['est_monthly_swap_usd']:,.2f}/mes | ~${s['est_annual_swap_usd']:,.0f}/año ({s['est_annual_swap_pct_equity']:.1f}% del equity)",
    ]
    if s["est_annual_hedge_bleed_usd"] > 0:
        lines.append(f"Fuga anual por posiciones hedge simultáneas: ~${s['est_annual_hedge_bleed_usd']:,.2f}/año")
    lines.append(f"Posiciones sin Stop Loss: {s['positions_without_sl']} de {s['open_positions']}")

    risk = audit["risk"]
    lines.append("")
    if risk.get("available"):
        lines.append(f"--- Riesgo estadístico MN1 ({risk['date_start']} a {risk['date_end']}, {risk['months']} meses, cobertura {risk['covered_gross_pct']:.1f}%) ---")
        lines.append(f"Volatilidad mensual de la cuenta: {risk['monthly_volatility_pct_equity']:.2f}% ({risk['annualized_volatility_pct_equity']:.1f}% anual)")
        lines.append(f"VaR 95% mensual (Normal): {risk['var95_monthly_normal_pct']:.2f}% (~${risk['var95_monthly_normal_usd']:,.0f})")
        lines.append(f"VaR 95% mensual (Student-t df={risk['student_t_df']:g}): {risk['var95_monthly_t_pct']:.2f}% (~${risk['var95_monthly_t_usd']:,.0f})")
    else:
        lines.append(f"Riesgo estadístico MN1: {risk.get('message', 'no disponible')}")

    if not audit["alerts"].empty:
        lines.append("")
        lines.append("--- Alertas ---")
        for _, a in audit["alerts"].iterrows():
            lines.append(f"[{a['nivel']}] {a['tema']}: {a['detalle']}")
    if audit["notes"]:
        lines.append("")
        lines.append("--- Notas ---")
        for n in audit["notes"]:
            lines.append(f"- {n}")
    return "\n".join(lines)


def export_open_audit(audit: dict, output_dir: str | Path) -> dict[str, str]:
    """Exporta la auditoría abierta a HTML legible y archivos CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit["by_symbol"].to_csv(out / "auditoria_resumen_simbolos.csv", index=False, encoding="utf-8-sig")
    audit["by_group"].to_csv(out / "auditoria_grupos.csv", index=False, encoding="utf-8-sig")
    audit["positions"].to_csv(out / "auditoria_posiciones_abiertas.csv", index=False, encoding="utf-8-sig")
    audit["orders"].to_csv(out / "auditoria_ordenes_pendientes.csv", index=False, encoding="utf-8-sig")
    audit["alerts"].to_csv(out / "auditoria_alertas.csv", index=False, encoding="utf-8-sig")

    s = audit["summary"]
    cards = [
        ("Equity", f"${s['equity_usd']:,.2f}"),
        ("Exposición bruta", f"${s['gross_notional_usd']:,.2f}"),
        ("Apalancamiento natural", f"{s['natural_leverage_equity']:.2f}x"),
        ("Proyectado c/ pendientes", f"{s['projected_leverage_with_pending']:.2f}x"),
        ("Swap anual estimado", f"${s['est_annual_swap_usd']:,.0f} ({s['est_annual_swap_pct_equity']:.1f}%)"),
        ("Fuga por Hedge/año", f"${s['est_annual_hedge_bleed_usd']:,.2f}"),
        ("Posiciones sin S/L", f"{s['positions_without_sl']} / {s['open_positions']}"),
        ("Nivel de margen", f"{s['margin_level_pct']:.1f}%"),
    ]
    cards_html = "".join(f"<div class='card'><div class='label'>{html.escape(k)}</div><div class='val'>{html.escape(v)}</div></div>" for k, v in cards)

    alerts_html = "".join(
        f"<li><b>[{html.escape(str(r['nivel']))}] {html.escape(str(r['tema']))}:</b> {html.escape(str(r['detalle']))}</li>"
        for _, r in audit["alerts"].iterrows()
    ) or "<li>Sin alertas relevantes detectadas.</li>"

    risk = audit["risk"]
    if risk.get("available"):
        corr_html = (
            risk["high_correlation_pairs"].to_html(index=False, border=0, classes="data", float_format=lambda x: f"{x:.2f}")
            if not risk["high_correlation_pairs"].empty
            else "<p>No hay pares con |correlación| ≥ 0.65 en los históricos disponibles.</p>"
        )
        risk_html = (
            f"<h2>Riesgo estadístico MN1 ({html.escape(risk['date_start'])} a {html.escape(risk['date_end'])}, {risk['months']} meses)</h2>"
            f"<p>Cobertura: {risk['covered_gross_pct']:.1f}% de la exposición bruta. "
            f"Volatilidad mensual estimada: <b>{risk['monthly_volatility_pct_equity']:.2f}%</b> ({risk['annualized_volatility_pct_equity']:.1f}% anual).<br>"
            f"VaR 95% mensual Normal: <b>{risk['var95_monthly_normal_pct']:.2f}%</b> (~${risk['var95_monthly_normal_usd']:,.0f}) | "
            f"Student-t (df={risk['student_t_df']:g}): <b>{risk['var95_monthly_t_pct']:.2f}%</b> (~${risk['var95_monthly_t_usd']:,.0f}).</p>"
            f"<h3>Pares altamente correlacionados</h3>{corr_html}"
        )
    else:
        risk_html = f"<h2>Riesgo estadístico MN1</h2><p>{html.escape(str(risk.get('message', 'No disponible.')))}</p>"

    sym_cols = [
        "symbol", "group", "long_notional_usd", "short_notional_usd", "hedged_notional_usd",
        "gross_weight_pct", "swap_accrued_usd", "floating_pnl_usd",
        "implied_long_rate_annual", "est_annual_swap_usd", "est_annual_hedge_bleed_usd", "positions_without_sl",
    ]
    sym_table = audit["by_symbol"][sym_cols].rename(columns={
        "symbol": "Activo", "group": "Grupo", "long_notional_usd": "Largo (USD)", "short_notional_usd": "Corto (USD)",
        "hedged_notional_usd": "Hedge (USD)", "gross_weight_pct": "% Bruto", "swap_accrued_usd": "Swap acum.",
        "floating_pnl_usd": "P/L flot.", "implied_long_rate_annual": "Tasa largo anual",
        "est_annual_swap_usd": "Swap/año est.", "est_annual_hedge_bleed_usd": "Fuga Hedge/año", "positions_without_sl": "Sin S/L",
    })
    sym_fmt = {
        "Largo (USD)": "${:,.2f}".format, "Corto (USD)": "${:,.2f}".format, "Hedge (USD)": "${:,.2f}".format,
        "% Bruto": "{:.1f}%".format, "Swap acum.": "${:,.2f}".format, "P/L flot.": "${:,.2f}".format,
        "Tasa largo anual": "{:.2%}".format, "Swap/año est.": "${:,.2f}".format, "Fuga Hedge/año": "${:,.2f}".format,
    }
    sym_html = sym_table.to_html(index=False, border=0, classes="data", formatters=sym_fmt)
    grp_html = audit["by_group"].to_html(index=False, border=0, classes="data", formatters={
        "gross_notional_usd": "${:,.2f}".format, "net_notional_usd": "${:,.2f}".format, "gross_weight_pct": "{:.1f}%".format,
    })
    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in audit["notes"]) or "<li>Sin observaciones adicionales.</li>"

    page = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Auditoría de cartera abierta MT5</title>
<style>body{{font:15px/1.5 Segoe UI,Arial,sans-serif;max-width:1240px;margin:28px auto;padding:0 20px;color:#1e293b}}
h1,h2,h3{{color:#0f2f4f}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0}}
.card{{background:#f1f5f9;border-radius:8px;padding:12px 14px}}.label{{font-size:12px;color:#475569}}.val{{font-size:20px;font-weight:700;margin-top:4px}}
table.data{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 24px}}table.data th,table.data td{{border-bottom:1px solid #cbd5e1;padding:6px 8px;text-align:right}}
table.data th:first-child,table.data td:first-child,table.data th:nth-child(2),table.data td:nth-child(2){{text-align:left}}table.data th{{background:#e2e8f0}}
ul{{margin:8px 0 20px}}li{{margin:4px 0}}.small{{color:#64748b;font-size:12px}}</style></head><body>
<h1>Auditoría de cartera abierta (MetaTrader 5)</h1>
<p class="small">Reporte procesado localmente. Las tasas de financiación se estiman a partir del swap acumulado en posiciones abiertas (no se infieren tarifas externas).</p>
<div class="grid">{cards_html}</div>
<h2>Alertas</h2><ul>{alerts_html}</ul>
<h2>Resumen por activo</h2>{sym_html}
<h2>Concentración por grupo</h2>{grp_html}
{risk_html}
<h2>Notas</h2><ul>{notes_html}</ul>
</body></html>"""
    html_path = out / "auditoria_abierta.html"
    html_path.write_text(page, encoding="utf-8")
    return {"html": str(html_path), "by_symbol_csv": str(out / "auditoria_resumen_simbolos.csv")}
