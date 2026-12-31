"""Pruebas unitarias para la auditoría de posiciones abiertas MT5."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from portafolio.audit_open import audit_open_positions, export_open_audit, parse_mt5_open_report


def _build_synthetic_report(path: Path, *, title: str = "Trade Account Report") -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([title])
    ws.append(["Name:", None, None, "Demo User"])
    ws.append(["Account:", None, None, "000000 (USD, Broker-Demo, demo, Hedge)"])
    ws.append(["Company:", None, None, "Demo Broker"])
    ws.append(["Date:", None, None, "2026.12.30 12:00"])
    ws.append(["Positions"])
    ws.append(["Symbol", "Position", "Time", "Type", "Volume", "Price", "S / L", "T / P", "Market Price", "Swap", "Profit", "Comment"])
    # Open 20 days long #USNDAQ100: notional = 0.1 * 20000 = $2,000; swap = -8.0 -> 7.30%/yr
    ws.append(["#USNDAQ100", 1, "2026.12.10 12:00:00", "buy", "0.1", 19900.0, None, None, 20000.0, -8.0, 10.0, None])
    # Open 20 days short #USNDAQ100: notional = 0.05 * 20000 = $1,000; swap = +0.5 -> -0.91%/yr (credit)
    ws.append(["#USNDAQ100", 2, "2026.12.10 12:00:00", "sell", "0.05", 19950.0, 20500.0, None, 20000.0, 0.5, -2.5, None])
    # Open 20 days long #Germany40: notional = 0.1 * 20000 * 1.10 = $2,200; swap = -6.0
    ws.append(["#Germany40", 3, "2026.12.10 12:00:00", "buy", "0.1", 19800.0, None, None, 20000.0, -6.0, 20.0, None])
    # Open 10 days long ABC.O: notional = 2 * 500 = $1,000; swap = -1.6 -> 5.84%/yr
    ws.append(["ABC.O", 4, "2026.12.20 12:00:00", "buy", "2", 495.0, None, None, 500.0, -1.6, 10.0, None])
    ws.append(["Orders"])
    ws.append(["Symbol", "Order", "Open Time", "Type", "Volume", "Price", "S / L", "T / P", "Market Price", "State", None, "Comment"])
    ws.append(["ABC.O", 10, "2026.12.28 10:00:00", "buy limit", "3 / 1", 480.0, None, None, 500.0, "placed", None, None])
    ws.append(["Balance:", None, None, 2000.0, None, None, "Free Margin:", None, None, 1700.0])
    ws.append(["Credit Facility:", None, None, 0.0, None, None, "Margin:", None, None, 300.0])
    ws.append(["Floating P/L:", None, None, 37.5, None, None, "Margin Level:", None, None, 6.74])
    ws.append(["Equity:", None, None, 2022.4])
    ws.append([None, None, "Exposure"])
    ws.append([None, None, "Assets", None, "Volume", None, "Rate", None, "Currency (USD)"])
    ws.append([None, None, "#Germany40", None, "0.1", None, 1.10, None, 10.0])
    ws.append([None, None, "#USNDAQ100", None, "0.05", None, 1000.0, None, 0.0])
    ws.append([None, None, "USD", None, "1.7K", None, 1.0, None, 1700.0])
    wb.save(path)
    wb.close()
    return path


def test_audit_open_computes_natural_leverage_hedge_and_pending(tmp_path: Path):
    xlsx = _build_synthetic_report(tmp_path / "ReportTrade-000.xlsx")
    audit = audit_open_positions(xlsx)
    s = audit["summary"]

    # Gross notional = 2000 + 1000 + 2200 + 1000 = 6200 (ignoring bogus Rate=1000 on #USNDAQ100)
    assert s["gross_notional_usd"] == pytest.approx(6200.0)
    assert s["gross_long_usd"] == pytest.approx(5200.0)
    assert s["gross_short_usd"] == pytest.approx(1000.0)
    assert s["natural_leverage_equity"] == pytest.approx(6200.0 / 2022.4)
    # Pending: unfilled = 3 - 1 = 2 * 480 = 960
    assert s["pending_notional_usd"] == pytest.approx(960.0)
    assert s["projected_leverage_with_pending"] == pytest.approx(7160.0 / 2022.4)
    # Stop loss check: 3 of 4 open positions lack S/L
    assert s["positions_without_sl"] == 3
    # Hedge bleed on #USNDAQ100 ($1000 hedged): long rate 7.30%, short credit -0.9125% -> net 6.3875%/yr = $63.875/yr
    assert s["est_annual_hedge_bleed_usd"] == pytest.approx(1000.0 * (8.0 / 2000.0 - 0.5 / 1000.0) * (365.0 / 20.0), rel=1e-6)
    assert not audit["alerts"].empty

    exported = export_open_audit(audit, tmp_path / "out")
    html_text = Path(exported["html"]).read_text(encoding="utf-8")
    assert "Apalancamiento natural" in html_text
    assert "#USNDAQ100" in html_text


def test_audit_open_integrates_mn1_risk(tmp_path: Path):
    xlsx = _build_synthetic_report(tmp_path / "ReportTrade-000.xlsx")
    rng = np.random.default_rng(7)
    idx = pd.date_range("2023-01-01", periods=36, freq="MS")
    returns = pd.DataFrame({
        "#USNDAQ100": rng.normal(0.01, 0.05, 36),
        "#Germany40": rng.normal(0.008, 0.04, 36),
        "ABC.O": rng.normal(0.012, 0.06, 36),
    }, index=idx)
    audit = audit_open_positions(xlsx, returns_df=returns, student_t_df=5.0)
    risk = audit["risk"]
    assert risk["available"] is True
    assert risk["months"] == 36
    assert risk["var95_monthly_t_usd"] > 0
    assert risk["covered_gross_pct"] == pytest.approx(100.0)


def test_parse_rejects_history_report(tmp_path: Path):
    xlsx = _build_synthetic_report(tmp_path / "ReportHistory-000.xlsx", title="Trade History Report")
    with pytest.raises(ValueError, match="ReportHistory"):
        parse_mt5_open_report(xlsx)
