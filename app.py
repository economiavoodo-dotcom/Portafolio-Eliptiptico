from pathlib import Path
import gradio as gr
import pandas as pd
from portafolio.audit_open import audit_open_positions, export_open_audit, format_audit_summary
from portafolio.config import load_config
from portafolio.comparison import compare_portfolios, export_comparison, returns_for
from portafolio.data.mt5 import download_many
from portafolio.engine import run_analysis, load_downloaded_data
from portafolio.statistics.returns import close_matrix, calculate_returns
from portafolio.optimization import (
    optimize_portfolio_multiobjective,
    optimize_portfolio_elliptical_cvar,
    evaluate_tail_forecast,
    evaluate_portfolio_distribution,
    optimize_portfolio_skew_normal_cvar,
    rolling_distributional_backtest,
    ExecutionCostModel,
)
from portafolio.reporting import export_rolling_report

CONFIG = Path("config/settings.yaml")

def download_action():
    cfg = load_config(CONFIG)
    paths, catalog = download_many(cfg)
    return f"Descarga completada: {len(paths)} archivos.\n\n{catalog.to_string(index=False)}"

def analyze_action(portfolio_id):
    cfg = load_config(CONFIG)
    result, _, _ = run_analysis(cfg, portfolio_id or None)
    return (f"Objetivo: {result['objective']}\nObservaciones: {result['observations']}\n"
            f"Periodo: {result['date_start']} a {result['date_end']}\n"
            f"Retorno esperado (media histórica): {result['expected_return']:.6f}\n"
            f"Volatilidad: {result['volatility']:.6f}\n\n"
            + "\n".join(f"{s}: {w:.2%}" for s,w in zip(result['symbols'], result['weights'])))

def compare_action():
    cfg = load_config(CONFIG)
    try:
        comp = compare_portfolios(load_downloaded_data(cfg["storage"]["raw_dir"]), cfg)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    path = export_comparison(comp, Path("reports"))
    table = comp["table"].astype(object).reset_index(names="Métrica")
    weights = (comp["weights"] * 100).round(2).reset_index(names="Activo (%)")
    return table, weights, str(path)

def distribution_action(symbols_text, confidence, student_t_df, train_fraction):
    symbols = [item.strip() for item in (symbols_text or '').split(',') if item.strip()]
    if len(symbols) < 2 or len(set(symbols)) != len(symbols):
        raise gr.Error('Introduce al menos dos símbolos MN1 únicos, separados por comas.')
    raw = load_downloaded_data(Path('data/raw'))
    missing = set(symbols) - set(raw['symbol'].unique())
    if missing:
        raise gr.Error(f'No hay históricos MN1 descargados para: {sorted(missing)}')
    selected = raw[raw['symbol'].isin(symbols)].copy()
    selected['date'] = pd.to_datetime(selected['date'], utc=True).dt.to_period('M').dt.to_timestamp()
    if selected.duplicated(['symbol', 'date']).any():
        raise gr.Error('Hay más de una barra por símbolo y mes.')
    prices = close_matrix(selected, 'close').reindex(columns=symbols)
    returns = calculate_returns(prices, method='simple').dropna(how='any')
    split = int(len(returns) * float(train_fraction))
    if split < 36 or len(returns) - split < 12:
        raise gr.Error('Se requieren al menos 36 meses de entrenamiento (exigencia de skew-normal) y 12 meses OOS.')
    train, test = returns.iloc[:split], returns.iloc[split:]
    empirical = optimize_portfolio_multiobjective(train.to_numpy(), objective='min_cvar', confidence=float(confidence))
    normal = optimize_portfolio_elliptical_cvar(train.to_numpy(), family='normal', confidence=float(confidence))
    student = optimize_portfolio_elliptical_cvar(train.to_numpy(), family='student_t', confidence=float(confidence), student_t_df=float(student_t_df))
    skew = optimize_portfolio_skew_normal_cvar(train.to_numpy(), confidence=float(confidence))
    lines = [f'Entrenamiento: {train.index.min().date()} a {train.index.max().date()} ({len(train)} meses)',
             f'Prueba OOS: {test.index.min().date()} a {test.index.max().date()} ({len(test)} meses)',
             f'Confianza: {float(confidence):.1%} | Student-t df: {float(student_t_df):.2f}',
             'Las carteras se optimizan solo con entrenamiento; pesos congelados en OOS.']
    for label, fit in [('Empírico', empirical), ('Normal', normal), ('Student-t', student), ('Skew-normal', skew)]:
        realized = evaluate_portfolio_distribution(test.to_numpy(), fit['weights'], confidence=float(confidence), student_t_df=float(student_t_df))
        lines += ['', f'--- {label} ---',
                  'Pesos: ' + ', '.join(f'{sym} {weight:.2%}' for sym, weight in zip(symbols, fit['weights'])),
                  f"CVaR empírico OOS: {realized['empirical']['cvar_loss']:.4%}",
                  f"VaR empírico OOS: {realized['empirical']['var_loss']:.4%}",
                  f"Asimetría OOS: {realized['empirical']['skewness']:.4f} | Curtosis excedente OOS: {realized['empirical']['excess_kurtosis']:.4f}"]
        if label != 'Empírico':
            if label == 'Skew-normal':
                losses = -(test.to_numpy() @ fit['weights'])
                breaches = losses > fit['parametric_var_loss']
                lines.append(f"Excedencia VaR OOS: {breaches.mean():.2%} (nominal {1-float(confidence):.2%}; n={int(breaches.sum())})")
                lines.append(f"Parámetro de asimetría ajustado: {fit['shape']:.4f}")
            else:
                forecast = evaluate_tail_forecast(test.to_numpy(), fit['weights'], fit)
                lines.append(f"Excedencia VaR OOS: {forecast['realized_breach_rate']:.2%} (nominal {forecast['nominal_breach_rate']:.2%}; n={forecast['breach_count']})")
    return '\n'.join(lines)


def rolling_backtest_action(symbols_text, window, holdout_months, confidence, student_df, spread_bps, slippage_bps, commission_bps, financing_annual):
    symbols = [item.strip() for item in (symbols_text or '').split(',') if item.strip()]
    if len(symbols) < 2 or len(set(symbols)) != len(symbols):
        raise gr.Error('Introduce al menos dos símbolos MN1 únicos, separados por comas.')
    raw = load_downloaded_data(Path('data/raw'))
    missing = set(symbols) - set(raw['symbol'].unique())
    if missing:
        raise gr.Error(f'No hay históricos MN1 descargados para: {sorted(missing)}')
    selected = raw[raw['symbol'].isin(symbols)].copy()
    selected['date'] = pd.to_datetime(selected['date'], utc=True).dt.to_period('M').dt.to_timestamp()
    if selected.duplicated(['symbol', 'date']).any():
        raise gr.Error('Hay más de una barra por símbolo y mes.')
    prices = close_matrix(selected, 'close').reindex(columns=symbols)
    returns = calculate_returns(prices, method='simple').dropna(how='any')
    if len(returns) <= int(window) + int(holdout_months):
        raise gr.Error(f'Se requieren más de {int(window) + int(holdout_months)} meses completos; disponibles: {len(returns)}.')
    model = ExecutionCostModel(
        spread_bps=float(spread_bps), slippage_bps=float(slippage_bps),
        commission_bps=float(commission_bps), long_financing_annual=float(financing_annual),
    )
    try:
        result = rolling_distributional_backtest(
            returns.to_numpy(), model_families=('normal', 'student_t', 'skew_normal'),
            window=int(window), final_holdout_months=int(holdout_months),
            confidence=float(confidence), student_t_df=float(student_df),
            dates=returns.index, cost_model=model,
        )
    except Exception as exc:
        raise gr.Error(f'El backtest se detuvo sin omitir ventanas: {exc}') from exc
    report = export_rolling_report(
        result, Path("reports"),
        metadata={"title": "Validación rolling distributiva MN1", "symbols": symbols,
                  "frequency": "MN1", "costs": {"spread_bps": float(spread_bps),
                  "slippage_bps": float(slippage_bps), "commission_bps": float(commission_bps),
                  "financing_annual": float(financing_annual)}})
    summary = result['summary'].to_string(float_format=lambda value: f'{value:.4%}')
    segment_summary = result['segment_summary'].to_string(float_format=lambda value: f'{value:.4%}')
    weight_stability = result['weight_stability'].to_string(float_format=lambda value: f'{value:.4%}')
    return (f"Periodo OOS común: {result['methodology'].iloc[0]['oos_start']} a {result['methodology'].iloc[0]['oos_end']}\n"
            f"Universo: {', '.join(symbols)}\nCostes configurados en bps; financiación anual: {float(financing_annual):.4%}\n\n"
            f"RESUMEN NETO OOS\n{summary}\n\nVALIDACIÓN ROLLING VS HOLDOUT FINAL\n{segment_summary}\n\nESTABILIDAD DE PESOS\n{weight_stability}\n\n"
            f"DETALLE MENSUAL (primeras 15 filas)\n{result['monthly'].head(15).to_string(index=False)}\n\nInforme reproducible generado: {report['archive']}", report['archive'])


def audit_open_action(report_file, include_mn1_risk, student_t_df):
    if report_file is None:
        raise gr.Error("Sube primero tu archivo ReportTrade-*.xlsx exportado desde MetaTrader 5.")
    report_path = report_file if isinstance(report_file, (str, Path)) else getattr(report_file, "name", None)
    returns_df = None
    if include_mn1_risk:
        raw_dir = Path("data/raw")
        if raw_dir.exists() and list(raw_dir.glob("*_MN1.csv")):
            try:
                raw = load_downloaded_data(raw_dir)
                available = sorted(raw["symbol"].unique().tolist())
                if len(available) >= 2:
                    returns_df = returns_for(raw, available)
            except Exception:
                returns_df = None
    try:
        audit = audit_open_positions(report_path, returns_df=returns_df, student_t_df=float(student_t_df))
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    paths = export_open_audit(audit, Path("reports"))
    sym_table = audit["by_symbol"][[
        "symbol", "group", "long_notional_usd", "short_notional_usd", "hedged_notional_usd",
        "gross_weight_pct", "swap_accrued_usd", "floating_pnl_usd",
        "est_annual_swap_usd", "est_annual_hedge_bleed_usd", "positions_without_sl",
    ]].round(2)
    return format_audit_summary(audit), sym_table, paths["html"]


with gr.Blocks(title="Portafolio Elíptico") as demo:
    gr.Markdown("# Modelos elípticos e ingeniería de carteras\nMotor inicial conectado a MT5. No ejecuta operaciones.")
    with gr.Row():
        download = gr.Button("Descargar históricos desde MT5")
        portfolio = gr.Textbox(label="ID de cartera (vacío = primera cartera)")
        analyze = gr.Button("Calcular cartera")
    output = gr.Textbox(label="Resultado", lines=14)
    download.click(download_action, outputs=output)
    analyze.click(analyze_action, inputs=portfolio, outputs=output)
    with gr.Tab("Auditoría abierta (MT5)"):
        gr.Markdown("Sube tu `ReportTrade-*.xlsx` (pestaña Operaciones → Informe en MT5). Se procesa localmente y mide tu **apalancamiento natural real**, swap anual, fuga por hedge, concentración y posiciones sin Stop Loss.")
        audit_file = gr.File(label="Archivo ReportTrade-*.xlsx", file_types=[".xlsx"])
        with gr.Row():
            audit_include_mn1 = gr.Checkbox(value=True, label="Incluir volatilidad y VaR si hay históricos MN1 en data/raw/")
            audit_df = gr.Number(value=5.0, minimum=2.1, maximum=100.0, label="Student-t df (>2)")
        audit_button = gr.Button("Auditar cartera abierta")
        audit_summary = gr.Textbox(label="Resumen y alertas", lines=18)
        audit_table = gr.Dataframe(label="Detalle por activo")
        audit_html = gr.File(label="Informe HTML descargable")
        audit_button.click(audit_open_action, inputs=[audit_file, audit_include_mn1, audit_df], outputs=[audit_summary, audit_table, audit_html])
    with gr.Tab("Comparar carteras"):
        gr.Markdown("Compara las carteras de config/settings.yaml (máximo 5) sobre las mismas fechas, con apalancamiento y costos.")
        compare_button = gr.Button("Comparar")
        compare_table = gr.Dataframe(label="Métricas")
        compare_weights = gr.Dataframe(label="Proporciones")
        compare_file = gr.File(label="Informe HTML")
        compare_button.click(compare_action, outputs=[compare_table, compare_weights, compare_file])
    with gr.Tab("Riesgo distributivo MN1"):
        gr.Markdown("Compara CVaR empírico, normal y Student-t con históricos MN1 ya descargados. No ejecuta operaciones.")
        symbols = gr.Textbox(label="Símbolos MT5 separados por coma", placeholder="AAPL.O, MSFT.O, NVDA.O")
        with gr.Row():
            confidence = gr.Slider(0.90, 0.99, value=0.95, step=0.01, label="Confianza VaR/CVaR")
            student_df = gr.Number(value=5.0, minimum=2.1, maximum=100.0, label="Grados de libertad Student-t (>2)")
            train_fraction = gr.Slider(0.60, 0.85, value=0.70, step=0.05, label="Fracción entrenamiento")
        distribution_button = gr.Button("Comparar riesgo y carteras")
        distribution_output = gr.Textbox(label="Resultados distributivos y OOS", lines=22)
        distribution_button.click(distribution_action,
            inputs=[symbols, confidence, student_df, train_fraction], outputs=distribution_output)
    with gr.Tab("Backtest rolling distributivo"):
        gr.Markdown("Reoptimiza normal, Student-t y skew-normal cada mes con ventana pasada; compara fechas OOS comunes y rendimientos netos. Configura costes reales; no se infieren del broker.")
        rolling_symbols = gr.Textbox(label="Símbolos MT5 separados por coma", placeholder="Símbolos ya descargados")
        with gr.Row():
            rolling_window = gr.Number(value=60, minimum=36, precision=0, label="Ventana MN1 (meses)")
            rolling_holdout = gr.Number(value=12, minimum=0, precision=0, label="Holdout final reservado (meses)")
            rolling_confidence = gr.Slider(0.90, 0.99, value=0.95, step=0.01, label="Confianza VaR")
            rolling_df = gr.Number(value=5.0, minimum=2.1, maximum=100.0, label="Student-t df")
        with gr.Row():
            rolling_spread = gr.Number(value=0.0, minimum=0.0, label="Spread total (bps)")
            rolling_slippage = gr.Number(value=0.0, minimum=0.0, label="Slippage (bps)")
            rolling_commission = gr.Number(value=0.0, minimum=0.0, label="Comisión variable (bps)")
            rolling_financing = gr.Number(value=0.0, minimum=0.0, label="Financiación larga anual (fracción; 0.05 = 5%)")
        rolling_button = gr.Button("Ejecutar backtest rolling")
        rolling_output = gr.Textbox(label="Resumen y detalle OOS", lines=28)
        rolling_report_file = gr.File(label="Paquete descargable del informe (HTML + CSV + manifiesto)")
        rolling_button.click(rolling_backtest_action,
            inputs=[rolling_symbols, rolling_window, rolling_holdout, rolling_confidence, rolling_df, rolling_spread, rolling_slippage, rolling_commission, rolling_financing],
            outputs=[rolling_output, rolling_report_file])

if __name__ == "__main__":
    demo.launch()
