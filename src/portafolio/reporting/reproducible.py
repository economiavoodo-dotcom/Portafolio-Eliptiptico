"""Exportación reproducible de resultados del backtest distributivo.

El informe conserva las tablas calculadas por el motor, parámetros y huellas
SHA-256 de los CSV incluidos. No vuelve a estimar ni altera resultados.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
from pathlib import Path
import zipfile
import html

import pandas as pd

REQUIRED = {"summary", "segment_summary", "monthly", "weights", "weight_stability", "parameter_stability", "methodology"}
_NON_PERCENT_COLS = {"oos_months", "skew_shape", "skew_shape_mean", "skew_shape_std"}


def _package_version() -> str:
    try:
        return pkg_version("portafolio-eliptico")
    except PackageNotFoundError:
        return "0.25.0"


def _fmt_report_df(frame: pd.DataFrame, *, index: bool = True) -> str:
    formatters = {}
    for col in frame.columns:
        if col in _NON_PERCENT_COLS:
            formatters[col] = (lambda x: f"{int(x)}" if float(x).is_integer() else f"{x:.4f}") if col == "oos_months" else (lambda x: f"{x:.4f}")
        elif pd.api.types.is_numeric_dtype(frame[col]):
            formatters[col] = lambda x: f"{x:.4%}" if pd.notna(x) and abs(x) < 10 else f"{x:.4f}"
    return frame.to_html(index=index, border=0, classes="data", formatters=formatters)


def _frame_csv(frame: pd.DataFrame, path: Path) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Cada resultado debe ser un DataFrame de pandas")
    frame.to_csv(path, index=True, encoding="utf-8-sig")


def export_rolling_report(result: dict, output_dir: str | Path, *, metadata: dict | None = None) -> dict:
    """Genera paquete ZIP con HTML, CSV, manifiesto y hashes de integridad."""
    missing = REQUIRED - set(result)
    if missing:
        raise ValueError(f"Faltan tablas obligatorias para el informe: {sorted(missing)}")
    for key in REQUIRED:
        if not isinstance(result[key], pd.DataFrame) or result[key].empty:
            raise ValueError(f"La tabla '{key}' debe ser un DataFrame no vacío")
    metadata = dict(metadata or {})
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"informe_portafolio_eliptico_{stamp}"
    work = out / stem
    counter = 1
    while work.exists() or (out / f"{stem}.zip").exists():
        stem = f"informe_portafolio_eliptico_{stamp}_{counter}"
        work = out / stem
        counter += 1
    work.mkdir()

    filenames = {
        "summary": "resumen_modelos.csv",
        "segment_summary": "comparacion_validacion_holdout.csv",
        "monthly": "resultados_mensuales.csv",
        "weights": "pesos_por_fecha.csv",
        "weight_stability": "estabilidad_pesos.csv",
        "parameter_stability": "estabilidad_parametros.csv",
        "methodology": "metodologia.csv",
    }
    for key, filename in filenames.items():
        _frame_csv(result[key], work / filename)

    method = result["methodology"].iloc[0].to_dict()
    report_meta = {
        "report_type": "rolling_distributional_backtest",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": _package_version(),
        "metadata": metadata,
        "methodology": {k: str(v) if not isinstance(v, (str, int, float, bool)) else v for k, v in method.items()},
        "tables": filenames,
        "interpretation_limits": [
            "Resultados históricos; no constituyen garantía de rendimiento futuro.",
            "El holdout final se reporta por separado y no debe utilizarse para seleccionar el modelo.",
            "Costes y financiación solo representan los valores explícitamente configurados.",
            "La distribución skew-normal es un ajuste univariante de cada cartera, no un modelo multivariante skew-elliptical.",
            "La cobertura VaR en MN1 puede tener baja potencia estadística por el tamaño de muestra.",
        ],
    }
    (work / "manifiesto.json").write_text(json.dumps(report_meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    summary_html = _fmt_report_df(result["summary"])
    segments_html = _fmt_report_df(result["segment_summary"])
    stability_html = _fmt_report_df(result["weight_stability"])
    params_html = result["parameter_stability"].to_html(border=0, classes="data", float_format=lambda x: f"{x:.4f}")
    monthly_preview = _fmt_report_df(result["monthly"].head(30), index=False)
    symbols = html.escape(", ".join(map(str, metadata.get("symbols", []))))
    title = html.escape(str(metadata.get("title", "Informe de validación distributiva")))
    notes = "".join(f"<li>{html.escape(note)}</li>" for note in report_meta["interpretation_limits"])
    page = f'''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>body{{font:15px/1.55 Segoe UI,Arial,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#20252b}}h1,h2{{color:#17324d}}.meta{{background:#f2f5f8;padding:14px;border-radius:8px}}table.data{{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0 28px}}table.data th,table.data td{{border-bottom:1px solid #d9e0e7;padding:7px 9px;text-align:right}}table.data th:first-child,table.data td:first-child{{text-align:left}}table.data th{{background:#edf2f6}}li{{margin:6px 0}}.small{{color:#56616d;font-size:12px}}</style></head><body>
<h1>{title}</h1><div class="meta"><b>Universo:</b> {symbols or 'No especificado'}<br><b>Generado (UTC):</b> {report_meta['generated_at_utc']}<br><b>Periodo OOS:</b> {html.escape(str(method.get('oos_start')))} a {html.escape(str(method.get('oos_end')))}<br><b>Ventana:</b> {html.escape(str(method.get('window_months')))} meses</div>
<h2>Resumen de modelos</h2>{summary_html}<h2>Validación rolling y holdout final</h2>{segments_html}<h2>Estabilidad de pesos</h2>{stability_html}<h2>Estabilidad de parámetros</h2>{params_html}<h2>Detalle mensual (máximo 30 filas)</h2>{monthly_preview}
<h2>Limitaciones e interpretación</h2><ul>{notes}</ul><p class="small">Los archivos CSV contienen las tablas completas. El manifiesto JSON registra parámetros, alcance y nombres de archivos; los hashes SHA-256 están en hashes.json.</p></body></html>'''
    (work / "informe.html").write_text(page, encoding="utf-8")

    hashes = {}
    for file in sorted(work.iterdir()):
        if file.is_file():
            hashes[file.name] = sha256(file.read_bytes()).hexdigest()
    (work / "hashes.json").write_text(json.dumps(hashes, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = out / f"{stem}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(work.iterdir()):
            zf.write(file, arcname=f"{stem}/{file.name}")
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"El paquete de informe no superó la verificación ZIP: {bad}")
    return {"archive": str(archive), "html": str(work / "informe.html"), "manifest": str(work / "manifiesto.json"), "files": sorted(p.name for p in work.iterdir())}
