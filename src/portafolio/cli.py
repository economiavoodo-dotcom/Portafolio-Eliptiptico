import argparse
from pathlib import Path
import pandas as pd
from .audit_open import audit_open_positions, export_open_audit, format_audit_summary
from .comparison import compare_portfolios, export_comparison, returns_for
from .config import load_config
from .data.mt5 import download_many
from .engine import load_downloaded_data, run_analysis
from .data.quality import validate_ohlc


def main():
    parser = argparse.ArgumentParser(description="Motor de análisis de carteras")
    parser.add_argument("command", choices=["download", "validate", "analyze", "compare", "audit-open"])
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--portfolio", default=None)
    parser.add_argument("--report", default=None, help="Ruta a ReportTrade-*.xlsx de MT5 (para audit-open)")
    parser.add_argument("--raw-dir", default="data/raw", help="Carpeta con CSV *_MN1.csv (opcional para audit-open)")
    parser.add_argument("--out", default="reports", help="Carpeta de salida del informe (para audit-open)")
    parser.add_argument("--student-t-df", type=float, default=5.0, help="Grados de libertad Student-t (>2) para VaR")
    args = parser.parse_args()
    if args.command == "audit-open":
        if not args.report:
            parser.error("audit-open requiere --report <ruta_a_ReportTrade.xlsx>")
        returns_df = None
        raw_path = Path(args.raw_dir)
        if raw_path.exists() and list(raw_path.glob("*_MN1.csv")):
            raw = load_downloaded_data(raw_path)
            available = sorted(raw["symbol"].unique().tolist())
            if len(available) >= 2:
                try:
                    returns_df = returns_for(raw, available)
                except ValueError:
                    returns_df = None
        audit = audit_open_positions(args.report, returns_df=returns_df, student_t_df=args.student_t_df)
        paths = export_open_audit(audit, args.out)
        print(format_audit_summary(audit))
        print(f"\nInforme HTML: {paths['html']}")
        return
    cfg = load_config(args.config)
    if args.command == "download":
        paths, catalog = download_many(cfg)
        print("Descargas:", *paths, sep="\n - ")
        print("\nCatálogo:\n", catalog.to_string(index=False))
    elif args.command == "validate":
        df = load_downloaded_data(cfg["storage"]["raw_dir"])
        report = validate_ohlc(df)
        out = Path(cfg["storage"]["processed_dir"]) / "quality_report.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(out, index=False)
        print(report.to_string(index=False)); print(f"\nInforme: {out}")
    elif args.command == "compare":
        ids = args.portfolio.split(",") if args.portfolio else None
        comp = compare_portfolios(load_downloaded_data(cfg["storage"]["raw_dir"]), cfg, ids)
        path = export_comparison(comp, cfg["storage"]["processed_dir"])
        print(comp["table"].to_string()); print("\nPROPORCIONES\n", comp["weights"].to_string(na_rep="-"))
        print(f"\nInforme: {path}")
    else:
        result, returns, quality = run_analysis(cfg, args.portfolio)
        print("Resultado:", result)
        out = Path(cfg["storage"]["processed_dir"]); out.mkdir(parents=True, exist_ok=True)
        returns.to_csv(out / "monthly_returns.csv")
        quality.to_csv(out / "quality_report.csv", index=False)
        pd.DataFrame({"symbol": result["symbols"], "weight": result["weights"]}).to_csv(out / "portfolio_weights.csv", index=False)
        print(f"Archivos guardados en {out}")

if __name__ == "__main__":
    main()
