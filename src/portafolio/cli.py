import argparse
from pathlib import Path
import pandas as pd
from .comparison import compare_portfolios, export_comparison
from .config import load_config
from .data.mt5 import download_many
from .engine import load_downloaded_data, run_analysis
from .data.quality import validate_ohlc


def main():
    parser = argparse.ArgumentParser(description="Motor de análisis de carteras")
    parser.add_argument("command", choices=["download", "validate", "analyze", "compare"])
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--portfolio", default=None)
    args = parser.parse_args()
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
