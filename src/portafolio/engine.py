from pathlib import Path
import pandas as pd
from .data.quality import validate_ohlc
from .comparison import drop_incomplete_month, returns_for, solve_portfolio


def load_downloaded_data(raw_dir: str | Path) -> pd.DataFrame:
    files = list(Path(raw_dir).glob("*_MN1.csv"))
    if not files:
        raise FileNotFoundError(f"No hay descargas MN1 en {raw_dir}. Ejecuta primero el comando download.")
    data = pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in files], ignore_index=True)
    return drop_incomplete_month(data)


def run_analysis(cfg: dict, portfolio_id: str | None = None):
    data = load_downloaded_data(cfg["storage"]["raw_dir"])
    p_cfg = next((p for p in cfg["portfolios"] if p["id"] == portfolio_id), None) if portfolio_id else cfg["portfolios"][0]
    if p_cfg is None:
        raise KeyError(f"No existe cartera: {portfolio_id}")
    u_cfg = next(u for u in cfg["universes"] if u["id"] == p_cfg["universe_id"])
    quality = validate_ohlc(data[data.symbol.isin(u_cfg["symbols"])])
    returns = returns_for(data, u_cfg["symbols"])
    out = solve_portfolio(returns, p_cfg)
    m = out["metrics"]
    result = {**m, "objective": m["objetivo"], "symbols": out["symbols"], "weights": out["weights"],
              "expected_return": m["retorno_neto_mensual"], "volatility": m["volatilidad_mensual"],
              "quality_issues": quality[quality["count"] > 0].to_dict("records"),
              "observations": len(returns), "date_start": str(returns.index.min()), "date_end": str(returns.index.max())}
    return result, returns, quality
