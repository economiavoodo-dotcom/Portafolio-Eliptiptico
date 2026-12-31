import pandas as pd

REQUIRED = {"symbol", "date", "open", "high", "low", "close"}


def validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")
    rows = []
    for symbol, g in df.groupby("symbol", sort=False):
        dates = pd.to_datetime(g["date"], errors="coerce", utc=True)
        prices = g[["open", "high", "low", "close"]]
        rows.extend([
            {"symbol": symbol, "check": "invalid_dates", "count": int(dates.isna().sum())},
            {"symbol": symbol, "check": "duplicate_dates", "count": int(dates.duplicated().sum())},
            {"symbol": symbol, "check": "null_ohlc", "count": int(prices.isna().any(axis=1).sum())},
            {"symbol": symbol, "check": "nonpositive_prices", "count": int((prices <= 0).any(axis=1).sum())},
            {"symbol": symbol, "check": "invalid_ohlc_range", "count": int(((prices.high < prices[["open","close","low"]].max(axis=1)) | (prices.low > prices[["open","close","high"]].min(axis=1))).sum())},
        ])
    return pd.DataFrame(rows)
