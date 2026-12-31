import numpy as np
import pandas as pd


def close_matrix(df: pd.DataFrame, price_field: str = "close") -> pd.DataFrame:
    if not {"date", "symbol", price_field}.issubset(df.columns):
        raise ValueError("Se requieren date, symbol y la columna de precio seleccionada")
    x = df.pivot(index="date", columns="symbol", values=price_field).sort_index()
    if x.index.has_duplicates:
        raise ValueError("Hay fechas duplicadas; resolver antes de calcular rendimientos")
    return x


def calculate_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    if method == "simple":
        out = prices.pct_change(fill_method=None)
    elif method == "log":
        if (prices <= 0).any().any():
            raise ValueError("Los rendimientos logarítmicos requieren precios positivos")
        out = np.log(prices / prices.shift(1))
    else:
        raise ValueError("method debe ser simple o log")
    # No se imputan observaciones faltantes.
    return out.dropna(how="all")
