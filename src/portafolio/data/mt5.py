from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

TIMEFRAMES = {"MN1": "TIMEFRAME_MN1", "D1": "TIMEFRAME_D1", "W1": "TIMEFRAME_W1", "H4": "TIMEFRAME_H4"}


class MT5ConnectionError(RuntimeError):
    pass


class MT5Client:
    """Adaptador MT5 de solo lectura. No contiene funciones de trading."""
    def __init__(self, path: str | None = None):
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise MT5ConnectionError("Falta MetaTrader5. Instala con: pip install -e '.[mt5]'") from exc
        self.mt5 = mt5
        self.path = path

    def __enter__(self):
        ok = self.mt5.initialize(path=self.path) if self.path else self.mt5.initialize()
        if not ok:
            code, message = self.mt5.last_error()
            raise MT5ConnectionError(f"No se pudo inicializar MT5 ({code}): {message}. Abre y conecta MT5.")
        return self

    def __exit__(self, *_):
        self.mt5.shutdown()

    def symbol_metadata(self, symbol: str) -> dict:
        """Devuelve metadatos del broker para consulta; no estima parámetros ausentes."""
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise ValueError(f"El símbolo '{symbol}' no existe en esta instalación de MT5")
        fields = (
            "name", "path", "description", "currency_base", "currency_profit", "currency_margin",
            "digits", "point", "trade_contract_size", "trade_tick_size", "trade_tick_value",
            "spread", "trade_mode", "volume_min", "volume_max", "volume_step",
            "margin_initial", "margin_maintenance", "swap_long", "swap_short", "swap_mode",
        )
        result = {key: getattr(info, key, None) for key in fields}
        result["source"] = "MetaTrader5.symbol_info"
        result["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return result

    def download(self, symbol: str, timeframe: str, date_from: str, date_to: str | None = None) -> pd.DataFrame:
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Periodicidad no soportada: {timeframe}. Opciones: {list(TIMEFRAMES)}")
        tf = getattr(self.mt5, TIMEFRAMES[timeframe])
        start = datetime.fromisoformat(date_from)
        end = datetime.fromisoformat(date_to) if date_to else datetime.now()
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise ValueError(f"El símbolo '{symbol}' no existe en esta instalación de MT5")
        if not info.visible and not self.mt5.symbol_select(symbol, True):
            raise RuntimeError(f"No se pudo habilitar '{symbol}' en Market Watch")
        rates = self.mt5.copy_rates_range(symbol, tf, start, end)
        if rates is None:
            code, message = self.mt5.last_error()
            raise RuntimeError(f"Error descargando {symbol}: ({code}) {message}")
        if len(rates) == 0:
            raise RuntimeError(f"MT5 no devolvió barras para {symbol} entre {start} y {end}")
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"time":"date", "tick_volume":"tick_volume", "real_volume":"real_volume"})
        df.insert(0, "symbol", symbol)
        df.insert(1, "timeframe", timeframe)
        df["price_adjustment_status"] = "unknown"
        df["source"] = "MetaTrader5"
        return df


def download_many(cfg: dict) -> tuple[list[Path], pd.DataFrame]:
    storage = cfg["storage"]
    raw_dir = Path(storage["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames, paths = [], []
    with MT5Client(cfg["mt5"].get("path")) as client:
        for symbol in cfg["mt5"]["symbols"]:
            df = client.download(symbol, cfg["mt5"].get("timeframe", "MN1"), cfg["mt5"]["date_from"], cfg["mt5"].get("date_to"))
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in symbol)
            path = raw_dir / f"{safe}_{cfg['mt5'].get('timeframe','MN1')}.csv"
            df.to_csv(path, index=False)
            paths.append(path)
            frames.append(df)
    all_data = pd.concat(frames, ignore_index=True)
    catalog_path = Path(storage["catalog_file"])
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog = all_data.groupby("symbol", as_index=False).agg(
        timeframe=("timeframe", "first"), first_date=("date", "min"), last_date=("date", "max"),
        bars=("date", "count"), source=("source", "first"), price_adjustment_status=("price_adjustment_status", "first")
    )
    catalog.to_csv(catalog_path, index=False)
    return paths, catalog
