from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for key in ("project", "mt5", "storage", "universes", "portfolios"):
        if key not in cfg:
            raise ValueError(f"Falta la sección obligatoria '{key}' en la configuración")
    if cfg["project"].get("primary_timeframe") != "MN1":
        raise ValueError("La especificación establece MN1 como frecuencia principal")
    if cfg["project"].get("return_type") not in {"simple", "log"}:
        raise ValueError("return_type debe ser 'simple' o 'log'")
    return cfg
