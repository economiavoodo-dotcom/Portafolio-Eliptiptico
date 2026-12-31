"""Selección fundamental y cuantitativa de instrumentos."""
from .screener import (
    FUNDAMENTAL_METRICS,
    STATISTICAL_METRICS,
    SelectionResult,
    build_selection_universe,
    compute_return_statistics,
    latest_fundamentals_asof,
)

__all__ = [
    "FUNDAMENTAL_METRICS", "STATISTICAL_METRICS", "SelectionResult",
    "build_selection_universe", "compute_return_statistics", "latest_fundamentals_asof",
]
