import pandas as pd


def estimate_moments(returns: pd.DataFrame, min_observations: int = 3):
    clean = returns.dropna(axis=1, how="all")
    counts = clean.count()
    insufficient = counts[counts < min_observations]
    if not insufficient.empty:
        raise ValueError(f"Instrumentos con observaciones insuficientes: {insufficient.to_dict()}")
    # Estimación por casos completos para que media y covarianza usen la misma muestra.
    aligned = clean.dropna(axis=0, how="any")
    if len(aligned) < min_observations:
        raise ValueError(f"Solo hay {len(aligned)} observaciones completas; se requieren {min_observations}")
    return aligned.mean(), aligned.cov(), aligned
