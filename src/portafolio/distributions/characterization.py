"""Empirical diagnostics motivated by invariance and normality characterizations.

These are diagnostics, not proofs of the book's population theorems.
"""
from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import energy_distance, norm


def orthogonal_invariance_diagnostic(samples: ArrayLike, transform: ArrayLike, *,
                                     random_state: int = 1234) -> dict[str, float]:
    """Compare one sample with its orthogonal transform using energy distance.

    This is a sample diagnostic; calibration/p-values are deliberately not claimed.
    """
    x = np.asarray(samples, dtype=float)
    q = np.asarray(transform, dtype=float)
    if x.ndim != 2 or x.shape[0] < 5 or not np.isfinite(x).all():
        raise ValueError("samples debe ser una matriz finita con al menos 5 filas")
    p = x.shape[1]
    if q.shape != (p, p) or not np.isfinite(q).all() or not np.allclose(q.T @ q, np.eye(p), atol=1e-8):
        raise ValueError("transform debe ser una matriz ortogonal")
    # Project onto random directions to use the univariate energy distance.
    rng = np.random.default_rng(random_state)
    directions = rng.normal(size=(min(32, max(8, 2*p)), p))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    distances = [energy_distance(x @ v, (x @ q.T) @ v) for v in directions]
    return {"mean_projection_energy_distance": float(np.mean(distances)),
            "max_projection_energy_distance": float(np.max(distances)),
            "directions": int(len(distances))}


def independence_normality_characterization(x: ArrayLike, projection_a: ArrayLike,
                                            projection_b: ArrayLike) -> dict[str, float | bool]:
    """Check two linear projections for empirical independence using distance covariance.

    In an elliptical population, exact independence of two nondegenerate projections
    characterizes normality under the book's assumptions. A finite sample cannot
    establish exact independence; this function reports an empirical dependence score.
    """
    from scipy.spatial.distance import pdist, squareform
    data = np.asarray(x, dtype=float)
    a = np.asarray(projection_a, dtype=float).reshape(-1)
    b = np.asarray(projection_b, dtype=float).reshape(-1)
    if data.ndim != 2 or data.shape[0] < 8 or not np.isfinite(data).all():
        raise ValueError("x debe ser una matriz finita con al menos 8 observaciones")
    if a.size != data.shape[1] or b.size != data.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("proyecciones incompatibles")
    u, v = data @ a, data @ b
    if np.std(u) == 0 or np.std(v) == 0: raise ValueError("Las proyecciones deben ser no degeneradas")
    A, B = squareform(pdist(u[:, None])), squareform(pdist(v[:, None]))
    A -= A.mean(0)[None, :] + A.mean(1)[:, None] - A.mean()
    B -= B.mean(0)[None, :] + B.mean(1)[:, None] - B.mean()
    dcov2 = max(float(np.mean(A*B)), 0.0)
    dvarx = max(float(np.mean(A*A)), 0.0)
    dvary = max(float(np.mean(B*B)), 0.0)
    denom = np.sqrt(dvarx*dvary)
    dcor = np.sqrt(dcov2/denom) if denom > 0 else float('nan')
    return {"distance_correlation": float(dcor), "sample_size": int(data.shape[0]),
            "empirical_dependence_detected": bool(dcor > 0.1)}
