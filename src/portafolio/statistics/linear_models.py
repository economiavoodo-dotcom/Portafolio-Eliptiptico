"""Multivariate linear-model inference from Chapter 9.

Matrices follow the book's convention: X is p x n (variables x observations),
Z is q x n (regressors x observations), and B is p x q. No observations are
silently removed or imputed. Scatter and covariance are kept distinct.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigvalsh

FloatArray = NDArray[np.float64]


def _matrix(value: ArrayLike, name: str) -> FloatArray:
    out = np.asarray(value, dtype=float)
    if out.ndim != 2 or not np.isfinite(out).all():
        raise ValueError(f"{name} debe ser una matriz 2D finita")
    return out


def _sym_pd(value: ArrayLike, name: str = "matrix") -> FloatArray:
    a = _matrix(value, name)
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} debe ser cuadrada")
    a = (a + a.T) / 2
    if np.linalg.eigvalsh(a).min() <= 0:
        raise ValueError(f"{name} debe ser definida positiva")
    return a


@dataclass(frozen=True)
class MultivariateRegressionFit:
    coefficients: FloatArray  # p x q
    fitted: FloatArray        # p x n
    residuals: FloatArray     # p x n
    residual_sscp: FloatArray # p x p
    rank_design: int
    observations: int
    variables: int
    regressors: int

    def coefficient_covariance(self, sigma: ArrayLike) -> FloatArray:
        """Cov(vec(Bhat)) = (ZZ')^-1 kron Sigma, under finite covariance."""
        s = _sym_pd(sigma, "sigma")
        if s.shape != (self.variables, self.variables):
            raise ValueError("sigma tiene dimensiones incompatibles")
        # With column-major vec(Bhat), covariance is (ZZ')^-1 ⊗ Sigma.
        gram_inv = np.linalg.inv(self._design_crossproduct)
        return np.kron(gram_inv, s)

    _design_crossproduct: FloatArray | None = None


def fit_multivariate_regression(X: ArrayLike, Z: ArrayLike) -> MultivariateRegressionFit:
    """OLS/MLE coefficient estimator Bhat = X Z' (Z Z')^-1 (book 9.3)."""
    x, z = _matrix(X, "X"), _matrix(Z, "Z")
    p, n = x.shape
    q, nz = z.shape
    if nz != n:
        raise ValueError("X y Z deben contener el mismo número de observaciones")
    if np.linalg.matrix_rank(z) != q:
        raise ValueError("Z no tiene rango completo por filas")
    if p + q > n:
        raise ValueError("El modelo del capítulo 9 requiere p + q <= n")
    zz = z @ z.T
    b = (x @ z.T) @ np.linalg.inv(zz)
    fitted = b @ z
    residuals = x - fitted
    sscp = residuals @ residuals.T
    sscp = (sscp + sscp.T) / 2
    return MultivariateRegressionFit(b, fitted, residuals, sscp, q, n, p, q, zz)


def unbiased_scatter(fit: MultivariateRegressionFit, psi_prime_zero: float) -> FloatArray:
    """Unbiased Sigma estimator from Theorem 9.3; requires finite second moment."""
    if not np.isfinite(psi_prime_zero) or psi_prime_zero >= 0:
        raise ValueError("psi_prime_zero debe ser finito y negativo")
    df = fit.observations - fit.regressors
    return fit.residual_sscp / (-2.0 * psi_prime_zero * df)


def mle_scatter_from_radial_mode(fit: MultivariateRegressionFit, radial_mode: float) -> FloatArray:
    """Chapter 9.1 MLE scale formula; radial_mode is the positive z-hat in the book."""
    if not np.isfinite(radial_mode) or radial_mode <= 0:
        raise ValueError("radial_mode debe ser positivo y finito")
    return fit.residual_sscp * (fit.variables / radial_mode)


@dataclass(frozen=True)
class MultivariateHypothesisResult:
    wilks_lambda: float
    roots: FloatArray
    hypothesis_sscp: FloatArray
    error_sscp: FloatArray
    lrt_statistic: float
    p_value_rao_approx: float | None
    f_statistic_rao_approx: float | None
    numerator_df_rao: float | None
    denominator_df_rao: float | None
    calibration: str


def _logdet_pd(a: FloatArray, label: str) -> float:
    sign, value = np.linalg.slogdet((a + a.T) / 2)
    if sign <= 0:
        raise ValueError(f"{label} no es definida positiva; no se puede calcular Wilks")
    return float(value)


def test_regression_coefficients(
    X: ArrayLike, Z: ArrayLike, q1: int, *, null_value: ArrayLike | None = None,
) -> MultivariateHypothesisResult:
    """Test H0: first q1 coefficient columns equal null_value (default zero).

    Returns Wilks' Lambda and characteristic roots. The p-value is Rao's
    conventional F approximation, explicitly labelled approximate; the book
    states the null law coincides with the normal-theory law under its model.
    """
    x, z = _matrix(X, "X"), _matrix(Z, "Z")
    q, n = z.shape
    p = x.shape[0]
    if x.shape[1] != n or not 1 <= q1 < q:
        raise ValueError("Dimensiones incompatibles o q1 fuera de 1,...,q-1")
    z1, z2 = z[:q1], z[q1:]
    full = fit_multivariate_regression(x, z)
    b0 = np.zeros((p, q1)) if null_value is None else _matrix(null_value, "null_value")
    if b0.shape != (p, q1):
        raise ValueError("null_value debe tener dimensión p x q1")
    # Restricted model: X - B1*Z1 regressed on nuisance regressors Z2.
    adjusted = x - b0 @ z1
    reduced = fit_multivariate_regression(adjusted, z2)
    e = full.residual_sscp
    h = reduced.residual_sscp - e
    h = (h + h.T) / 2
    # Numerical roundoff can create tiny negative eigenvalues in H.
    eval_h = np.linalg.eigvalsh(h)
    if eval_h.min() < -1e-7 * max(1.0, np.linalg.norm(h, ord=2)):
        raise ValueError("La matriz de hipótesis no es semidefinida positiva")
    h_vals, h_vecs = np.linalg.eigh(h)
    h = (h_vecs * np.maximum(h_vals, 0.0)) @ h_vecs.T
    roots = np.maximum(eigvalsh(h, e), 0.0)
    log_wilks = _logdet_pd(e, "E") - _logdet_pd(e + h, "E+H")
    wilks = float(np.exp(min(0.0, log_wilks)))
    lrt = float(-n * log_wilks)

    # The chapter identifies the null law with the normal-theory U distribution.
    # This release exposes the exact invariant statistic and roots, but does not
    # approximate that finite-sample law with an unverified generic F formula.
    f_stat = pval = None
    df1_out = df2_out = None
    calibration = ("No p-value reported: Wilks Lambda and characteristic roots are "
                   "available; exact U_{p,q1,n-q} calibration is pending.")
    return MultivariateHypothesisResult(wilks, roots, h, e, lrt, pval, f_stat, df1_out, df2_out, calibration)


def conditional_matrix_mean(
    X: ArrayLike, M: ArrayLike, Sigma: ArrayLike, Phi: ArrayLike,
    A: ArrayLike, B: ArrayLike, Y: ArrayLike,
) -> FloatArray:
    """E[X|Y=AXB] for a matrix-variate elliptical model (Lemma 9.5a)."""
    x, m = _matrix(X, "X"), _matrix(M, "M")
    sig, phi = _sym_pd(Sigma, "Sigma"), _sym_pd(Phi, "Phi")
    a, b, y = _matrix(A, "A"), _matrix(B, "B"), _matrix(Y, "Y")
    if x.shape != m.shape or sig.shape != (x.shape[0], x.shape[0]) or phi.shape != (x.shape[1], x.shape[1]):
        raise ValueError("Dimensiones incompatibles entre X, M, Sigma y Phi")
    if a.shape[1] != x.shape[0] or b.shape[0] != x.shape[1] or y.shape != (a.shape[0], b.shape[1]):
        raise ValueError("Dimensiones incompatibles entre A, B e Y")
    if np.linalg.matrix_rank(a) != a.shape[0] or np.linalg.matrix_rank(b) != b.shape[1]:
        raise ValueError("A y B deben tener rango completo")
    left = sig @ a.T @ np.linalg.inv(a @ sig @ a.T)
    right = np.linalg.inv(b.T @ phi @ b) @ b.T @ phi
    return m + left @ (y - a @ m @ b) @ right


def conditional_matrix_covariance_multiplier(
    Sigma: ArrayLike, A: ArrayLike, k: float,
) -> FloatArray:
    """Conditional covariance for Lemma 9.5b special case B=Phi=I_n.

    k is generator/data-dependent (-2 psi'_q(...)); it is deliberately supplied
    by caller rather than guessed from the distribution family.
    """
    sig = _sym_pd(Sigma, "Sigma")
    a = _matrix(A, "A")
    if a.shape[1] != sig.shape[0] or np.linalg.matrix_rank(a) != a.shape[0]:
        raise ValueError("A debe tener rango completo por filas y dimensión compatible")
    if not np.isfinite(k) or k < 0:
        raise ValueError("k debe ser finito y no negativo")
    out = sig - sig @ a.T @ np.linalg.inv(a @ sig @ a.T) @ a @ sig
    return float(k) * ((out + out.T) / 2)


def random_effects_posterior(
    X: ArrayLike, B: ArrayLike, M: ArrayLike, Sigma1: ArrayLike, Sigma2: ArrayLike,
    *, k: float | None = None,
) -> tuple[FloatArray, FloatArray | None]:
    """Conditional mean and optional covariance from Theorem 9.11.

    X = B Z + V, with random Z and elliptical joint vector (V', Z')'.
    The covariance is returned only when caller supplies the generator-specific k.
    """
    x, b, m = _matrix(X, "X"), _matrix(B, "B"), _matrix(M, "M")
    s1, s2 = _sym_pd(Sigma1, "Sigma1"), _sym_pd(Sigma2, "Sigma2")
    p, n = x.shape
    q = b.shape[1]
    if b.shape[0] != p or m.shape != (q, n) or s1.shape != (q, q) or s2.shape != (p, p):
        raise ValueError("Dimensiones incompatibles en el modelo de efectos aleatorios")
    if np.linalg.matrix_rank(b) != q:
        raise ValueError("B debe tener rango completo por columnas")
    total = b @ s1 @ b.T + s2
    gain = s1 @ b.T @ np.linalg.inv(total)
    mean = m + gain @ (x - b @ m)
    if k is None:
        return mean, None
    if not np.isfinite(k) or k < 0:
        raise ValueError("k debe ser finito y no negativo")
    cov = k * (s1 - gain @ b @ s1)
    return mean, (cov + cov.T) / 2

# Prevent pytest from treating the public statistical routine as a test when
# imported into a test module with `from ... import *` or explicit imports.
test_regression_coefficients.__test__ = False


@dataclass(frozen=True)
class MultivariateRegressionDiagnostics:
    """Per-response fit diagnostics; values preserve the response row order."""
    r_squared: FloatArray
    adjusted_r_squared: FloatArray
    rmse: FloatArray
    residual_std: FloatArray
    residual_correlation: FloatArray
    design_condition_number: float
    residual_degrees_freedom: int


@dataclass(frozen=True)
class OutOfSampleRegressionResult:
    """Chronological holdout evaluation for a multivariate regression."""
    fit: MultivariateRegressionFit
    predictions: FloatArray
    actual: FloatArray
    rmse: FloatArray
    mae: FloatArray
    out_of_sample_r_squared: FloatArray
    train_observations: int
    test_observations: int


def predict_multivariate_regression(coefficients: ArrayLike, Z: ArrayLike) -> FloatArray:
    """Predict p response series from q regressors (B is p x q; Z is q x n)."""
    b, z = _matrix(coefficients, "coefficients"), _matrix(Z, "Z")
    if b.shape[1] != z.shape[0]:
        raise ValueError("Las dimensiones de coefficients y Z no son compatibles")
    return b @ z


def diagnose_multivariate_regression(
    fit: MultivariateRegressionFit, *, has_intercept: bool = True,
) -> MultivariateRegressionDiagnostics:
    """Compute per-response R², adjusted R², RMSE and residual correlation.

    R² is centered when has_intercept=True and uncentered otherwise. The
    residual standard deviation uses n-q degrees of freedom. These are
    descriptive diagnostics, not evidence of causality or model stability.
    """
    if not isinstance(fit, MultivariateRegressionFit):
        raise TypeError("fit debe ser MultivariateRegressionFit")
    x = fit.fitted + fit.residuals
    if has_intercept:
        centered = x - x.mean(axis=1, keepdims=True)
        total_ss = np.sum(centered * centered, axis=1)
    else:
        total_ss = np.sum(x * x, axis=1)
    residual_ss = np.sum(fit.residuals * fit.residuals, axis=1)
    if np.any(total_ss <= 0):
        raise ValueError("R² no está definido para una variable respuesta constante")
    r2 = 1.0 - residual_ss / total_ss
    df = fit.observations - fit.regressors
    if df <= 0:
        raise ValueError("No hay grados de libertad residuales")
    adjusted = 1.0 - (1.0 - r2) * ((fit.observations - (1 if has_intercept else 0)) / df)
    rmse = np.sqrt(residual_ss / fit.observations)
    residual_std = np.sqrt(residual_ss / df)
    if fit.variables == 1:
        corr = np.ones((1, 1), dtype=float)
    else:
        corr = np.corrcoef(fit.residuals)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 1.0)
    design_condition = float(np.linalg.cond(fit._design_crossproduct)) ** 0.5
    return MultivariateRegressionDiagnostics(
        r2, adjusted, rmse, residual_std, corr, design_condition, df
    )


def evaluate_multivariate_regression_oos(
    X: ArrayLike, Z: ArrayLike, train_observations: int,
) -> OutOfSampleRegressionResult:
    """Fit on the earliest observations and score the untouched later holdout.

    Inputs must already be ordered chronologically (oldest to newest). This
    function never shuffles, imputes, or removes observations. Include a row
    of ones in Z when an intercept is desired.
    """
    x, z = _matrix(X, "X"), _matrix(Z, "Z")
    if x.shape[1] != z.shape[1]:
        raise ValueError("X y Z deben contener el mismo número de observaciones")
    n = x.shape[1]
    if not isinstance(train_observations, (int, np.integer)):
        raise ValueError("train_observations debe ser entero")
    if not (1 <= train_observations < n):
        raise ValueError("train_observations debe dejar observaciones para entrenamiento y prueba")
    x_train, z_train = x[:, :train_observations], z[:, :train_observations]
    x_test, z_test = x[:, train_observations:], z[:, train_observations:]
    fit = fit_multivariate_regression(x_train, z_train)
    predictions = predict_multivariate_regression(fit.coefficients, z_test)
    errors = x_test - predictions
    rmse = np.sqrt(np.mean(errors * errors, axis=1))
    mae = np.mean(np.abs(errors), axis=1)
    baseline = x_train.mean(axis=1, keepdims=True)
    baseline_ss = np.sum((x_test - baseline) ** 2, axis=1)
    error_ss = np.sum(errors ** 2, axis=1)
    oos_r2 = np.full(x.shape[0], np.nan, dtype=float)
    valid = baseline_ss > 0
    oos_r2[valid] = 1.0 - error_ss[valid] / baseline_ss[valid]
    return OutOfSampleRegressionResult(
        fit, predictions, x_test.copy(), rmse, mae, oos_r2,
        x_train.shape[1], x_test.shape[1]
    )
