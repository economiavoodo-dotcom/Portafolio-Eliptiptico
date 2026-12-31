import numpy as np
import pytest

from portafolio.statistics.estimation import (
    estimate_normal, estimate_student_t, estimate_oas, estimate_tyler,
    estimate_ledoit_wolf, estimate,
)


def sample(seed=17, n=500, p=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(p, p))
    cov = a @ a.T / p + np.eye(p) * 0.2
    return rng.multivariate_normal(np.arange(p) * 0.1, cov, size=n)


def test_normal_mle_and_unbiased_denominators():
    x = sample()
    mle = estimate_normal(x)
    unbiased = estimate_normal(x, unbiased=True)
    assert np.allclose(mle.location, x.mean(axis=0))
    assert np.allclose(mle.scatter, np.cov(x, rowvar=False, bias=True))
    assert np.allclose(unbiased.scatter, np.cov(x, rowvar=False, bias=False))
    assert mle.covariance is not None


def test_student_t_estimation_and_scatter_covariance_distinction():
    rng = np.random.default_rng(8)
    x = rng.standard_t(df=5, size=(800, 3)) @ np.array([[1.0, .2, .1], [.1, 1.2, .2], [.0, .1, .8]])
    fit = estimate_student_t(x, df=5)
    assert fit.scatter.shape == (3, 3)
    assert fit.log_likelihood is not None
    assert fit.covariance is not None
    assert np.all(np.linalg.eigvalsh(fit.scatter) > 0)
    cauchy = estimate_student_t(x, df=1)
    assert cauchy.covariance is None


def test_oas_is_positive_definite_and_marked_regularized():
    fit = estimate_oas(sample())
    assert np.all(np.linalg.eigvalsh(fit.scatter) > 0)
    assert 0 <= fit.shrinkage <= 1
    assert "regularizado" in fit.notes[0]


def test_tyler_shape_trace_and_no_covariance_claim():
    fit = estimate_tyler(sample())
    assert np.isclose(np.trace(fit.scatter), 3.0)
    assert fit.covariance is None
    assert fit.estimator == "tyler"


def test_ledoit_wolf():
    fit = estimate_ledoit_wolf(sample())
    assert fit.scatter.shape == (3, 3)
    assert 0 <= fit.shrinkage <= 1


def test_invalid_missing_data_rejected():
    x = sample()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        estimate_normal(x)


def test_dispatcher_rejects_unknown_method():
    with pytest.raises(ValueError, match="desconocido"):
        estimate(sample(), "guess")


def test_matrix_variate_chapter7_estimators():
    from portafolio.statistics.estimation import (
        matrix_variate_location_mle, matrix_variate_common_location_mle,
        matrix_variate_scatter_mle,
    )
    rng = np.random.default_rng(3)
    p, n = 2, 8
    x = rng.normal(size=(p, n))
    phi = np.eye(n)
    assert np.array_equal(matrix_variate_location_mle(x), x)
    mu = matrix_variate_common_location_mle(x, phi, np.ones(n))
    assert np.allclose(mu, x.mean(axis=1))
    scatter = matrix_variate_scatter_mle(x, np.zeros_like(x), phi, radial_mode=p*n)
    assert np.allclose(scatter, x @ x.T / n)
