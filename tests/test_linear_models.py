import numpy as np
import pytest
from portafolio.statistics.linear_models import (
    fit_multivariate_regression, unbiased_scatter, mle_scatter_from_radial_mode,
    test_regression_coefficients, conditional_matrix_mean,
    conditional_matrix_covariance_multiplier, random_effects_posterior,
)


def test_multivariate_regression_recovers_coefficients():
    z = np.array([[1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 4, 5]], dtype=float)
    b = np.array([[2.0, 0.5], [-1.0, 2.0]])
    x = b @ z
    fit = fit_multivariate_regression(x, z)
    np.testing.assert_allclose(fit.coefficients, b, atol=1e-12)
    np.testing.assert_allclose(fit.residual_sscp, 0, atol=1e-12)


def test_scatter_estimators_validate_parameters():
    z = np.array([[1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 4, 5]], dtype=float)
    x = np.array([[1, 2, 2, 4, 5, 6], [2, 1, 4, 3, 7, 8]], dtype=float)
    fit = fit_multivariate_regression(x, z)
    assert np.linalg.eigvalsh(unbiased_scatter(fit, -0.5)).min() >= -1e-10
    assert np.linalg.eigvalsh(mle_scatter_from_radial_mode(fit, 2.0)).min() >= -1e-10
    with pytest.raises(ValueError):
        unbiased_scatter(fit, 0)


def test_regression_hypothesis_returns_wilks_and_roots():
    rng = np.random.default_rng(21)
    n = 80
    z = np.vstack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    b = np.array([[0.2, 1.5, 0.0], [-0.1, -1.0, 0.0]])
    x = b @ z + rng.normal(size=(2, n))
    result = test_regression_coefficients(x, z, 1)
    assert 0 < result.wilks_lambda <= 1
    assert result.roots.shape == (2,)
    assert result.p_value_rao_approx is None
    assert "calibration is pending" in result.calibration


def test_conditional_matrix_mean_identity_observation():
    x = np.array([[1., 2.], [3., 4.]])
    m = np.zeros_like(x)
    sigma = np.array([[2., .2], [.2, 1.]])
    phi = np.eye(2)
    a = np.eye(2)
    b = np.eye(2)
    got = conditional_matrix_mean(x, m, sigma, phi, a, b, x)
    np.testing.assert_allclose(got, x)


def test_conditional_covariance_and_random_effects():
    sigma = np.array([[2., .2], [.2, 1.]])
    a = np.array([[1., 0.]])
    cov = conditional_matrix_covariance_multiplier(sigma, a, 0.5)
    np.testing.assert_allclose(cov[0], 0, atol=1e-12)
    x = np.array([[1., 2.], [0.5, 1.]])
    b = np.array([[1.], [0.5]])
    m = np.zeros((1, 2))
    s1 = np.array([[1.]])
    s2 = np.eye(2)
    mean, post_cov = random_effects_posterior(x, b, m, s1, s2, k=1.0)
    assert mean.shape == (1, 2)
    assert post_cov.shape == (1, 1)
    assert np.linalg.eigvalsh(post_cov).min() >= -1e-12


def test_multivariate_diagnostics_and_predictions():
    from portafolio.statistics.linear_models import (
        diagnose_multivariate_regression, predict_multivariate_regression,
    )
    rng = np.random.default_rng(42)
    n = 120
    z = np.vstack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    b = np.array([[0.01, 0.7, -0.2], [-0.02, -0.4, 0.9]])
    x = b @ z + rng.normal(scale=0.01, size=(2, n))
    fit = fit_multivariate_regression(x, z)
    diagnostics = diagnose_multivariate_regression(fit)
    assert np.all(diagnostics.r_squared > 0.99)
    assert diagnostics.residual_correlation.shape == (2, 2)
    assert diagnostics.residual_degrees_freedom == n - z.shape[0]
    np.testing.assert_allclose(predict_multivariate_regression(fit.coefficients, z), fit.fitted)


def test_chronological_oos_evaluation_does_not_train_on_holdout():
    from portafolio.statistics.linear_models import evaluate_multivariate_regression_oos
    rng = np.random.default_rng(123)
    n = 90
    factor = rng.normal(size=n)
    z = np.vstack([np.ones(n), factor])
    x = np.vstack([0.02 + 1.5 * factor, -0.01 - 0.7 * factor])
    x += rng.normal(scale=0.002, size=x.shape)
    result = evaluate_multivariate_regression_oos(x, z, 60)
    assert result.train_observations == 60
    assert result.test_observations == 30
    assert np.all(result.rmse < 0.01)
    assert np.all(result.out_of_sample_r_squared > 0.99)
    np.testing.assert_allclose(result.actual, x[:, 60:])


def test_oos_rejects_invalid_split_and_bad_prediction_dimensions():
    from portafolio.statistics.linear_models import (
        evaluate_multivariate_regression_oos, predict_multivariate_regression,
    )
    x = np.ones((2, 8))
    z = np.vstack([np.ones(8), np.arange(8)])
    with pytest.raises(ValueError):
        evaluate_multivariate_regression_oos(x, z, 8)
    with pytest.raises(ValueError):
        predict_multivariate_regression(np.ones((2, 3)), np.ones((2, 4)))
