import numpy as np
import pytest

from portafolio.statistics.hypothesis_testing import (
    hotelling_one_sample, correlation_test, partial_correlation_test,
    multiple_correlation_test, covariance_proportionality_statistic,
    block_independence_statistic, equality_of_means, equality_of_covariances,
    equality_of_means_and_covariances,
)


def test_hotelling_returns_exact_f_calibration():
    rng = np.random.default_rng(21)
    x = rng.multivariate_normal([0.1, -0.1], [[1, .25], [.25, 1.5]], size=80)
    result = hotelling_one_sample(x, [0, 0])
    assert result.p_value is not None
    assert result.degrees_of_freedom == (2.0, 78.0)


def test_correlation_zero_and_nonzero_calibrations_are_labelled():
    rng = np.random.default_rng(22)
    x = rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], size=100)
    exact = correlation_test(x, 0)
    asymptotic = correlation_test(x, .2)
    assert "exacta" in exact.calibration
    assert "asintótica" in asymptotic.calibration


def test_partial_and_multiple_correlation():
    rng = np.random.default_rng(23)
    z = rng.normal(size=(120, 2))
    y = .7*z[:, 0] + rng.normal(size=120)
    x = np.column_stack([y, z])
    assert partial_correlation_test(x).p_value is not None
    assert multiple_correlation_test(x).p_value is not None


def test_covariance_and_block_statistics_do_not_invent_pvalues():
    rng = np.random.default_rng(24)
    x = rng.multivariate_normal(np.zeros(3), np.diag([1., 2., 3.]), size=100)
    prop = covariance_proportionality_statistic(x, np.eye(3))
    blocks = block_independence_statistic(x, [1, 2])
    assert prop.p_value is None and blocks.p_value is None
    assert prop.statistic > 0 and 0 < blocks.statistic <= 1


def test_group_tests_provide_labelled_approximations():
    rng = np.random.default_rng(25)
    a = rng.multivariate_normal([0, 0], np.eye(2), size=60)
    b = rng.multivariate_normal([.5, .5], np.eye(2), size=65)
    c = rng.multivariate_normal([0, 0], [[1, .2], [.2, 1.5]], size=70)
    means = equality_of_means([a, b])
    covs = equality_of_covariances([a, c])
    assert means.p_value is not None and "Bartlett" in means.calibration
    assert covs.p_value is not None and "Bartlett" in covs.calibration
    joint = equality_of_means_and_covariances([a, c])
    assert joint.p_value is None and joint.statistic > 0
    # Verify MLE sample-size normalization with unequal group sizes
    g1, g2 = rng.normal(size=(20, 3)), rng.normal(size=(100, 3))
    unequal = equality_of_means_and_covariances([g1, g2])
    assert 0 < unequal.statistic <= 1.0
    grand = np.vstack([g1, g2]).mean(axis=0)
    a1 = (g1 - g1.mean(0)).T @ (g1 - g1.mean(0))
    a2 = (g2 - g2.mean(0)).T @ (g2 - g2.mean(0))
    at = (g1 - grand).T @ (g1 - grand) + (g2 - grand).T @ (g2 - grand)
    expected_log_tau = (
        0.5 * 20 * np.linalg.slogdet(a1 / 20)[1]
        + 0.5 * 100 * np.linalg.slogdet(a2 / 100)[1]
        - 0.5 * 120 * np.linalg.slogdet(at / 120)[1]
    )
    assert np.isclose(np.log(unequal.statistic), expected_log_tau, rtol=1e-9, atol=1e-9)


def test_invalid_inputs_are_rejected_without_silent_repair():
    with pytest.raises(ValueError):
        hotelling_one_sample(np.ones((10, 2)), [0, 0])
    with pytest.raises(ValueError):
        block_independence_statistic(np.ones((20, 3)), [1, 1])
