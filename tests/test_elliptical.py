import numpy as np
import pytest

from portafolio.distributions import EllipticalDistribution


def test_normal_density_and_covariance():
    dist = EllipticalDistribution([0, 0], [[1, 0.3], [0.3, 2]], "normal")
    assert np.isfinite(dist.logpdf([0, 0]))
    np.testing.assert_allclose(dist.covariance, [[1, 0.3], [0.3, 2]])
    assert dist.moment_existence() == {"mean": True, "covariance": True}


def test_student_t_moment_existence_and_covariance():
    cauchy = EllipticalDistribution([0, 0], np.eye(2), "student_t", df=1)
    assert cauchy.mean is None
    assert cauchy.covariance is None
    assert cauchy.moment_existence() == {"mean": False, "covariance": False}
    t5 = EllipticalDistribution([0, 0], np.eye(2), "student_t", df=5)
    np.testing.assert_allclose(t5.covariance, np.eye(2) * (5 / 3))


def test_marginal_and_affine_transform():
    dist = EllipticalDistribution([1, 2, 3], np.diag([1, 2, 3]), "student_t", df=7)
    marginal = dist.marginal([0, 2])
    np.testing.assert_allclose(marginal.location, [1, 3])
    transformed = dist.affine_transform([[1, 0, 0], [0, 1, 1]], [2, -1])
    np.testing.assert_allclose(transformed.location, [3, 4])


def test_normal_conditional_parameters():
    dist = EllipticalDistribution([0, 0], [[1, 0.5], [0.5, 1]], "normal")
    conditional = dist.conditional([1], [2])
    np.testing.assert_allclose(conditional.location, [1.0])
    np.testing.assert_allclose(conditional.scale, [[0.75]])


def test_student_t_conditional_df_and_scale():
    dist = EllipticalDistribution([0, 0], [[1, 0.5], [0.5, 1]], "student_t", df=5)
    conditional = dist.conditional([1], [2])
    assert conditional.df == 6
    np.testing.assert_allclose(conditional.location, [1.0])
    np.testing.assert_allclose(conditional.scale, [[0.75 * (5 + 4) / 6]])


def test_invalid_scale_and_df_rejected():
    with pytest.raises(ValueError):
        EllipticalDistribution([0, 0], [[1, 2], [2, 1]])
    with pytest.raises(ValueError):
        EllipticalDistribution([0], [[1]], "student_t", df=0)
