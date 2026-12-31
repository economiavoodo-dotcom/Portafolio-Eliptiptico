import numpy as np
import pytest
from portafolio.distributions import FiniteNormalMixture, NormalScaleMixture


def test_scale_mixture_simulation_shape_and_finiteness():
    mix = NormalScaleMixture([0, 0], np.eye(2), lambda n, rng: rng.gamma(3, 1/3, n), "gamma")
    x = mix.rvs(500, random_state=7)
    assert x.shape == (500, 2)
    assert np.isfinite(x).all()


def test_scale_mixture_rejects_nonpositive_scales():
    mix = NormalScaleMixture([0], [[1]], lambda n, rng: np.zeros(n))
    with pytest.raises(ValueError): mix.rvs(10, random_state=1)


def test_finite_normal_mixture_moments_and_density():
    mix = FiniteNormalMixture([0.25, 0.75], [[0], [2]], [[[1]], [[1]]])
    np.testing.assert_allclose(mix.mean, [1.5])
    np.testing.assert_allclose(mix.covariance, [[1.75]])
    assert np.isfinite(mix.logpdf([0.5]))
    assert mix.rvs(20, 2).shape == (20, 1)


def test_invalid_mixture_weights_rejected():
    with pytest.raises(ValueError): FiniteNormalMixture([0, 0], [[0], [1]], [[[1]], [[1]]])
