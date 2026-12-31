import numpy as np
import pytest
from portafolio.distributions import EllipticalDistribution
from portafolio.statistics.quadratic_forms import quadratic_form, matrix_rank, simulate_quadratic_form


def test_quadratic_form_known_values():
    x = np.array([[1., 2.], [2., 0.]])
    np.testing.assert_allclose(quadratic_form(x, np.diag([2., 1.])), [6., 8.])
    assert matrix_rank([[1, 2], [2, 4]]) == 1


def test_quadratic_form_rejects_indefinite_matrix():
    with pytest.raises(ValueError): quadratic_form([1, 2], [[1, 2], [2, 1]])


def test_simulated_quadratic_form_nonnegative():
    d = EllipticalDistribution([0, 0], np.eye(2))
    q = simulate_quadratic_form(d, np.eye(2), size=1000, random_state=3)
    assert q.shape == (1000,) and np.all(q >= 0)
