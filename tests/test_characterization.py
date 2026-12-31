import numpy as np
import pytest
from portafolio.distributions.characterization import orthogonal_invariance_diagnostic, independence_normality_characterization


def test_orthogonal_invariance_diagnostic_runs():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 2))
    q = np.array([[0., -1.], [1., 0.]])
    out = orthogonal_invariance_diagnostic(x, q)
    assert out["directions"] >= 8
    assert out["mean_projection_energy_distance"] >= 0


def test_independence_characterization_reports_dependence_score():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 2))
    out = independence_normality_characterization(x, [1, 0], [0, 1])
    assert 0 <= out["distance_correlation"] <= 1
    assert out["sample_size"] == 100


def test_nonorthogonal_transform_rejected():
    with pytest.raises(ValueError): orthogonal_invariance_diagnostic(np.ones((10, 2)), np.ones((2, 2)))
