import numpy as np
import pytest
from portafolio.optimization import evaluate_skew_normal_distribution, optimize_portfolio_skew_normal_cvar


@pytest.fixture
def returns():
    rng = np.random.default_rng(22022)
    # Fixtures deterministas de software; no son datos de mercado ni se usan en notebooks.
    a = rng.standard_t(7, 180) * 0.018 + 0.002
    b = rng.standard_t(9, 180) * 0.012 + 0.003
    c = rng.normal(0, 0.014, 180) + 0.002
    a = a - 0.025 * (a < np.quantile(a, 0.08))
    return np.column_stack([a, b, c])


def test_skew_normal_fit_reports_asymmetric_parameters(returns):
    result = evaluate_skew_normal_distribution(returns, [0.4, 0.35, 0.25])
    assert result['n_observations'] == 180
    assert np.isfinite(result['shape'])
    assert result['cvar_loss'] >= result['var_loss'] - 1e-10
    assert result['family'].startswith('Azzalini')


def test_skew_normal_optimizer_respects_group_constraint(returns):
    result = optimize_portfolio_skew_normal_cvar(
        returns, confidence=0.90,
        group_constraints=[{'name': 'grupo', 'indices': [0, 1], 'max': 0.75}],
    )
    assert np.isclose(result['weights'].sum(), 1.0, atol=1e-7)
    assert result['group_exposures']['grupo'] <= 0.75001
    assert result['parametric_cvar_loss'] >= result['parametric_var_loss'] - 1e-8


def test_skew_normal_requires_minimum_history(returns):
    with pytest.raises(ValueError, match='36 meses'):
        evaluate_skew_normal_distribution(returns[:24], [0.4, 0.35, 0.25])
