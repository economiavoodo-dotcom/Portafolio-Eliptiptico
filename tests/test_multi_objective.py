import numpy as np
import pytest
from portafolio.optimization import optimize_portfolio_multiobjective
from portafolio.optimization.mean_variance import InfeasiblePortfolioError


@pytest.fixture
def monthly_returns():
    rng = np.random.default_rng(410)
    common = rng.normal(0.006, 0.025, 96)
    a = common + rng.normal(0.002, 0.018, 96)
    b = 0.65 * common + rng.normal(0.004, 0.012, 96)
    c = -0.15 * common + rng.normal(0.003, 0.021, 96)
    return np.column_stack([a, b, c])


def test_min_cvar_respects_bounds_and_reports_risk(monthly_returns):
    out = optimize_portfolio_multiobjective(monthly_returns, objective="min_cvar",
        asset_bounds=[(0.05, 0.7), (0.05, 0.7), (0.05, 0.7)])
    assert np.isclose(out["weights"].sum(), 1.0)
    assert np.all(out["weights"] >= 0.05 - 1e-7)
    assert out["cvar_loss_historical"] >= out["var_loss_historical"] - 1e-12
    assert len(out["monthly_portfolio_returns"]) == 96


def test_risk_parity_equalizes_risk_contribution_shares(monthly_returns):
    out = optimize_portfolio_multiobjective(monthly_returns, objective="risk_parity")
    shares = out["risk_contribution_shares"]
    assert np.isclose(shares.sum(), 1.0)
    assert np.max(shares) - np.min(shares) < 0.08


def test_max_diversification_reports_ratio(monthly_returns):
    out = optimize_portfolio_multiobjective(monthly_returns, objective="max_diversification")
    assert out["diversification_ratio"] >= 1.0 - 1e-8
    assert np.isclose(out["weights"].sum(), 1.0)


def test_turnover_penalty_requires_reference_and_limit_is_respected(monthly_returns):
    with pytest.raises(ValueError, match="reference_weights"):
        optimize_portfolio_multiobjective(monthly_returns, objective="max_utility", turnover_penalty=0.1)
    prev = np.array([0.4, 0.3, 0.3])
    out = optimize_portfolio_multiobjective(monthly_returns, objective="max_utility",
        reference_weights=prev, turnover_penalty=0.02, max_turnover=0.08)
    assert out["turnover_one_way"] <= 0.080001


def test_group_constraints_are_not_relaxed(monthly_returns):
    out = optimize_portfolio_multiobjective(monthly_returns, objective="min_cvar",
        group_constraints=[{"name": "sector_a", "indices": [0, 1], "max": 0.6}])
    assert out["group_exposures"]["sector_a"] <= 0.600001
    with pytest.raises(InfeasiblePortfolioError):
        optimize_portfolio_multiobjective(monthly_returns, objective="min_cvar",
            min_weight=0.4, max_weight=1.0)


def test_invalid_returns_and_short_risk_parity_rejected(monthly_returns):
    bad = monthly_returns.copy(); bad[0, 0] = -1.0
    with pytest.raises(ValueError, match="-100%"):
        optimize_portfolio_multiobjective(bad)
    with pytest.raises(ValueError, match="posiciones largas"):
        optimize_portfolio_multiobjective(monthly_returns, objective="risk_parity", allow_short=True)


def test_max_sortino_and_utility_are_available(monthly_returns):
    sortino = optimize_portfolio_multiobjective(monthly_returns, objective="max_sortino")
    utility = optimize_portfolio_multiobjective(monthly_returns, objective="max_utility", risk_aversion=2.0)
    assert np.isfinite(sortino["sortino_annualized"])
    assert np.isfinite(utility["objective_value"])


def test_cvar_uses_fractional_tail_mass():
    from portafolio.optimization.multi_objective import _empirical_cvar
    var, cvar = _empirical_cvar(np.arange(1.0, 11.0), 0.85)
    assert np.isclose(var, 8.65)
    # 1.5 observaciones de cola: 10 y media observación de 9
    assert np.isclose(cvar, (10.0 + 0.5 * 9.0) / 1.5)


def test_reference_weights_and_turnover_constraint_must_be_feasible(monthly_returns):
    prev = np.array([0.8, 0.1, 0.1])
    with pytest.raises(InfeasiblePortfolioError):
        optimize_portfolio_multiobjective(monthly_returns, objective="max_utility",
            reference_weights=prev, max_weight=0.5, max_turnover=0.01)
