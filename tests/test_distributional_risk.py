import numpy as np
import pytest

from portafolio.optimization import (
    evaluate_portfolio_distribution,
    optimize_portfolio_elliptical_cvar,
    evaluate_tail_forecast,
)


@pytest.fixture
def monthly_returns():
    rng = np.random.default_rng(20261229)
    common = rng.standard_t(7, 120) * 0.018
    a = common + rng.standard_t(6, 120) * 0.012 + 0.004
    b = 0.35 * common + rng.standard_t(8, 120) * 0.009 + 0.003
    c = -0.1 * common + rng.standard_t(5, 120) * 0.016 + 0.002
    return np.column_stack([a, b, c])


def test_distribution_report_has_empirical_normal_and_tails(monthly_returns):
    out = evaluate_portfolio_distribution(monthly_returns, [0.4, 0.35, 0.25])
    assert set(["empirical", "normal", "student_t"]).issubset(out)
    assert out["student_t"]["cvar_loss"] > out["normal"]["cvar_loss"]
    assert np.isfinite(out["empirical"]["skewness"])
    assert len(out["monthly_portfolio_returns"]) == 120


def test_student_t_moment_existence_limit_is_enforced(monthly_returns):
    with pytest.raises(ValueError, match="df debe ser > 2"):
        evaluate_portfolio_distribution(monthly_returns, [0.4, 0.35, 0.25], student_t_df=2.0)


def test_elliptical_cvar_optimizer_respects_group_constraints(monthly_returns):
    out = optimize_portfolio_elliptical_cvar(
        monthly_returns, family="student_t", student_t_df=5,
        group_constraints=[{"name": "grupo_1", "indices": [0, 1], "max": 0.65}],
    )
    assert np.isclose(out["weights"].sum(), 1.0)
    assert out["group_exposures"]["grupo_1"] <= 0.650001
    assert out["parametric_cvar_loss"] >= out["parametric_var_loss"]


def test_normal_cvar_optimizer_and_oos_forecast_evaluation(monthly_returns):
    fitted = optimize_portfolio_elliptical_cvar(monthly_returns[:84], family="normal")
    report = evaluate_tail_forecast(monthly_returns[84:], fitted["weights"], fitted)
    assert report["n_observations"] == 36
    assert report["breach_count"] <= 36
    assert report["realized_breach_rate"] >= 0


def test_invalid_weight_vector_rejected(monthly_returns):
    with pytest.raises(ValueError, match="sumar uno"):
        evaluate_portfolio_distribution(monthly_returns, [0.2, 0.2, 0.2])
