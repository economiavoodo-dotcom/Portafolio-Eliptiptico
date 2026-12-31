import numpy as np
import pytest
from scipy.stats import chi2, f
from portafolio.optimization.portfolio_theory import *

def test_gmvp_weights_and_variance():
    v=np.array([[4.,1.],[1.,2.] ]); r=gmvp_from_covariance(v,[.1,.2]); assert r['weights'].sum()==pytest.approx(1); assert r['variance']==pytest.approx(1/(np.ones(2)@np.linalg.inv(v)@np.ones(2)))
def test_singular_covariance_rejected():
    with pytest.raises(ValueError): gmvp_from_covariance([[1,1],[1,1]])
def test_sample_gmvp_uses_unbiased_covariance():
    x=np.random.default_rng(8).normal(size=(80,4)); r=estimate_gmvp(x); assert r['weights'].sum()==pytest.approx(1); assert np.allclose(r['covariance'],np.cov(x,rowvar=False,ddof=1))
def test_normal_gmvp_risk_interval():
    lo,hi=gmvp_risk_confidence_interval_normal(.02,100,4); assert 0<lo<hi
def test_normal_risk_test_chi_square():
    r=gmvp_risk_test_normal(.02,.015,100,4); assert r['p_value']==pytest.approx(chi2.sf(99*.02/.015,96))
def test_elliptical_q_representation():
    q=elliptical_gmvp_risk_q(30,4,5000,lambda n:np.ones(n),1); assert q.shape==(5000,) and (q>=0).all() and (q<=1).all()
def test_normal_q_cdf():
    assert elliptical_gmvp_risk_q_normal_cdf([1,2],30,4)[0]==pytest.approx(chi2.cdf(1,26))
def test_linear_gmvp_hypothesis_stat_zero_at_sample_target():
    x=np.random.default_rng(10).multivariate_normal([0,0,0],[[1,.2,.1],[.2,2,.3],[.1,.3,1.5]],120); w=estimate_gmvp(x)['weights']; r=gmvp_weight_linear_hypothesis(x,[[1,0,0]],w[:1]); assert r['statistic']==pytest.approx(0,abs=1e-8); assert (r['df_num'],r['df_den'])==(1,117)
def test_weight_intervals_dimensions():
    x=np.random.default_rng(11).normal(size=(100,3)); r=gmvp_weight_linear_confidence_interval(x,np.eye(3)); assert r['lower'].shape==(3,) and (r['lower']<r['upper']).all()
def test_frontier_parameters_match_gmvp():
    mu=np.array([.01,.02,.03]); v=np.array([[.04,.01,.005],[.01,.09,.01],[.005,.01,.16]]); p=efficient_frontier_parameters(mu,v); g=gmvp_from_covariance(v,mu); assert p['return_gmvp']==pytest.approx(g['expected_return']); assert p['variance_gmvp']==pytest.approx(g['variance']); assert p['s']>=0
def test_overall_frontier_f_test():
    x=np.random.default_rng(12).normal(size=(100,3)); r=efficient_frontier_overall_f_test(x); assert (r['df_num'],r['df_den'])==(2,98); assert r['p_value']==pytest.approx(f.sf(r['statistic'],2,98))
def test_risk_ci_rejects_invalid_sample():
    with pytest.raises(ValueError): gmvp_risk_confidence_interval_normal(.1,4,4)


def test_frontier_bootstrap_normal_returns_valid_joint_region():
    x = np.random.default_rng(2026).multivariate_normal(
        [0.01, 0.015, 0.02],
        [[0.04, 0.01, 0.005], [0.01, 0.05, 0.008], [0.005, 0.008, 0.03]],
        size=120,
    )
    out = efficient_frontier_parametric_bootstrap(x, n_bootstrap=250, random_state=7)
    assert out["estimate"].shape == (3,)
    assert out["marginal_percentile_interval"].shape == (3, 2)
    assert out["joint_region"]["covariance"].shape == (3, 3)
    assert out["joint_region"]["mahalanobis_squared_cutoff"] > 0
    assert "no equivale" in out["warning"]


def test_frontier_bootstrap_student_t_requires_finite_covariance():
    x = np.random.default_rng(2027).normal(size=(100, 4))
    with pytest.raises(ValueError):
        efficient_frontier_parametric_bootstrap(x, distribution="t", degrees_of_freedom=2)


def test_frontier_bootstrap_rejects_small_replication_count():
    x = np.random.default_rng(2028).normal(size=(100, 4))
    with pytest.raises(ValueError):
        efficient_frontier_parametric_bootstrap(x, n_bootstrap=100)


def test_rolling_gmvp_backtest_uses_only_prior_observations():
    from portafolio.optimization.portfolio_theory import rolling_gmvp_backtest

    # One risky asset: every estimated GMVP weight is exactly one.
    x = np.array([[0.01], [0.02], [-0.01], [0.03], [0.04], [-0.02], [0.01]])
    result = rolling_gmvp_backtest(x, estimation_window=3, rebalance_every=1)
    assert np.allclose(result["weights"], 1.0)
    assert np.allclose(result["gross_returns"], x[3:, 0])
    assert np.allclose(result["net_returns"], x[3:, 0])
    assert result["summary"]["n_oos_observations"] == 4


def test_rolling_gmvp_backtest_turnover_costs_and_rebalance_frequency():
    from portafolio.optimization.portfolio_theory import rolling_gmvp_backtest

    rng = np.random.default_rng(42)
    x = rng.normal(0.001, 0.02, size=(30, 3))
    daily = rolling_gmvp_backtest(x, estimation_window=10, rebalance_every=1, transaction_cost_bps=10)
    monthly = rolling_gmvp_backtest(x, estimation_window=10, rebalance_every=3, transaction_cost_bps=10)
    assert np.count_nonzero(daily["cost_deductions"]) == 20
    assert np.count_nonzero(monthly["cost_deductions"]) == 7
    assert daily["summary"]["total_cost_deduction"] > 0
    assert monthly["summary"]["total_cost_deduction"] > 0


def test_rolling_gmvp_backtest_rejects_invalid_inputs():
    from portafolio.optimization.portfolio_theory import rolling_gmvp_backtest

    x = np.ones((12, 2))
    with pytest.raises(ValueError):
        rolling_gmvp_backtest(x, estimation_window=2)
    with pytest.raises(ValueError):
        rolling_gmvp_backtest(x, estimation_window=3, transaction_cost_bps=-1)


def test_rolling_gmvp_backtest_has_no_lookahead():
    from portafolio.optimization.portfolio_theory import rolling_gmvp_backtest

    rng = np.random.default_rng(123)
    x = rng.normal(0.001, 0.02, size=(35, 3))
    changed = x.copy()
    changed[20] = np.array([0.8, -0.6, 0.4])
    a = rolling_gmvp_backtest(x, estimation_window=15)
    b = rolling_gmvp_backtest(changed, estimation_window=15)
    # At t=15, ... t=19, weights use only rows strictly before t.
    assert np.allclose(a["weights"][:5], b["weights"][:5])
    # The altered observation may affect estimates only from the next rebalance.
    assert np.allclose(a["weights"][5], b["weights"][5])
    assert not np.allclose(a["weights"][6], b["weights"][6])


def test_gmvp_backtest_sensitivity_grid_and_metrics():
    from portafolio.optimization.portfolio_theory import gmvp_backtest_sensitivity
    rng = np.random.default_rng(730)
    x = rng.normal(0.004, 0.025, size=(90, 4))
    result = gmvp_backtest_sensitivity(
        x, estimation_windows=[30, 40], rebalance_frequencies=[1, 3],
        transaction_cost_bps=[0, 5], periods_per_year=12,
    )
    assert result["n_configurations"] == 8
    row = result["results"][0]
    assert len(row["mean_weight_by_asset"]) == 4
    assert "annualized_sharpe" in row and "max_drawdown_net" in row


def test_gmvp_backtest_sensitivity_rejects_empty_grid():
    from portafolio.optimization.portfolio_theory import gmvp_backtest_sensitivity
    x = np.random.default_rng(731).normal(size=(30, 2))
    with pytest.raises(ValueError):
        gmvp_backtest_sensitivity(x, estimation_windows=[], rebalance_frequencies=[1])


def test_rolling_backtest_drawdown_includes_initial_capital():
    from portafolio.optimization.portfolio_theory import rolling_gmvp_backtest
    x = np.array([[0.01], [0.02], [-0.10], [0.02], [0.01]])
    result = rolling_gmvp_backtest(x, estimation_window=2)
    assert result["summary"]["max_drawdown_net"] < 0
    assert np.isclose(result["summary"]["max_drawdown_net"], -0.10)


def test_gmvp_backtest_sensitivity_rejects_risk_free_rate_at_or_below_minus_one():
    from portafolio.optimization.portfolio_theory import gmvp_backtest_sensitivity
    x = np.random.default_rng(732).normal(size=(30, 2))
    with pytest.raises(ValueError):
        gmvp_backtest_sensitivity(x, estimation_windows=[10], rebalance_frequencies=[1], annual_risk_free_rate=-1.0)


def test_rolling_gmvp_applies_asset_and_group_constraints():
    rng = np.random.default_rng(880)
    x = rng.normal(0.001, 0.02, size=(50, 3))
    result = rolling_gmvp_backtest(x, estimation_window=15, asset_bounds=[(0.1, 0.6), (0.0, 0.6), (0.0, 0.6)],
        group_constraints=[{"name": "first_two", "indices": [0, 1], "max": 0.7}])
    assert np.all(result["weights"][:, 0] >= 0.1 - 1e-7)
    assert np.all(result["weights"][:, 0] <= 0.6 + 1e-7)
    assert np.all(result["weights"][:, :2].sum(axis=1) <= 0.700001)


def test_rolling_gmvp_sensitivity_forwards_constraints():
    rng = np.random.default_rng(881)
    x = rng.normal(0.001, 0.02, size=(55, 3))
    out = gmvp_backtest_sensitivity(x, estimation_windows=[15], rebalance_frequencies=[2],
        asset_bounds=[(0.1, 0.7), (0.0, 0.7), (0.0, 0.7)],
        group_constraints=[{"name": "pair", "indices": [0, 1], "max": 0.8}])
    assert out["n_configurations"] == 1
    assert out["results"][0]["mean_weight_by_asset"][0] >= 0.1 - 1e-7


def test_rolling_backtest_detailed_costs_are_applied_and_separated():
    from portafolio.optimization import ExecutionCostModel, rolling_gmvp_backtest
    rng = np.random.default_rng(410)
    returns = rng.normal(0.004, 0.02, size=(48, 3))
    model = ExecutionCostModel(spread_bps=2, slippage_bps=1, commission_bps=0.5,
                               fixed_commission_per_order=0.25, orders=2,
                               long_financing_annual=0.036, short_financing_annual=0.02)
    result = rolling_gmvp_backtest(returns, estimation_window=18,
        execution_cost_model=model, portfolio_notional=100_000,
        financing_days_per_period=30)
    summary = result["summary"]
    assert summary["detailed_execution_costs"] is True
    assert summary["total_spread_cost_return"] > 0
    assert summary["total_slippage_cost_return"] > 0
    assert summary["total_commission_cost_return"] > 0
    assert summary["total_financing_long_return"] > 0
    assert summary["total_cost_deduction"] == pytest.approx(
        result["cost_deductions"].sum())
    assert np.all(result["net_returns"] <= result["gross_returns"])


def test_rolling_backtest_rejects_double_counted_cost_models():
    from portafolio.optimization import ExecutionCostModel, rolling_gmvp_backtest
    rng = np.random.default_rng(411)
    returns = rng.normal(0.0, 0.01, size=(30, 2))
    with pytest.raises(ValueError, match="No combine"):
        rolling_gmvp_backtest(returns, estimation_window=10,
            transaction_cost_bps=3, execution_cost_model=ExecutionCostModel(),
            portfolio_notional=100_000)


def test_rolling_backtest_requires_notional_for_detailed_costs():
    from portafolio.optimization import ExecutionCostModel, rolling_gmvp_backtest
    rng = np.random.default_rng(412)
    returns = rng.normal(0.0, 0.01, size=(30, 2))
    with pytest.raises(ValueError, match="portfolio_notional"):
        rolling_gmvp_backtest(returns, estimation_window=10,
            execution_cost_model=ExecutionCostModel())


def test_covariance_estimators_return_valid_diagnostics():
    from portafolio.optimization.covariance import estimate_covariance
    rng = np.random.default_rng(1401)
    x = rng.multivariate_normal([0.0, 0.001, 0.002],
        [[1.0, 0.7, 0.2], [0.7, 1.2, 0.3], [0.2, 0.3, 0.8]], size=180)
    for method in ("sample", "ledoit_wolf", "oas", "robust_mcd"):
        out = estimate_covariance(x, method)
        assert out["covariance"].shape == (3, 3)
        assert out["positive_definite"]
        assert np.isfinite(out["condition_number"])
        assert out["n_observations"] == 180


def test_sample_covariance_matches_numpy_unbiased():
    from portafolio.optimization.covariance import estimate_covariance
    x = np.random.default_rng(1402).normal(size=(100, 4))
    assert np.allclose(estimate_covariance(x)["covariance"], np.cov(x, rowvar=False, ddof=1))


def test_covariance_rejects_invalid_and_constant_data():
    from portafolio.optimization.covariance import estimate_covariance
    with pytest.raises(ValueError): estimate_covariance(np.ones((20, 2)))
    with pytest.raises(ValueError): estimate_covariance(np.ones((3, 4)))
    with pytest.raises(ValueError): estimate_covariance(np.random.default_rng(1).normal(size=(20, 2)), "unknown")


def test_rolling_backtest_accepts_covariance_estimator():
    from portafolio.optimization.portfolio_theory import rolling_gmvp_backtest
    rng = np.random.default_rng(1403)
    x = rng.multivariate_normal([0.001, 0.002, 0.001],
        [[0.04, 0.01, 0.005], [0.01, 0.05, 0.008], [0.005, 0.008, 0.03]], size=90)
    out = rolling_gmvp_backtest(x, estimation_window=40, covariance_estimator="ledoit_wolf")
    assert out["summary"]["covariance_estimator"] == "ledoit_wolf"
    assert out["weights"].shape == (50, 3)


def test_robust_mcd_requires_sufficient_observations():
    from portafolio.optimization.covariance import estimate_covariance
    with pytest.raises(ValueError, match=r"2\*k\+1"):
        estimate_covariance(np.random.default_rng(1404).normal(size=(8, 4)), "robust_mcd")


def test_compare_covariance_estimators_uses_common_oos_period_and_reports_stability():
    from portafolio.optimization import compare_covariance_estimators
    rng = np.random.default_rng(1501)
    x = rng.multivariate_normal([0.001, 0.002, 0.001],
        [[0.04, 0.01, 0.005], [0.01, 0.05, 0.008], [0.005, 0.008, 0.03]], size=100)
    out = compare_covariance_estimators(x, estimators=("sample", "ledoit_wolf", "oas"),
        estimation_window=40, rebalance_every=2)
    assert out["n_estimators"] == 3
    assert len(out["results"]) == 3
    assert len(out["pairwise_allocation_comparison"]) == 3
    assert all(row["n_oos_observations"] == 60 for row in out["results"])
    assert all("mean_period_weight_change_l1" in row for row in out["results"])
    assert all(np.array_equal(out["runs"]["sample"]["period_indices"],
                              out["runs"][m]["period_indices"]) for m in ("ledoit_wolf", "oas"))

def test_compare_covariance_estimators_rejects_unknown_or_empty_methods():
    from portafolio.optimization import compare_covariance_estimators
    x = np.random.default_rng(1502).normal(size=(40, 3))
    with pytest.raises(ValueError):
        compare_covariance_estimators(x, estimators=(), estimation_window=15)
    with pytest.raises(ValueError):
        compare_covariance_estimators(x, estimators=("magic",), estimation_window=15)
