import pytest
import numpy as np
from portafolio.optimization.mean_variance import optimize_portfolio, InfeasiblePortfolioError


def test_gmvp_weights_sum_to_one():
    mu = np.array([0.08, 0.10])
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    result = optimize_portfolio(mu, cov, min_weight=0, max_weight=1)
    assert np.isclose(result["weights"].sum(), 1.0)
    assert np.all(result["weights"] >= -1e-8)


def test_infeasible_bounds_are_not_relaxed():
    try:
        optimize_portfolio(np.array([0.1, 0.2]), np.eye(2), min_weight=0.6, max_weight=1)
    except InfeasiblePortfolioError:
        return
    raise AssertionError("Debió detectar restricciones incompatibles")


def test_restricted_optimizer_bounds_and_overlapping_groups():
    mu=np.array([.05,.08,.11,.06])
    cov=np.array([[.04,.01,0,0],[.01,.05,.01,0],[0,.01,.06,0],[0,0,0,.03]])
    out=optimize_portfolio(mu,cov,asset_bounds=[(.1,.4),(0,.5),(0,.5),(0,.6)],
        group_constraints=[{"name":"g1","indices":[0,1,2],"max":.7},
                           {"name":"g2","indices":[1,3],"min":.2}])
    assert np.isclose(out["weights"].sum(),1)
    assert out["weights"][0]>=.1-1e-7
    assert out["group_exposures"]["g1"]<=.700001
    assert out["group_exposures"]["g2"]>=.199999


def test_short_requires_explicit_opt_in_and_infeasibility_is_detected():
    mu=np.array([.04,.07]); cov=np.array([[.04,.01],[.01,.05]])
    with pytest.raises(ValueError): optimize_portfolio(mu,cov,asset_bounds=[(-.2,1),(-.2,1)])
    out=optimize_portfolio(mu,cov,asset_bounds=[(-.2,1.2),(-.2,1.2)],allow_short=True)
    assert out["allow_short"] and np.isclose(out["net_exposure"],1)
    with pytest.raises(InfeasiblePortfolioError):
        optimize_portfolio(mu,cov,min_weight=.4,max_weight=.6,group_constraints=[{"indices":[0,1],"max":.5}])
