import numpy as np
import pandas as pd
import pytest
from portafolio.comparison import (solve_portfolio, compare_portfolios, constant_correlation_shrinkage,
                                   drop_incomplete_month)


def rets(k=4, n=36, seed=1):
    x = np.random.default_rng(seed).normal(0.012, 0.05, (n, k))
    return pd.DataFrame(x, columns=[f"A{i}" for i in range(k)])


def lev(multiple=3.0, months=12, **kw):
    return {"multiple": multiple, "holding_months": months, "long_rate": 0.06, "short_rate": 0.02, **kw}


def test_bounds_and_groups_respected():
    p = {"constraints": {"asset_bounds": {"A0": {"max": 0.01}},
                         "groups": [{"name": "g", "members": ["A1", "A2"], "max": 0.3}]}}
    w = solve_portfolio(rets(), p)["weights"]
    assert w[0] <= 0.01 + 1e-8 and w[1] + w[2] <= 0.3 + 1e-8 and w.sum() == pytest.approx(1)


def test_more_assets_than_months():
    r = rets(51, 35)
    with pytest.raises(ValueError, match="singular"):
        solve_portfolio(r, {"covariance_estimator": "sample"})
    out = solve_portfolio(r, {})
    assert 0 < out["metrics"]["delta"] <= 1 and out["weights"].sum() == pytest.approx(1)


def test_shrinkage_target_keeps_variances():
    x = rets().to_numpy()
    cov, delta = constant_correlation_shrinkage(x)
    assert np.allclose(np.diag(cov), x.var(0, ddof=1)) and 0 <= delta <= 1


def test_gmvp_weights_do_not_depend_on_leverage():
    a = solve_portfolio(rets(), {})
    b = solve_portfolio(rets(), {"leverage": lev()})
    assert np.allclose(a["weights"], b["weights"], atol=1e-6)
    assert b["metrics"]["volatilidad_mensual"] == pytest.approx(3 * a["metrics"]["volatilidad_mensual"], rel=1e-4)
    assert b["metrics"]["costo_mensual"] == pytest.approx(3 * 0.06 / 12)


def test_horizon_changes_proportions():
    def w(months):
        p = {"objective": "max_sharpe", "leverage": lev(months=months, per_symbol={"A0": {"roundtrip_bps": 200}})}
        return solve_portfolio(rets(seed=3), p)["weights"]
    assert w(36)[0] > w(2)[0] + 0.01


def test_borrowed_basis_charges_only_loan():
    p = {"leverage": lev(financing_basis="borrowed")}
    assert solve_portfolio(rets(), p)["metrics"]["costo_mensual"] == pytest.approx(2 * 0.06 / 12)


def test_short_and_gross_limit():
    p = {"objective": "max_sharpe", "max_gross_exposure": 4.0, "leverage": lev(),
         "constraints": {"min_weight": -0.5, "allow_short": True}}
    out = solve_portfolio(rets(seed=5), p)
    assert out["metrics"]["exposicion_bruta"] <= 4 + 1e-6 and out["weights"].sum() == pytest.approx(1)


def test_rates_required():
    with pytest.raises(ValueError, match="long_rate"):
        solve_portfolio(rets(), {"leverage": {"multiple": 2}})


def test_compare_common_sample_and_limit():
    rows = []
    for i, s in enumerate("ABC"):
        dates = pd.date_range("2022-01-01", periods=40, freq="MS", tz="UTC")[i * 3:]
        price = 100 * np.exp(np.cumsum(np.random.default_rng(i).normal(0.01, 0.05, len(dates))))
        rows.append(pd.DataFrame(dict(symbol=s, date=dates, open=price, high=price, low=price, close=price)))
    cfg = {"universes": [{"id": "ab", "symbols": ["A", "B"]}, {"id": "bc", "symbols": ["B", "C"]}],
           "portfolios": [{"id": "x", "universe_id": "ab"}, {"id": "y", "universe_id": "bc"}]}
    out = compare_portfolios(pd.concat(rows), cfg)
    assert list(out["table"].columns) == ["x", "y"] and set(out["table"].loc["meses_muestra"]) == {33}
    cfg["portfolios"] = [{"id": str(i), "universe_id": "ab"} for i in range(6)]
    with pytest.raises(ValueError, match="5"):
        compare_portfolios(pd.concat(rows), cfg)


def test_current_month_dropped():
    d = pd.DataFrame({"date": ["2026-11-01", "2026-12-01"]})
    assert len(drop_incomplete_month(d, "2026-12-30")) == 1
