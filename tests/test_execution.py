import pytest
from portafolio.optimization import (
    ExecutionCostModel, estimate_execution_costs, estimate_margin, exposure_report,
)


def test_execution_cost_components_and_total():
    model = ExecutionCostModel(spread_bps=2, slippage_bps=1, commission_bps=0.5,
                               fixed_commission_per_order=1, orders=2,
                               long_financing_annual=0.036, short_financing_annual=0.072,
                               financing_days=30)
    got = estimate_execution_costs(100_000, long_exposure=60_000,
                                   short_exposure=20_000, model=model)
    assert got["spread"] == pytest.approx(20)
    assert got["slippage"] == pytest.approx(10)
    assert got["commission"] == pytest.approx(7)
    assert got["financing_long"] == pytest.approx(177.5342465753)
    assert got["financing_short"] == pytest.approx(118.3561643836)
    assert got["total"] == pytest.approx(sum(v for k, v in got.items() if k != "total"))


def test_execution_cost_rejects_negative_inputs():
    with pytest.raises(ValueError):
        ExecutionCostModel(spread_bps=-1)
    with pytest.raises(ValueError):
        estimate_execution_costs(-100, model=ExecutionCostModel())


def test_margin_uses_explicit_symbol_parameters():
    got = estimate_margin({"A": 10_000, "B": 5_000}, margin_rates={"A": .1}, leverage={"B": 20})
    assert got["by_symbol"] == {"A": 1_000, "B": 250}
    assert got["total_margin"] == 1_250


def test_margin_refuses_missing_or_ambiguous_parameters():
    with pytest.raises(ValueError):
        estimate_margin({"A": 100})
    with pytest.raises(ValueError):
        estimate_margin({"A": 100}, margin_rates={"A": .1}, leverage={"A": 5})


def test_exposure_report_checks_limits():
    got = exposure_report({"A": .7, "B": -.2, "C": .1}, max_gross=1.1,
                          net_bounds=(.5, .7), max_short=.25,
                          asset_abs_max={"A": .75}, margin_fraction=.4,
                          max_margin_fraction=.5)
    assert got["gross_exposure"] == pytest.approx(1.0)
    assert got["net_exposure"] == pytest.approx(.6)
    assert got["short_exposure"] == pytest.approx(.2)
    assert got["within_limits"] is True


def test_exposure_report_returns_each_violation():
    got = exposure_report({"A": .8, "B": -.4}, max_gross=1, net_bounds=(.5, 1),
                          max_short=.2, asset_abs_max={"A": .5},
                          margin_fraction=.8, max_margin_fraction=.5)
    assert got["within_limits"] is False
    assert len(got["violations"]) == 5
