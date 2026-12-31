import numpy as np
import pandas as pd
import pytest

from portafolio.optimization import ExecutionCostModel, rolling_distributional_backtest


def test_rolling_backtest_common_dates_net_costs_and_weights():
    rng = np.random.default_rng(20261229)
    x = rng.normal([0.006, 0.004], [0.035, 0.025], size=(43, 2))
    dates = pd.date_range("2020-01-31", periods=len(x), freq="ME")
    result = rolling_distributional_backtest(
        x, model_families=("normal", "student_t"), window=36, final_holdout_months=0,
        confidence=0.95, student_t_df=6, dates=dates,
        cost_model=ExecutionCostModel(spread_bps=2, commission_bps=1),
    )
    assert {"summary", "segment_summary", "monthly", "weights", "weight_stability", "parameter_stability", "methodology"} == set(result)
    assert result["summary"].loc["normal", "oos_months"] == 7
    assert result["summary"].loc["student_t", "oos_months"] == 7
    assert len({tuple(v) for v in result["monthly"].groupby("model")["date"].apply(list)}) == 1
    assert (result["monthly"]["total_cost"] >= 0).all()
    assert (result["monthly"]["net_return"] <= result["monthly"]["gross_return"] + 1e-12).all()
    cols = [c for c in result["weights"].columns if c.startswith("asset_")]
    sums = result["weights"][cols].sum(axis=1)
    assert np.allclose(sums, 1.0)


def test_rolling_backtest_rejects_invalid_window():
    x = np.random.default_rng(4).normal(0, 0.03, size=(40, 2))
    with pytest.raises(ValueError, match="window"):
        rolling_distributional_backtest(x, window=24, final_holdout_months=0)


def test_rolling_backtest_rejects_duplicate_dates():
    x = np.random.default_rng(5).normal(0, 0.03, size=(40, 2))
    dates = ["same"] * 40
    with pytest.raises(ValueError, match="única"):
        rolling_distributional_backtest(x, window=36, final_holdout_months=0, dates=dates)


def test_rolling_backtest_reports_final_holdout_separately():
    rng = np.random.default_rng(99)
    x = rng.normal(0.004, 0.025, size=(50, 2))
    dates = pd.date_range("2018-01-31", periods=50, freq="ME")
    result = rolling_distributional_backtest(
        x, model_families=("normal",), window=36, final_holdout_months=8,
        dates=dates,
    )
    segments = result["monthly"].groupby("evaluation_segment").size().to_dict()
    assert segments == {"final_holdout": 8, "rolling_validation": 6}
    assert result["segment_summary"].loc[("normal", "final_holdout"), "oos_months"] == 8
    assert not result["weight_stability"].empty
    assert not result["parameter_stability"].empty
