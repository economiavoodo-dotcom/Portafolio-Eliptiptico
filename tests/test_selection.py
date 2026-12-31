import numpy as np
import pandas as pd
import pytest

from portafolio.selection import (
    build_selection_universe,
    compute_return_statistics,
    latest_fundamentals_asof,
)


def _inputs():
    dates = pd.date_range("2021-01-31", periods=36, freq="ME", tz="UTC")
    returns = pd.DataFrame({
        "AAA": np.array([0.012, -0.01, 0.02, 0.01, 0.015, -0.005] * 6),
        "BBB": np.array([0.004, -0.02, 0.01, 0.005, 0.008, -0.01] * 6),
        "CCC": np.array([0.02, -0.04, 0.03, 0.01, 0.02, -0.02] * 6),
    }, index=dates)
    master = pd.DataFrame({
        "symbol": ["AAA", "BBB", "CCC"],
        "sector": ["Technology", "Technology", "Healthcare"],
        "industry": ["Software", "Hardware", "Biotech"],
    })
    fundamentals = pd.DataFrame([
        {"symbol": "AAA", "available_date": "2023-12-01", "fiscal_period_end": "2023-09-30", "roic": .18, "debt_to_equity": .2, "pe_ttm": 24},
        {"symbol": "BBB", "available_date": "2023-12-01", "fiscal_period_end": "2023-09-30", "roic": .09, "debt_to_equity": .8, "pe_ttm": 18},
        {"symbol": "CCC", "available_date": "2023-12-01", "fiscal_period_end": "2023-09-30", "roic": .14, "debt_to_equity": .3, "pe_ttm": 30},
        # Future publication must never leak into a 2023-12-31 screen.
        {"symbol": "AAA", "available_date": "2024-02-15", "fiscal_period_end": "2023-12-31", "roic": .50, "debt_to_equity": .1, "pe_ttm": 10},
    ])
    return master, fundamentals, returns


def test_latest_fundamentals_asof_excludes_future_publication():
    _, fundamentals, _ = _inputs()
    got = latest_fundamentals_asof(fundamentals, "2023-12-31")
    aaa = got.loc[got.symbol == "AAA"].iloc[0]
    assert aaa.roic == pytest.approx(.18)
    assert str(aaa.available_date.date()) == "2023-12-01"


def test_latest_fundamentals_rejects_ambiguous_same_date_snapshots():
    data = pd.DataFrame([
        {"symbol": "A", "available_date": "2024-01-01", "roic": .1},
        {"symbol": "A", "available_date": "2024-01-01", "roic": .2},
    ])
    with pytest.raises(ValueError, match="más de un snapshot"):
        latest_fundamentals_asof(data, "2024-02-01")


def test_statistics_are_monthly_annualized_and_keep_observation_count():
    returns = pd.DataFrame({"A": [0.01] * 30, "B": [0.02, np.nan] + [np.nan] * 28})
    got = compute_return_statistics(returns, min_observations=24).set_index("symbol")
    assert got.loc["A", "observations"] == 30
    assert got.loc["A", "annualized_geometric_return"] == pytest.approx(1.01**12 - 1)
    assert got.loc["B", "observations"] == 1
    assert np.isnan(got.loc["B", "annualized_volatility"])


def test_screener_filters_sector_fundamentals_and_statistics_and_ranks():
    master, fundamentals, returns = _inputs()
    result = build_selection_universe(
        master, fundamentals, returns,
        as_of_date="2023-12-31",
        sectors=["Technology"],
        fundamental_filters={"roic": {"min": .10}, "debt_to_equity": {"max": .5}},
        statistical_filters={"observations": {"min": 24}},
        ranking_weights={"roic": .7, "annualized_volatility": .3},
        ranking_directions={"roic": "higher", "annualized_volatility": "lower"},
        min_observations=24,
        metadata_source="test fixture",
        fundamentals_source="test fixture",
        returns_source="test fixture",
    )
    assert result.selected.symbol.tolist() == ["AAA"]
    assert result.candidates.loc[result.candidates.symbol == "BBB", "eligible"].item() is False
    assert result.candidates.loc[result.candidates.symbol == "CCC", "eligible"].item() is False
    assert result.as_of_date == "2023-12-31"


def test_screener_missing_fundamental_policy_error():
    master, fundamentals, returns = _inputs()
    fundamentals = fundamentals.loc[fundamentals.symbol != "BBB"]
    with pytest.raises(ValueError, match="valores faltantes"):
        build_selection_universe(
            master, fundamentals, returns, as_of_date="2023-12-31",
            fundamental_filters={"roic": {"min": .05}}, missing_policy="error",
        )


def test_screener_rejects_invalid_ranking_configuration():
    master, fundamentals, returns = _inputs()
    with pytest.raises(ValueError, match="Falta ranking_directions"):
        build_selection_universe(
            master, fundamentals, returns, as_of_date="2023-12-31",
            ranking_weights={"roic": 1.0}, ranking_directions={},
        )


def test_simple_return_below_minus_one_is_rejected_for_eligible_series():
    returns = pd.DataFrame({"A": [-1.1, .1, .1]})
    with pytest.raises(ValueError, match="<= -100%"):
        compute_return_statistics(returns, min_observations=2)


def test_screener_excludes_returns_after_asof_date():
    master, fundamentals, returns = _inputs()
    # A large post-cutoff gain must not affect the 2023-12-31 screen.
    future = pd.DataFrame({"AAA": [10.0], "BBB": [10.0], "CCC": [10.0]},
                          index=[pd.Timestamp("2024-01-31", tz="UTC")])
    returns = pd.concat([returns, future])
    got = build_selection_universe(
        master, fundamentals, returns, as_of_date="2023-12-31",
        min_observations=24,
    )
    expected = compute_return_statistics(returns.loc[returns.index <= pd.Timestamp("2023-12-31", tz="UTC")],
                                         min_observations=24)
    aaa = got.candidates.loc[got.candidates.symbol == "AAA", "annualized_geometric_return"].item()
    exp = expected.loc[expected.symbol == "AAA", "annualized_geometric_return"].item()
    assert aaa == pytest.approx(exp)


def test_screener_reweights_available_metrics_when_partial_nan():
    master, fundamentals, returns = _inputs()
    fundamentals = fundamentals.copy()
    fundamentals.loc[fundamentals.symbol == "BBB", "roic"] = np.nan
    got = build_selection_universe(
        master, fundamentals, returns, as_of_date="2023-12-31",
        ranking_weights={"roic": 0.5, "debt_to_equity": 0.5},
        ranking_directions={"roic": "higher", "debt_to_equity": "lower"},
        min_observations=24,
    )
    bbb_score = got.candidates.loc[got.candidates.symbol == "BBB", "selection_score"].item()
    assert np.isfinite(bbb_score)


def test_screener_requires_dated_return_index_for_point_in_time_safety():
    master, fundamentals, returns = _inputs()
    returns.index = range(len(returns))
    with pytest.raises(ValueError, match="DatetimeIndex"):
        build_selection_universe(master, fundamentals, returns, as_of_date="2023-12-31")


def test_return_statistics_rejects_infinite_values():
    with pytest.raises(ValueError, match="infinitos"):
        compute_return_statistics(pd.DataFrame({"A": [0.01, np.inf, 0.02]}), min_observations=2)


def test_screener_rejects_multiple_observations_in_same_month():
    master, fundamentals, returns = _inputs()
    duplicate_month = returns.iloc[[0]].copy()
    duplicate_month.index = [pd.Timestamp("2021-01-15", tz="UTC")]
    with pytest.raises(ValueError, match="más de una observación por mes"):
        build_selection_universe(master, fundamentals, pd.concat([returns, duplicate_month]),
                                 as_of_date="2023-12-31", min_observations=24)
