import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
from performance_attribution import (
    prepare_nav_series, performance_metrics, build_drawdown_series,
    prepare_holdings_attribution,
)


def test_nav_returns_and_metrics_with_benchmark():
    frame = pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=5),
        "Portfolio NAV": [100, 102, 101, 105, 108],
        "Benchmark NAV": [100, 101, 102, 103, 104],
    })
    nav = prepare_nav_series(frame)
    result = performance_metrics(nav, periods_per_year=4)
    assert result["Observations"] == 4
    assert "Beta" in result
    assert result["Cumulative Return"] == pytest.approx(0.08)


def test_nav_rejects_duplicate_dates_and_nonpositive_nav():
    frame = pd.DataFrame({"Date": ["2025-01-01"] * 3,
                          "Portfolio NAV": [100, 101, 102]})
    with pytest.raises(ValueError):
        prepare_nav_series(frame)
    frame = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=3),
                          "Portfolio NAV": [100, 0, 102]})
    with pytest.raises(ValueError):
        prepare_nav_series(frame)


def test_drawdown_series_identifies_peak_to_trough():
    nav = prepare_nav_series(pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=4),
        "Portfolio NAV": [100, 110, 99, 108],
    }))
    dd = build_drawdown_series(nav)
    assert dd["Drawdown"].min() == pytest.approx(-0.10)


def test_holdings_attribution_contributions_and_weights():
    frame = pd.DataFrame({
        "Date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"],
        "Symbol": ["AAA", "BBB", "AAA", "BBB"],
        "Weight": [0.6, 0.4, 0.5, 0.5],
        "Return": [0.02, -0.01, -0.02, 0.03],
    })
    detail, summary = prepare_holdings_attribution(frame)
    aaa = summary.loc[summary.Symbol == "AAA", "Total_Contribution"].iloc[0]
    assert aaa == pytest.approx(0.002)
    assert len(detail) == 4


def test_holdings_attribution_rejects_weights_not_summing_to_one():
    frame = pd.DataFrame({"Date": ["2025-01-01", "2025-01-01"],
                          "Symbol": ["AAA", "BBB"], "Weight": [0.6, 0.3],
                          "Return": [0.02, 0.01]})
    with pytest.raises(ValueError):
        prepare_holdings_attribution(frame)


def test_attribution_rejects_impossible_asset_return():
    frame = pd.DataFrame({"Date": ["2025-01-01"], "Symbol": ["AAA"],
                          "Weight": [1.0], "Return": [-1.0]})
    with pytest.raises(ValueError):
        prepare_holdings_attribution(frame)


def test_performance_requires_sufficient_observations():
    nav = pd.DataFrame({"Portfolio Return": [0.01]})
    with pytest.raises(ValueError):
        performance_metrics(nav)
