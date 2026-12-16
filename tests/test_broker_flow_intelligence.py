from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
from broker_flow_intelligence import normalize_broker_flow, summarize_broker_flow


def sample():
    return pd.DataFrame([
        {"Date": "2026-01-01", "Ticker": "bbca.jk", "Broker": "YP",
         "Buy Value": 1000, "Sell Value": 400,
         "Foreign Buy Value": 500, "Foreign Sell Value": 200},
        {"Date": "2026-01-01", "Ticker": "BBCA.JK", "Broker": "CC",
         "Buy Value": 200, "Sell Value": 300,
         "Foreign Buy Value": 100, "Foreign Sell Value": 150},
        {"Date": "2026-01-02", "Ticker": "TLKM.JK", "Broker": "YP",
         "Buy Value": 500, "Sell Value": 100},
    ])


def test_normalizes_broker_flow_and_keeps_missing_foreign_data_unknown():
    data = normalize_broker_flow(sample())
    yp = data.loc[(data["Ticker"] == "BBCA.JK") & (data["Broker"] == "YP")].iloc[0]
    assert yp["Net Value"] == 600
    assert pd.isna(data.iloc[2]["Foreign Net Value"])
    summary = summarize_broker_flow(data, "Ticker")
    bbca = summary.loc[summary["Ticker"] == "BBCA.JK"].iloc[0]
    assert bbca["Net_Value"] == 500
    assert bbca["Foreign_Net_Value"] == 250


def test_rejects_empty_missing_invalid_and_duplicate_columns():
    with pytest.raises(ValueError, match="non-empty"):
        normalize_broker_flow(pd.DataFrame())
    with pytest.raises(ValueError, match="Missing required"):
        normalize_broker_flow(pd.DataFrame({"Date": ["2026-01-01"]}))
    dup = pd.DataFrame(
        [["2026-01-01", "AAA", "YP", 1, 0, 2]],
        columns=["Date", "Ticker", "Broker", "Buy Value", "Buy Value", "Sell Value"],
    )
    with pytest.raises(ValueError, match="unique"):
        normalize_broker_flow(dup)
    bad = sample()
    bad.loc[0, "Date"] = "not-a-date"
    with pytest.raises(ValueError, match="valid and non-empty"):
        normalize_broker_flow(bad)


def test_rejects_boolean_negative_and_nonfinite_values():
    bad = sample()
    bad["Buy Value"] = bad["Buy Value"].astype(object)
    bad.loc[0, "Buy Value"] = True
    with pytest.raises(ValueError, match="boolean"):
        normalize_broker_flow(bad)
    bad = sample()
    bad.loc[0, "Sell Value"] = -1
    with pytest.raises(ValueError, match="cannot be negative"):
        normalize_broker_flow(bad)
    bad = sample()
    bad["Foreign Buy Value"] = bad["Foreign Buy Value"].astype(object)
    bad.loc[0, "Foreign Buy Value"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        normalize_broker_flow(bad)


def test_rejects_derived_and_group_aggregation_overflow():
    bad = pd.DataFrame([
        {"Date": "2026-01-01", "Ticker": "AAA", "Broker": "YP",
         "Buy Value": 1e308, "Sell Value": 0},
        {"Date": "2026-01-02", "Ticker": "AAA", "Broker": "YP",
         "Buy Value": 1e308, "Sell Value": 0},
    ])
    normalized = normalize_broker_flow(bad)
    with pytest.raises(ValueError, match="aggregation overflowed"):
        summarize_broker_flow(normalized, "Ticker")
    bad = sample()
    bad["Buy Value"] = pd.Series([1e308, 200.0, 500.0], index=bad.index, dtype=float)
    bad["Sell Value"] = pd.Series([-1e308, 300.0, 100.0], index=bad.index, dtype=float)
    with pytest.raises(ValueError, match="cannot be negative"):
        normalize_broker_flow(bad)


def test_summary_rejects_unsupported_group_and_duplicate_columns():
    data = normalize_broker_flow(sample())
    with pytest.raises(ValueError, match="Unsupported"):
        summarize_broker_flow(data, "Currency")
    duplicate = pd.concat([data, data[["Net Value"]]], axis=1)
    with pytest.raises(ValueError, match="unique columns"):
        summarize_broker_flow(duplicate, "Ticker")
