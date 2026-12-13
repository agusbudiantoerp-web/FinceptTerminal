import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))

from cashflow_analytics import prepare_external_flows, xirr, modified_dietz


def sample_flows():
    return pd.DataFrame({
        "Date": ["2025-01-01", "2025-07-01"],
        "External Flow": [20_000.0, -5_000.0],
    })


def test_prepare_flows_normalizes_and_aggregates_dates():
    frame = pd.DataFrame({"Date": ["2025-01-01", "2025-01-01", "2025-03-01"],
                          "External Flow": [10, 15, -5]})
    result = prepare_external_flows(frame)
    assert len(result) == 2
    assert result.iloc[0]["External Flow"] == 25


def test_prepare_flows_rejects_missing_and_zero_flows():
    with pytest.raises(ValueError):
        prepare_external_flows(pd.DataFrame({"Date": ["2025-01-01"]}))
    with pytest.raises(ValueError):
        prepare_external_flows(pd.DataFrame({"Date": ["2025-01-01"], "External Flow": [0]}))


def test_modified_dietz_with_midperiod_contribution():
    flows = pd.DataFrame({"Date": pd.to_datetime(["2025-07-01"], utc=True),
                          "External Flow": [50.0]})
    result = modified_dietz(flows, 100.0, 165.0, "2026-01-01")
    assert result["pnl"] == pytest.approx(15.0)
    assert result["return"] > 0
    assert result["weighted_capital"] > 100


def test_xirr_matches_simple_annualized_cash_flow():
    flows = pd.DataFrame({"Date": pd.to_datetime(["2025-01-01"], utc=True),
                          "External Flow": [0.0]})
    result = xirr(flows, 100.0, 110.0, "2026-01-01")
    assert result["status"] == "UNIQUE_ROOT"
    assert result["xirr"] == pytest.approx(0.10, abs=0.001)


def test_xirr_uses_contributions_and_withdrawals():
    flows = sample_flows()
    result = xirr(flows, 100_000.0, 130_000.0, "2026-01-01")
    assert result["status"] in {"UNIQUE_ROOT", "MULTIPLE_ROOTS"}
    assert len(result["cashflows"]) >= 3


def test_xirr_rejects_invalid_valuation_date():
    flows = sample_flows()
    with pytest.raises(ValueError):
        xirr(flows, 100_000.0, 130_000.0, "2025-01-01")


def test_dietz_rejects_nonpositive_denominator():
    flows = pd.DataFrame({"Date": pd.to_datetime(["2025-06-01"], utc=True),
                          "External Flow": [-200.0]})
    with pytest.raises(ValueError):
        modified_dietz(flows, 100.0, 50.0, "2026-01-01")



def test_prepare_flows_rejects_boolean_invalid_rows_and_aggregation_overflow():
    with pytest.raises(ValueError, match="boolean"):
        prepare_external_flows(pd.DataFrame({"Date": ["2025-01-01"], "External Flow": [True]}))
    with pytest.raises(ValueError, match="valid"):
        prepare_external_flows(pd.DataFrame({"Date": ["bad-date"], "External Flow": [10]}))
    with pytest.raises(ValueError, match="overflowed"):
        prepare_external_flows(pd.DataFrame({
            "Date": ["2025-01-01", "2025-01-01"],
            "External Flow": [1e308, 1e308],
        }))


def test_xirr_and_dietz_reject_boolean_values_and_invalid_rows():
    flows = sample_flows()
    bad = flows.copy()
    bad["External Flow"] = bad["External Flow"].astype(object)
    bad.loc[0, "External Flow"] = True
    with pytest.raises(ValueError, match="boolean"):
        xirr(bad, 100_000, 130_000, "2026-01-01")
    with pytest.raises(ValueError, match="boolean"):
        modified_dietz(bad, 100_000, 130_000, "2026-01-01")
    bad = flows.copy()
    bad.loc[0, "External Flow"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        xirr(bad, 100_000, 130_000, "2026-01-01")


def test_modified_dietz_rejects_overflowing_aggregations():
    flows = pd.DataFrame({
        "Date": pd.to_datetime(["2025-01-01", "2025-06-01"], utc=True),
        "External Flow": [1e308, 1e308],
    })
    with pytest.raises(ValueError, match="overflowed"):
        modified_dietz(flows, 100, 200, "2026-01-01")
