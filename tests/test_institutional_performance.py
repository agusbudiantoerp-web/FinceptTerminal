from datetime import timezone

import pandas as pd
import pytest

from institutional_performance import linked_modified_dietz, money_weighted_return


def navs():
    return pd.DataFrame([
        {"as_of": "2026-12-01", "nav": 1000.0, "currency": "IDR"},
        {"as_of": "2026-12-06", "nav": 1100.0, "currency": "IDR"},
        {"as_of": "2026-12-11", "nav": 1210.0, "currency": "IDR"},
    ])


def test_linked_modified_dietz_without_external_flows_links_daily_returns():
    flows = pd.DataFrame(columns=["Date", "External Flow"])
    result = linked_modified_dietz(navs(), flows)
    assert result["linked_return"] == pytest.approx(0.21)
    assert len(result["periods"]) == 2


def test_external_flow_is_weighted_by_time_and_removed_from_performance():
    flows = pd.DataFrame([{"Date": "2026-12-06", "External Flow": 100.0}])
    result = linked_modified_dietz(navs(), flows)
    assert result["periods"].iloc[0]["Modified Dietz Return"] == pytest.approx(0.10)
    assert result["periods"].iloc[1]["Modified Dietz Return"] == pytest.approx(0.10)
    assert result["linked_return"] == pytest.approx(0.21)


def test_external_flows_outside_nav_window_and_mixed_currency_are_rejected():
    flows = pd.DataFrame([{"Date": "2026-11-30", "External Flow": 100.0}])
    with pytest.raises(ValueError, match="rentang"):
        linked_modified_dietz(navs(), flows)
    mixed = navs()
    mixed.loc[2, "currency"] = "USD"
    with pytest.raises(ValueError, match="satu base currency"):
        linked_modified_dietz(mixed, pd.DataFrame(columns=["Date", "External Flow"]))


def test_xirr_uses_beginning_and_ending_nav_with_external_flow_perspective():
    flows = pd.DataFrame([{"Date": "2026-12-06", "External Flow": 100.0}])
    result = money_weighted_return(navs(), flows)
    assert result["status"] == "UNIQUE_ROOT"
    assert result["xirr"] > 0
    cf = result["cashflows"]
    assert cf.iloc[0]["Investor Cash Flow"] == -1000.0
    assert cf.iloc[-1]["Investor Cash Flow"] == 1210.0


def test_invalid_or_non_finite_flows_are_rejected():
    flows = pd.DataFrame([{"Date": "2026-12-06", "External Flow": float("inf")}])
    with pytest.raises(ValueError, match="finite"):
        linked_modified_dietz(navs(), flows)
