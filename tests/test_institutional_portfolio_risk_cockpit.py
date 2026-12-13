import pandas as pd
import pytest
from institutional_portfolio_risk_cockpit import (normalize_performance_history, calculate_performance_risk, build_integrated_risk_snapshot)


def sample():
    return pd.DataFrame({"Date":["2026-01-01","2026-01-02","2026-01-03","2026-01-04"],
                         "NAV":[100,110,99,108], "Benchmark NAV":[100,105,102,106]})


def test_metrics_and_benchmark():
    result = calculate_performance_risk(sample(), 252)
    assert result["observations"] == 3
    assert result["total_return"] == pytest.approx(0.08)
    assert result["max_drawdown"] == pytest.approx(-0.1)
    assert "benchmark_beta" in result


def test_rejects_duplicate_dates():
    data = sample()
    data.loc[1, "Date"] = data.loc[0, "Date"]
    with pytest.raises(ValueError, match="duplikat"):
        normalize_performance_history(data)


def test_rejects_non_positive_nav():
    data = sample()
    data.loc[2, "NAV"] = 0
    with pytest.raises(ValueError, match="lebih besar dari nol"):
        calculate_performance_risk(data)


def test_rejects_invalid_risk_free_rate():
    data = sample()
    data["Risk Free Rate"] = [0.05, 1.2, 0.05, 0.05]
    with pytest.raises(ValueError, match="Risk Free Rate"):
        calculate_performance_risk(data)

def test_historical_var_cvar_are_reported_from_nav_returns():
    result = calculate_performance_risk(sample(), 252)
    assert result["historical_var_95"] == pytest.approx(0.0809090909)
    assert result["historical_cvar_95"] == pytest.approx(0.1)
    assert result["cvar_tail_observations"] == 1

def test_integrated_snapshot_adds_holdings_concentration_and_counterparty_exposure():
    performance = calculate_performance_risk(sample(), 252)
    holdings = pd.DataFrame({
        "Date": ["2026-01-04"] * 3, "Symbol": ["AAA", "BBB", "CCC"],
        "Market Value": [60.0, 30.0, 10.0], "Sector": ["Tech", "Bank", "Energy"],
        "Currency": ["IDR"] * 3,
    })
    trades = pd.DataFrame([{
        "trade_id": "T1", "counterparty": "BANK-A", "netting_set": "CSA-1",
        "mtm": 100.0, "collateral_received": 0.0, "collateral_posted": 0.0,
        "threshold": 0.0, "independent_amount": 0.0,
        "minimum_transfer_amount": 0.0, "pfe_addon": 20.0,
    }])
    result = build_integrated_risk_snapshot(performance, holdings=holdings, trades=trades)
    assert result["concentration"]["hhi"] == pytest.approx(4600.0)
    assert result["counterparty_summary"]["counterparty"].tolist() == ["BANK-A"]
    assert result["counterparty_summary"]["pfe_proxy"].iloc[0] > 0

def test_integrated_snapshot_rejects_incomplete_performance_metrics():
    with pytest.raises(ValueError, match="missing risk metrics"):
        build_integrated_risk_snapshot({"annualized_volatility": 0.2})
