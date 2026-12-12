import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))

from unified_risk_dashboard import (
    build_risk_snapshot, concentration_metrics, stress_test, calculate_var_cvar,
)


def fixture_data():
    accounts = [
        {"account_id": "A", "account_name": "Alpha", "currency": "IDR"},
        {"account_id": "B", "account_name": "Beta", "currency": "USD"},
    ]
    snapshots = {
        "A": {"cash": 1000, "realized_pnl": 20, "positions": [
            {"symbol": "AAA", "quantity": 10, "average_cost": 50, "realized_pnl": 20}]},
        "B": {"cash": 100, "realized_pnl": 0, "positions": [
            {"symbol": "AAA", "quantity": 2, "average_cost": 40, "realized_pnl": 0}]},
    }
    return accounts, snapshots, {"AAA": 60}


def test_currency_totals_remain_separate_and_marks_value_positions():
    accounts, snapshots, marks = fixture_data()
    account_frame, positions, concentration = build_risk_snapshot(accounts, snapshots, marks)
    assert set(account_frame["Currency"]) == {"IDR", "USD"}
    assert account_frame.loc[account_frame.Currency == "IDR", "Gross Exposure"].iloc[0] == 600
    assert account_frame.loc[account_frame.Currency == "USD", "Equity (cash + marked positions)"].iloc[0] == 220
    assert len(concentration) == 2


def test_missing_mark_does_not_invent_market_value():
    accounts, snapshots, _ = fixture_data()
    _, positions, _ = build_risk_snapshot(accounts, snapshots, {})
    assert positions.empty


def test_concentration_hhi_and_top_weight():
    frame = pd.DataFrame({"Currency": ["IDR", "IDR"], "Symbol": ["A", "B"],
                          "Market Value": [75, 25], "Weight %": [75, 25]})
    result = concentration_metrics(frame).iloc[0]
    assert result["Top 1 Weight %"] == 75
    assert result["Top 5 Weight %"] == 100
    assert result["HHI"] == pytest.approx(0.625)


def test_stress_scenario_calculation():
    positions = pd.DataFrame({"Currency": ["IDR"], "Market Value": [1000]})
    result = stress_test(positions, {"Down 10": -0.10})
    assert result["P&L Impact"].iloc[0] == -100


def test_stress_rejects_loss_beyond_total_value():
    with pytest.raises(ValueError):
        stress_test(pd.DataFrame({"Currency": ["IDR"], "Market Value": [100]}),
                    {"Invalid": -1.1})


def test_var_cvar_requires_at_least_30_returns():
    with pytest.raises(ValueError):
        calculate_var_cvar(pd.Series([0.01, -0.02] * 5))


def test_var_cvar_returns_historical_and_parametric_metrics():
    returns = pd.Series([0.002, -0.003, 0.001, -0.01, 0.004] * 10)
    result = calculate_var_cvar(returns, 0.95)
    assert result["Observations"] == 50
    assert result["Historical VaR"] > 0
    assert result["Historical CVaR"] >= result["Historical VaR"]
    assert result["Parametric VaR"] > 0
    assert result["Parametric CVaR"] >= result["Parametric VaR"]
