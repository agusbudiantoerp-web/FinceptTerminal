import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer_bridge import build_weighted_portfolio_history, optimizer_weights_frame


def sample():
    return pd.DataFrame({
        "Date": ["2026-01-03", "2026-01-01", "2026-01-02"],
        "AAA": [0.03, 0.01, -0.02],
        "BBB": [0.01, 0.02, 0.01],
    })


def test_weighted_history_aligns_weights_and_sorts_dates():
    result = build_weighted_portfolio_history(sample(), {"AAA": 0.6, "BBB": 0.4})
    expected_returns = np.array([0.014, -0.008, 0.022])
    assert result["Date"].is_monotonic_increasing
    assert result["NAV"].iloc[-1] == pytest.approx(100 * np.prod(1 + expected_returns))


def test_weighted_history_rejects_unmatched_assets_and_bad_weights():
    with pytest.raises(ValueError, match="match"):
        build_weighted_portfolio_history(sample(), {"AAA": 1.0, "CCC": 0.0})
    with pytest.raises(ValueError, match="sum"):
        build_weighted_portfolio_history(sample(), {"AAA": 0.5, "BBB": 0.4})
    with pytest.raises(ValueError, match="boolean"):
        build_weighted_portfolio_history(sample(), {"AAA": True, "BBB": 0.0})


def test_weighted_history_rejects_nonfinite_returns():
    data = sample()
    data.loc[0, "AAA"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        build_weighted_portfolio_history(data, {"AAA": 0.5, "BBB": 0.5})


def test_allocation_export_is_valid_and_sorted():
    result = optimizer_weights_frame({"AAA": 0.25, "BBB": 0.75}, "Maximum Sharpe")
    assert result.iloc[0]["Symbol"] == "BBB"
    assert result["Target Weight"].sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="sum"):
        optimizer_weights_frame({"AAA": 0.2, "BBB": 0.2}, "Risk Parity")


def test_portfolio_backtest_supports_buy_hold_and_monthly_rebalance():
    from portfolio_optimizer_bridge import simulate_optimizer_allocation
    data = pd.DataFrame({
        "Date": ["2026-02-02", "2026-01-02", "2026-01-30", "2026-02-03"],
        "AAA": [0.10, 0.10, 0.00, -0.05],
        "BBB": [0.00, 0.00, 0.20, 0.10],
    })
    weights = {"AAA": 0.5, "BBB": 0.5}
    buy_hold = simulate_optimizer_allocation(data, weights, rebalance="never", transaction_cost_bps=0)
    monthly = simulate_optimizer_allocation(data, weights, rebalance="monthly", transaction_cost_bps=10)
    assert buy_hold["Date"].is_monotonic_increasing
    assert len(buy_hold) == 4
    assert monthly.loc[2, "Turnover"] > 0
    assert monthly.loc[2, "Transaction Cost"] > 0
    assert monthly.loc[3, "Turnover"] == pytest.approx(0.0)


def test_portfolio_backtest_rejects_bad_rebalance_and_capital():
    from portfolio_optimizer_bridge import simulate_optimizer_allocation
    with pytest.raises(ValueError, match="Rebalance"):
        simulate_optimizer_allocation(sample(), {"AAA": 0.5, "BBB": 0.5}, rebalance="weekly")
    with pytest.raises(ValueError, match="Capital"):
        simulate_optimizer_allocation(sample(), {"AAA": 0.5, "BBB": 0.5}, initial_capital=0)
