import numpy as np
import pandas as pd
import pytest

from portfolio_rebalancing import calculate_rebalance, build_optimizer_rebalance_input


def sample_holdings():
    return pd.DataFrame({
        "Ticker": ["AAA", "BBB", "CCC"],
        "Current Value": [50000.0, 30000.0, 20000.0],
        "Target Weight": [0.50, 0.30, 0.20],
    })


def test_rebalancing_without_cash_reserve_preserves_existing_target_behavior():
    result = calculate_rebalance(sample_holdings(), transaction_cost_bps=10)
    summary = result["summary"]
    assert np.isclose(summary["investable_value"], 100000.0)
    assert np.isclose(summary["cash_reserve"], 0.0)
    assert np.isclose(summary["one_way_turnover"], 0.0)
    assert np.isclose(summary["estimated_cost"], 0.0)


def test_cash_reserve_reduces_investable_target_and_generates_sell_orders():
    result = calculate_rebalance(sample_holdings(), transaction_cost_bps=10, cash_reserve_pct=10)
    summary = result["summary"]
    assert np.isclose(summary["investable_value"], 90000.0)
    assert np.isclose(summary["cash_reserve"], 10000.0)
    assert np.isclose(summary["cash_reserve_pct"], 10.0)
    assert np.isclose(summary["sells"], 10000.0)
    assert np.isclose(summary["buys"], 0.0)
    assert np.isclose(summary["estimated_cost"], 10.0)
    assert np.isclose(summary["post_cost_value"], 99990.0)


def test_cash_reserve_and_trade_parameters_are_validated():
    data = sample_holdings()
    with pytest.raises(ValueError, match="Cash reserve"):
        calculate_rebalance(data, cash_reserve_pct=100)
    with pytest.raises(ValueError, match="Cash reserve"):
        calculate_rebalance(data, cash_reserve_pct=float("nan"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_rebalance(data, min_trade_value=float("inf"))



def test_optimizer_handoff_builds_exact_target_frame():
    frame = build_optimizer_rebalance_input(
        {"bbca.jk": 0.6, "SPY": 0.4},
        {"BBCA.JK": 70_000, "SPY": 30_000},
    )
    assert frame["Ticker"].tolist() == ["BBCA.JK", "SPY"]
    assert frame["Current Value"].tolist() == [70_000, 30_000]
    assert frame["Target Weight"].tolist() == [0.6, 0.4]


def test_optimizer_handoff_rejects_symbol_mismatch_and_invalid_weights():
    with pytest.raises(ValueError, match="match"):
        build_optimizer_rebalance_input({"AAA": 1.0}, {"BBB": 100})
    with pytest.raises(ValueError, match="sum to 100"):
        build_optimizer_rebalance_input({"AAA": 0.6, "BBB": 0.6}, {"AAA": 50, "BBB": 50})


def test_optimizer_handoff_rejects_boolean_nonfinite_and_zero_values():
    with pytest.raises(ValueError, match="boolean"):
        build_optimizer_rebalance_input({"AAA": True}, {"AAA": 100})
    with pytest.raises(ValueError, match="finite"):
        build_optimizer_rebalance_input({"AAA": 1.0}, {"AAA": float("inf")})
    with pytest.raises(ValueError, match="positive"):
        build_optimizer_rebalance_input({"AAA": 1.0}, {"AAA": 0})
