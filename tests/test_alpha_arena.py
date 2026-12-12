import numpy as np
import pandas as pd
import pytest

from alpha_arena import run_arena


def sample_prices(n=180, seed=41):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    returns = rng.normal(0.0004, 0.012, (n, 3))
    levels = 100 * np.cumprod(1 + returns, axis=0)
    return pd.DataFrame(levels, index=dates, columns=["AAA", "BBB", "CCC"])


def test_arena_returns_full_and_out_of_sample_leaderboard():
    board, curves = run_arena(sample_prices(), transaction_cost_bps=5, train_fraction=0.7)
    expected = {"OOS Rank", "Symbol", "Strategy", "Training Sharpe", "OOS Return %",
                "OOS CAGR %", "OOS Sharpe", "OOS Max Drawdown %",
                "OOS Active Return %", "OOS Tracking Error %", "OOS Information Ratio"}
    assert expected.issubset(board.columns)
    assert len(board) == 12
    assert board["OOS Rank"].tolist() == list(range(1, len(board) + 1))
    assert {"AAA · Buy & Hold", "BBB · Momentum"}.issubset(curves.columns)


def test_buy_and_hold_oos_active_return_is_zero():
    board, _ = run_arena(sample_prices(), train_fraction=0.65)
    buy_hold = board[board["Strategy"] == "Buy & Hold"]
    assert np.allclose(buy_hold["OOS Active Return %"], 0.0, atol=1e-9)
    assert np.allclose(buy_hold["OOS Tracking Error %"], 0.0, atol=1e-9)


@pytest.mark.parametrize("cost,fraction", [(501, 0.7), (-1, 0.7), (5, 0.4), (5, 0.95)])
def test_invalid_arena_parameters_are_rejected(cost, fraction):
    with pytest.raises(ValueError):
        run_arena(sample_prices(), transaction_cost_bps=cost, train_fraction=fraction)


def test_empty_and_short_price_matrices_are_rejected():
    with pytest.raises(ValueError):
        run_arena(pd.DataFrame())
    with pytest.raises(ValueError):
        run_arena(sample_prices(30))


def test_non_finite_prices_are_cleaned_or_rejected_without_corrupting_metrics():
    prices = sample_prices()
    prices.iloc[10, 0] = np.inf
    board, _ = run_arena(prices)
    assert np.isfinite(board["OOS Return %"]).all()
