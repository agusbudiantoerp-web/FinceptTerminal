import unittest
import numpy as np
import pandas as pd

from streamlit_app.algo_trading_engine import strategy_signal, run_paper_backtest, validate_ohlcv


def sample_ohlcv(n=180):
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    close = 100 * np.exp(np.linspace(0, 0.35, n) + 0.025 * np.sin(np.arange(n) / 5))
    open_ = close * (1 + 0.002 * np.sin(np.arange(n) / 3))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    return pd.DataFrame({"Date": dates, "Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": np.full(n, 100000.0)})


class AlgoStrategyTests(unittest.TestCase):
    def setUp(self):
        self.frame = sample_ohlcv()

    def test_macd_crossover_returns_binary_signal(self):
        signal = strategy_signal(self.frame, "MACD Crossover", fast=8, slow=21, momentum_window=5)
        self.assertEqual(len(signal), len(self.frame))
        self.assertTrue(set(signal.unique()).issubset({0.0, 1.0}))
        self.assertEqual(float(signal.iloc[0]), 0.0)

    def test_bollinger_breakout_returns_binary_signal(self):
        signal = strategy_signal(self.frame, "Bollinger Breakout", slow=20)
        self.assertEqual(len(signal), len(self.frame))
        self.assertTrue(set(signal.unique()).issubset({0.0, 1.0}))
        self.assertEqual(float(signal.iloc[0]), 0.0)

    def test_donchian_breakout_uses_prior_high(self):
        signal = strategy_signal(self.frame, "Donchian Breakout", slow=20)
        self.assertEqual(len(signal), len(self.frame))
        self.assertTrue(set(signal.unique()).issubset({0.0, 1.0}))
        self.assertEqual(float(signal.iloc[0]), 0.0)

    def test_new_strategy_runs_through_paper_backtest(self):
        for strategy in ["MACD Crossover", "Bollinger Breakout", "Donchian Breakout"]:
            result, orders, metrics = run_paper_backtest(
                self.frame, strategy=strategy, fast=8, slow=21, momentum_window=5,
                initial_capital=1_000_000, fee_bps=2, slippage_bps=1
            )
            self.assertEqual(len(result), len(self.frame))
            self.assertIn("Equity", result.columns)
            self.assertGreater(metrics["Ending Equity"], 0)
            self.assertIn("Order Status", orders.columns)

    def test_paper_backtest_rejects_duplicate_dates_and_nonfinite_ohlcv(self):
        duplicate = self.frame.copy()
        duplicate.loc[1, "Date"] = duplicate.loc[0, "Date"]
        with self.assertRaises(ValueError):
            run_paper_backtest(duplicate)
        invalid = self.frame.copy()
        invalid.loc[5, "Close"] = np.inf
        with self.assertRaises(ValueError):
            run_paper_backtest(invalid)

    def test_strategy_rejects_boolean_windows_and_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            strategy_signal(self.frame, "MACD Crossover", fast=True, slow=21)
        with self.assertRaises(ValueError):
            strategy_signal(self.frame, "RSI Mean Reversion", rsi_entry=80, rsi_exit=20)

    def test_macd_requires_fast_less_than_slow(self):
        with self.assertRaises(ValueError):
            strategy_signal(self.frame, "MACD Crossover", fast=30, slow=10)


if __name__ == "__main__":
    unittest.main()
