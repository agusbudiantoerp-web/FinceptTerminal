from __future__ import annotations

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algo_trading_engine import run_paper_backtest, strategy_signal, validate_ohlcv


class AlgoTradingEngineTests(unittest.TestCase):
    def _frame(self):
        close = np.linspace(100, 160, 60)
        close[-1] = 80
        dates = pd.date_range("2025-01-01", periods=len(close), freq="D")
        return pd.DataFrame({
            "Date": dates,
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(len(close), 1000.0),
        })

    def test_strategy_signal_is_lagged_in_backtest(self):
        frame = self._frame()
        signal = strategy_signal(frame, "Moving Average Crossover", fast=2, slow=5)
        result, _, _ = run_paper_backtest(frame, "Moving Average Crossover",
            fast=2, slow=5, initial_capital=1_000_000, max_daily_loss_pct=20)
        self.assertEqual(result.loc[0, "Target Weight"], 0.0)
        self.assertGreaterEqual(float(signal.iloc[-2]), 0.0)

    def test_circuit_breaker_column_records_state_per_bar(self):
        result, _, metrics = run_paper_backtest(
            self._frame(), "Moving Average Crossover", fast=2, slow=5,
            initial_capital=1_000_000, fee_bps=0, slippage_bps=0,
            max_daily_loss_pct=0.5,
        )
        states = result["Circuit Breaker"].tolist()
        self.assertIn(True, states)
        first_trigger = states.index(True)
        self.assertTrue(all(not state for state in states[:first_trigger]))
        self.assertTrue(all(states[first_trigger:]))
        self.assertTrue(metrics["Circuit Breaker"])

    def test_signal_executes_at_next_open_without_an_extra_bar_delay(self):
        frame = self._frame().iloc[:35].copy()
        frame.loc[1, ["Open", "High", "Low", "Close"]] = [100, 111, 99, 110]
        signals = pd.Series(np.ones(len(frame)), index=frame.index)
        with patch("algo_trading_engine.strategy_signal", return_value=signals):
            result, _, _ = run_paper_backtest(
                frame, initial_capital=1_000_000, fee_bps=0, slippage_bps=0,
                max_daily_loss_pct=20,
            )
        self.assertGreater(result.loc[1, "Target Weight"], 0)
        self.assertAlmostEqual(result.loc[1, "Gross Return"], 0.95 * 0.10, places=8)

    def test_intraday_stop_loss_creates_a_filled_exit_at_stop_price(self):
        frame = self._frame().iloc[:35].copy()
        frame.loc[1, ["Open", "High", "Low", "Close"]] = [100, 101, 97, 99]
        signals = pd.Series(np.ones(len(frame)), index=frame.index)
        with patch("algo_trading_engine.strategy_signal", return_value=signals):
            result, orders, _ = run_paper_backtest(
                frame, initial_capital=1_000_000, stop_loss_pct=2,
                fee_bps=0, slippage_bps=0, max_daily_loss_pct=20,
            )
        self.assertEqual(result.loc[1, "Target Weight"], 0.0)
        stop_orders = orders[orders["Reason"] == "Stop loss"]
        self.assertEqual(len(stop_orders), 1)
        self.assertAlmostEqual(float(stop_orders.iloc[0]["Reference Price"]), 98.0)

    def test_circuit_breaker_liquidates_at_following_open(self):
        frame = self._frame().iloc[:35].copy()
        frame.loc[1, ["Open", "High", "Low", "Close"]] = [100, 100, 100, 100]
        frame.loc[2, ["Open", "High", "Low", "Close"]] = [90, 90, 90, 90]
        frame.loc[3, ["Open", "High", "Low", "Close"]] = [90, 90, 90, 90]
        signals = pd.Series(np.ones(len(frame)), index=frame.index)
        with patch("algo_trading_engine.strategy_signal", return_value=signals):
            result, orders, metrics = run_paper_backtest(
                frame, initial_capital=1_000_000, fee_bps=0, slippage_bps=0,
                max_daily_loss_pct=3,
            )
        self.assertTrue(result.loc[2, "Circuit Breaker"])
        self.assertEqual(result.loc[3, "Target Weight"], 0.0)
        liquidation = orders[orders["Reason"] == "Circuit breaker liquidation"]
        self.assertEqual(len(liquidation), 1)
        self.assertEqual(liquidation.iloc[0]["Side"], "SELL")
        self.assertTrue(metrics["Circuit Breaker"])

    def test_square_root_market_impact_increases_with_lower_volume(self):
        frame = self._frame().iloc[:35].copy()
        frame.loc[:, ["Open", "High", "Low", "Close"]] = [100.0, 101.0, 99.0, 100.0]
        signals = pd.Series(np.ones(len(frame)), index=frame.index)
        with patch("algo_trading_engine.strategy_signal", return_value=signals):
            liquid, _, liquid_metrics = run_paper_backtest(
                frame.assign(Volume=10_000_000.0), initial_capital=1_000_000,
                fee_bps=0, slippage_bps=0, market_impact_bps=100,
                max_daily_loss_pct=20,
            )
            illiquid, _, illiquid_metrics = run_paper_backtest(
                frame.assign(Volume=10_000.0), initial_capital=1_000_000,
                fee_bps=0, slippage_bps=0, market_impact_bps=100,
                max_daily_loss_pct=20,
            )
        self.assertGreater(illiquid_metrics["Estimated Market Impact Cost"],
                           liquid_metrics["Estimated Market Impact Cost"])
        self.assertLess(illiquid_metrics["Ending Equity"], liquid_metrics["Ending Equity"])
        self.assertGreater(illiquid["Volume Participation"].max(),
                           liquid["Volume Participation"].max())
        self.assertIn("Market Impact (bps)", illiquid.columns)
        self.assertIn("Estimated Impact Cost", illiquid.columns)

    def test_market_impact_coefficient_must_be_nonnegative_and_finite(self):
        frame = self._frame()
        with self.assertRaisesRegex(ValueError, "finite"):
            run_paper_backtest(frame, market_impact_bps=float("inf"))
        with self.assertRaisesRegex(ValueError, "0–5,000"):
            run_paper_backtest(frame, market_impact_bps=-1)

    def test_backtest_rejects_nonfinite_ohlcv(self):
        frame = self._frame()
        frame.loc[10, "Close"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            run_paper_backtest(frame)

    def test_csv_validation_rejects_duplicate_dates(self):
        frame = self._frame()
        frame.loc[1, "Date"] = frame.loc[0, "Date"]
        import io
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_ohlcv(io.StringIO(frame.to_csv(index=False)))


if __name__ == "__main__":
    unittest.main()
