from __future__ import annotations

import sys
import unittest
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
