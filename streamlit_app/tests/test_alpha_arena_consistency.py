import unittest
import numpy as np
import pandas as pd

from alpha_arena import summarize_arena_consistency


class AlphaArenaConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.board = pd.DataFrame([
            {"Symbol": "AAA", "Strategy": "Momentum", "OOS Return %": 10.0, "OOS CAGR %": 8.0, "OOS Sharpe": 1.2, "OOS Max Drawdown %": -8.0},
            {"Symbol": "BBB", "Strategy": "Momentum", "OOS Return %": -2.0, "OOS CAGR %": -1.0, "OOS Sharpe": -0.1, "OOS Max Drawdown %": -15.0},
            {"Symbol": "CCC", "Strategy": "Momentum", "OOS Return %": 4.0, "OOS CAGR %": 3.0, "OOS Sharpe": 0.8, "OOS Max Drawdown %": -10.0},
            {"Symbol": "AAA", "Strategy": "Buy & Hold", "OOS Return %": 2.0, "OOS CAGR %": 1.0, "OOS Sharpe": 0.2, "OOS Max Drawdown %": -12.0},
            {"Symbol": "BBB", "Strategy": "Buy & Hold", "OOS Return %": 1.0, "OOS CAGR %": 0.5, "OOS Sharpe": 0.1, "OOS Max Drawdown %": -9.0},
        ])

    def test_aggregates_cross_symbol_consistency(self):
        result = summarize_arena_consistency(self.board)
        momentum = result.set_index("Strategy").loc["Momentum"]
        self.assertEqual(momentum["Symbol Coverage"], 3)
        self.assertEqual(momentum["Positive OOS Symbols"], 2)
        self.assertEqual(momentum["Negative OOS Symbols"], 1)
        self.assertAlmostEqual(momentum["Positive OOS Rate %"], 200 / 3)
        self.assertAlmostEqual(momentum["Median OOS Return %"], 4.0)
        self.assertAlmostEqual(momentum["Worst OOS Return %"], -2.0)

    def test_missing_metrics_use_metric_specific_coverage(self):
        frame = self.board.copy()
        frame.loc[0, "OOS Sharpe"] = np.nan
        result = summarize_arena_consistency(frame).set_index("Strategy")
        self.assertEqual(result.loc["Momentum", "Symbol Coverage"], 3)
        self.assertEqual(result.loc["Momentum", "Return Coverage"], 3)
        self.assertAlmostEqual(result.loc["Momentum", "Median OOS Sharpe"], 0.35)

    def test_rejects_duplicate_symbol_strategy_pair(self):
        frame = pd.concat([self.board, self.board.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize_arena_consistency(frame)

    def test_rejects_invalid_schema_and_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, "missing columns"):
            summarize_arena_consistency(pd.DataFrame({"Symbol": ["A"]}))
        frame = self.board.copy()
        frame.loc[0, "OOS Return %"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_arena_consistency(frame)

    def test_rejects_empty_and_blank_keys(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            summarize_arena_consistency(self.board.iloc[0:0])
        frame = self.board.copy()
        frame.loc[0, "Strategy"] = " "
        with self.assertRaisesRegex(ValueError, "populated"):
            summarize_arena_consistency(frame)


if __name__ == "__main__":
    unittest.main()
