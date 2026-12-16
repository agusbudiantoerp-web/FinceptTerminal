import unittest
import numpy as np
import pandas as pd

from streamlit_app.multi_asset_strategy_engine import build_asset_signal, run_multi_asset_strategy


def prices_frame(n=220):
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    x = np.arange(n, dtype=float)
    return pd.DataFrame({
        "AAA": 100 * np.exp(0.0008*x + 0.025*np.sin(x/7)),
        "BBB": 80 * np.exp(0.0005*x + 0.035*np.sin(x/11 + 1)),
        "SPY": 400 * np.exp(0.0006*x + 0.012*np.sin(x/9)),
    }, index=idx)


class MultiAssetStrategyExpansionTests(unittest.TestCase):
    def setUp(self):
        self.prices = prices_frame()

    def test_new_signals_return_valid_positions(self):
        for strategy in ["MACD Crossover", "Bollinger Breakout", "Donchian Breakout"]:
            signal = build_asset_signal(self.prices["AAA"], strategy, lookback=10,
                                        short_window=8, long_window=30)
            self.assertEqual(len(signal), len(self.prices))
            self.assertTrue(np.isfinite(signal.to_numpy()).all())
            self.assertTrue(set(signal.unique()).issubset({0.0, 1.0}))

    def test_new_strategies_run_in_multi_asset_portfolio(self):
        for strategy in ["MACD Crossover", "Bollinger Breakout", "Donchian Breakout"]:
            result = run_multi_asset_strategy(
                self.prices, {"AAA": 50, "BBB": 50},
                {"AAA": strategy, "BBB": "Momentum"}, benchmark="SPY",
                lookback=10, short_window=8, long_window=30,
                initial_capital=1_000_000, cost_bps=5
            )
            self.assertEqual(result["observations"], len(self.prices))
            self.assertIn("Benchmark Equity", result["daily"].columns)
            self.assertIn("Information Ratio", result["metrics"])
            self.assertGreater(result["metrics"]["Ending Equity"], 0)

    def test_macd_rejects_invalid_fast_slow_order(self):
        with self.assertRaises(ValueError):
            build_asset_signal(self.prices["AAA"], "MACD Crossover",
                               lookback=10, short_window=30, long_window=20)

    def test_unknown_strategy_is_rejected(self):
        with self.assertRaises(ValueError):
            build_asset_signal(self.prices["AAA"], "Unknown Model", long_window=30)



    def test_rejects_boolean_annualization_and_nonfinite_capital(self):
        with self.assertRaisesRegex(ValueError, "Annualization"):
            run_multi_asset_strategy(
                self.prices, {"AAA": 50, "BBB": 50},
                {"AAA": "Momentum", "BBB": "Momentum"},
                annualization=True,
            )
        with self.assertRaisesRegex(ValueError, "capital"):
            run_multi_asset_strategy(
                self.prices, {"AAA": 50, "BBB": 50},
                {"AAA": "Momentum", "BBB": "Momentum"},
                initial_capital=float("inf"),
            )

    def test_rejects_overflowed_allocation_total(self):
        with self.assertRaisesRegex(ValueError, "finite positive total"):
            run_multi_asset_strategy(
                self.prices, {"AAA": 1e308, "BBB": 1e308},
                {"AAA": "Momentum", "BBB": "Momentum"}, benchmark="SPY",
            )

    def test_rejects_duplicate_timestamps(self):
        duplicated = self.prices.copy()
        duplicated.index = list(duplicated.index[:-1]) + [duplicated.index[-2]]
        with self.assertRaisesRegex(ValueError, "timestamps must be unique"):
            run_multi_asset_strategy(
                duplicated, {"AAA": 50, "BBB": 50},
                {"AAA": "Momentum", "BBB": "Momentum"},
            )

    def test_rejects_invalid_benchmark_prices(self):
        invalid = self.prices.copy()
        invalid.loc[invalid.index[-1], "SPY"] = 0
        with self.assertRaisesRegex(ValueError, "positive asset and benchmark"):
            run_multi_asset_strategy(
                invalid, {"AAA": 50, "BBB": 50},
                {"AAA": "Momentum", "BBB": "Momentum"}, benchmark="SPY",
            )


if __name__ == "__main__":
    unittest.main()
