from __future__ import annotations

import unittest

from streamlit_app.native_backtesting import validate_backtest_request


def valid_payload():
    return {
        "symbols": ["SPY", "QQQ"],
        "startDate": "2022-01-01",
        "endDate": "2025-01-01",
        "interval": "1d",
        "initialCapital": 100000.0,
        "commission": 0.001,
        "slippage": 0.0005,
        "positionSizing": "percent",
        "positionSizeValue": 100.0,
        "benchmarkSymbol": "SPY",
        "riskFreeRate": 0.02,
        "fillTiming": "next_open",
        "strategy": {"type": "moving_average", "params": {"window": 20}},
    }


class NativeBacktestValidationTests(unittest.TestCase):
    def test_accepts_valid_request(self):
        validate_backtest_request(valid_payload())

    def test_rejects_duplicate_symbols(self):
        payload = valid_payload()
        payload["symbols"] = ["SPY", "spy"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_backtest_request(payload)

    def test_rejects_symbol_with_whitespace(self):
        payload = valid_payload()
        payload["symbols"] = ["SPY US"]
        with self.assertRaisesRegex(ValueError, "symbols"):
            validate_backtest_request(payload)

    def test_rejects_invalid_or_excessive_date_range(self):
        for start, end in [("2025-01-01", "2024-01-01"), ("1900-01-01", "2025-01-01"), ("bad", "2025-01-01")]:
            payload = valid_payload()
            payload["startDate"], payload["endDate"] = start, end
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                validate_backtest_request(payload)

    def test_rejects_non_finite_numeric_inputs(self):
        for field in ("initialCapital", "commission", "slippage", "riskFreeRate", "positionSizeValue"):
            payload = valid_payload()
            payload[field] = float("inf")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "finite"):
                validate_backtest_request(payload)

    def test_rejects_costs_above_limit(self):
        payload = valid_payload()
        payload["commission"] = 0.051
        with self.assertRaisesRegex(ValueError, "5%"):
            validate_backtest_request(payload)

    def test_rejects_invalid_fill_timing_and_strategy(self):
        payload = valid_payload()
        payload["fillTiming"] = "same_open"
        with self.assertRaisesRegex(ValueError, "fill timing"):
            validate_backtest_request(payload)
        payload = valid_payload()
        payload["strategy"] = {"type": "", "params": {}}
        with self.assertRaisesRegex(ValueError, "strategy ID"):
            validate_backtest_request(payload)

    def test_rejects_missing_symbols_and_invalid_payload(self):
        with self.assertRaisesRegex(ValueError, "object"):
            validate_backtest_request(None)
        payload = valid_payload()
        payload["symbols"] = []
        with self.assertRaisesRegex(ValueError, "symbols"):
            validate_backtest_request(payload)

    def test_accepts_supported_monte_carlo_controls(self):
        from streamlit_app.native_backtesting import validate_monte_carlo_request
        payload = valid_payload()
        payload.update({"mcMethod": "block_bootstrap", "mcSimulations": 2000,
                        "mcSeed": 42, "mcBlockSize": 20, "mcRuinLevel": 0.5})
        validate_monte_carlo_request(payload)

    def test_rejects_invalid_monte_carlo_method_and_bounds(self):
        from streamlit_app.native_backtesting import validate_monte_carlo_request
        for field, value in (("mcMethod", "guess"), ("mcSimulations", 99),
                             ("mcSimulations", 20001), ("mcSeed", True),
                             ("mcBlockSize", float("inf")), ("mcRuinLevel", 1.0)):
            payload = valid_payload()
            payload[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_monte_carlo_request(payload)

    def test_accepts_native_optimization_request(self):
        from streamlit_app.native_backtesting import validate_optimization_request
        payload = {
            "optimizeMethod": "random", "optimizeObjective": "sharpe",
            "maxIterations": 250, "seed": 17, "holdoutFraction": 0.2,
            "paramRanges": {"fastPeriod": {"min": 5, "max": 30, "step": 5}},
        }
        validate_optimization_request(payload)

    def test_accepts_native_optimized_walk_forward_request(self):
        from streamlit_app.native_backtesting import validate_native_walk_forward_request
        payload = {
            "optimizeMethod": "grid", "optimizeObjective": "sharpe",
            "maxIterations": 100, "seed": 7, "holdoutFraction": 0,
            "paramRanges": {"fastPeriod": {"min": 5, "max": 30, "step": 5}},
            "wfSplits": 5, "wfTrainRatio": 0.7, "wfMode": "rolling",
            "purgeBars": 5, "embargoBars": 10,
        }
        validate_native_walk_forward_request(payload)

    def test_rejects_invalid_native_walk_forward_controls(self):
        from streamlit_app.native_backtesting import validate_native_walk_forward_request
        base = {
            "optimizeMethod": "grid", "optimizeObjective": "sharpe",
            "maxIterations": 100, "seed": 7, "holdoutFraction": 0,
            "paramRanges": {"fastPeriod": {"min": 5, "max": 30, "step": 5}},
            "wfSplits": 5, "wfTrainRatio": 0.7, "wfMode": "rolling",
            "purgeBars": 0, "embargoBars": 0,
        }
        for field, value in (("wfSplits", 1), ("wfSplits", 21), ("wfTrainRatio", 0.4),
                             ("wfTrainRatio", float("nan")), ("wfMode", "random"),
                             ("purgeBars", -1), ("embargoBars", True)):
            payload = dict(base)
            payload[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_native_walk_forward_request(payload)

    def test_rejects_invalid_native_optimization_controls(self):
        from streamlit_app.native_backtesting import validate_optimization_request
        base = {
            "optimizeMethod": "grid", "optimizeObjective": "sharpe",
            "maxIterations": 100, "seed": 7, "holdoutFraction": 0.2,
            "paramRanges": {"fastPeriod": {"min": 5, "max": 30, "step": 5}},
        }
        cases = [
            {"optimizeMethod": "genetic"},
            {"optimizeObjective": "future_returns"},
            {"maxIterations": 0},
            {"seed": True},
            {"holdoutFraction": 0.9},
            {"paramRanges": {}},
            {"paramRanges": {"fastPeriod": {"min": 30, "max": 5, "step": 1}}},
            {"paramRanges": {"fastPeriod": {"min": 1, "max": 10, "step": 0}}},
            {"paramRanges": {"fastPeriod": {"min": 1, "max": float("inf"), "step": 1}}},
        ]
        for update in cases:
            payload = dict(base)
            payload.update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_optimization_request(payload)

    def test_rejects_unhashable_interval_and_fill_timing(self):
        payload = valid_payload()
        payload["interval"] = ["1d"]
        with self.assertRaisesRegex(ValueError, "interval"):
            validate_backtest_request(payload)
        payload = valid_payload()
        payload["fillTiming"] = ["next_open"]
        with self.assertRaisesRegex(ValueError, "fill timing"):
            validate_backtest_request(payload)


class WalkForwardConsistencyTests(unittest.TestCase):
    def test_summarizes_out_of_sample_consistency_without_fabricating_missing_metrics(self):
        from streamlit_app.native_backtesting import summarize_walk_forward_windows
        rows = [
            {"Window": 1, "Test return": 0.10, "Test CAGR": 0.20, "Test Sharpe": 1.2, "Test max drawdown": -0.08},
            {"Window": 2, "Test return": -0.04, "Test CAGR": -0.10, "Test Sharpe": -0.3, "Test max drawdown": -0.15},
            {"Window": 3, "Test return": 0.0, "Test CAGR": None, "Test Sharpe": None, "Test max drawdown": -0.02},
        ]
        table, summary = summarize_walk_forward_windows(rows)
        self.assertEqual(summary["windows"], 3)
        self.assertEqual(summary["positive_return_windows"], 1)
        self.assertEqual(summary["negative_return_windows"], 1)
        self.assertEqual(summary["flat_return_windows"], 1)
        self.assertAlmostEqual(summary["positive_window_rate"], 1 / 3)
        self.assertAlmostEqual(summary["median_test_return"], 0.0)
        self.assertAlmostEqual(summary["worst_quartile_mean_return"], -0.04)
        self.assertAlmostEqual(summary["test_return_iqr"], 0.07)
        self.assertAlmostEqual(summary["test_return_median_abs_deviation"], 0.04)
        self.assertEqual(summary["positive_sharpe_windows"], 1)
        self.assertAlmostEqual(summary["positive_sharpe_window_rate"], 0.5)
        self.assertAlmostEqual(summary["median_test_sharpe"], 0.45)
        self.assertAlmostEqual(summary["worst_test_drawdown"], -0.15)
        self.assertAlmostEqual(summary["median_test_drawdown"], -0.08)
        sharpe = table[table["Metric"] == "test_sharpe"].iloc[0]
        self.assertEqual(sharpe["Observations"], 2)
        self.assertAlmostEqual(sharpe["Worst"], -0.3)

    def test_rejects_empty_duplicate_and_non_numeric_walk_forward_rows(self):
        from streamlit_app.native_backtesting import summarize_walk_forward_windows
        with self.assertRaisesRegex(ValueError, "at least one"):
            summarize_walk_forward_windows([])
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize_walk_forward_windows([{"Window": 1}, {"Window": 1}])
        with self.assertRaisesRegex(ValueError, "non-numeric"):
            summarize_walk_forward_windows([
                {"Window": 1, "Test return": "positive"}
            ])


class WalkForwardWindowTests(unittest.TestCase):
    def test_builds_non_overlapping_chronological_test_windows(self):
        from datetime import date
        from streamlit_app.native_backtesting import build_walk_forward_windows

        windows = build_walk_forward_windows(
            date(2020, 1, 1), date(2022, 1, 1),
            train_days=180, test_days=60, step_days=60,
        )
        self.assertGreater(len(windows), 1)
        for train_start, train_end, test_start, test_end in windows:
            self.assertEqual(train_start < train_end, True)
            self.assertEqual(train_end, test_start)
            self.assertEqual(test_start < test_end, True)
        for previous, current in zip(windows, windows[1:]):
            self.assertEqual((current[0] - previous[0]).days, 60)

    def test_rejects_invalid_window_parameters(self):
        from datetime import date
        from streamlit_app.native_backtesting import build_walk_forward_windows

        cases = [
            {"train_days": 29, "test_days": 60, "step_days": 30},
            {"train_days": 180, "test_days": 4, "step_days": 30},
            {"train_days": 180, "test_days": 60, "step_days": 0},
            {"train_days": True, "test_days": 60, "step_days": 30},
            {"train_days": 180, "test_days": 60, "step_days": 30, "max_windows": 101},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_walk_forward_windows(date(2020, 1, 1), date(2022, 1, 1), **kwargs)

    def test_rejects_short_range_and_reversed_dates(self):
        from datetime import date
        from streamlit_app.native_backtesting import build_walk_forward_windows

        with self.assertRaisesRegex(ValueError, "too short"):
            build_walk_forward_windows(date(2020, 1, 1), date(2020, 2, 1), 180, 60, 30)
        with self.assertRaisesRegex(ValueError, "later"):
            build_walk_forward_windows(date(2021, 1, 1), date(2020, 1, 1), 180, 60, 30)


if __name__ == "__main__":
    unittest.main()
