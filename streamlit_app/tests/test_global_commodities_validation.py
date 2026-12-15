from __future__ import annotations

import io
import unittest

import numpy as np
import pandas as pd

from streamlit_app.global_commodities import (
    calculate_calendar_spread,
    futures_curve_metrics,
    parse_futures_chain,
    summarize_commodity_history,
    summarize_futures_curve_history,
)


class GlobalCommoditiesValidationTests(unittest.TestCase):
    def test_futures_chain_rejects_boolean_prices(self):
        raw = io.StringIO(
            "Date,Commodity,Contract,Expiry,Price\n"
            "2025-01-01,WTI,CLG25,2025-02-20,True\n"
        )
        with self.assertRaisesRegex(ValueError, "not booleans"):
            parse_futures_chain(raw)

    def test_futures_chain_rejects_duplicate_contract_observations(self):
        raw = io.StringIO(
            "Date,Commodity,Contract,Expiry,Price\n"
            "2025-01-01,WTI,CLG25,2025-02-20,70\n"
            "2025-01-01,WTI,CLG25,2025-02-20,71\n"
        )
        with self.assertRaisesRegex(ValueError, "duplicate Date/Commodity/Contract"):
            parse_futures_chain(raw)

    def test_calendar_spread_rejects_boolean_inputs(self):
        with self.assertRaisesRegex(ValueError, "finite positive"):
            calculate_calendar_spread(True, 76.0, 1000.0)

    def test_calendar_spread_rejects_nonfinite_inputs(self):
        with self.assertRaisesRegex(ValueError, "finite positive"):
            calculate_calendar_spread(75.0, np.inf, 1000.0)

    def test_calendar_spread_rejects_overflowed_contract_value(self):
        with self.assertRaisesRegex(ValueError, "non-finite result"):
            calculate_calendar_spread(1.0, 1e308, 1e308)

    def test_curve_metrics_rejects_non_dataframe_input(self):
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            futures_curve_metrics([])

    def test_curve_metrics_skips_nonfinite_annualized_slope(self):
        frame = pd.DataFrame({
            "Date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "Commodity": ["Extreme", "Extreme"],
            "Contract": ["FRONT", "BACK"],
            "Expiry": pd.to_datetime(["2025-01-02", "2025-01-03"]),
            "Price": [1e-300, 1e300],
        })
        with self.assertRaisesRegex(ValueError, "two different expiry"):
            futures_curve_metrics(frame)


    def test_history_summary_calculates_return_volatility_drawdown_and_positive_rate(self):
        history = pd.DataFrame({
            "Gold": [100.0, 110.0, 99.0, 108.9],
            "Silver": [20.0, 19.0, 20.9, 21.945],
        }, index=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"]))
        result = summarize_commodity_history(history).set_index("Commodity")
        self.assertAlmostEqual(result.loc["Gold", "Period Return (%)"], 8.9, places=6)
        self.assertAlmostEqual(result.loc["Gold", "Maximum Drawdown (%)"], -10.0, places=6)
        self.assertAlmostEqual(result.loc["Gold", "Positive Sessions (%)"], 200 / 3, places=6)
        self.assertGreater(result.loc["Gold", "Annualized Volatility (%)"], 0)
        self.assertEqual(result.loc["Gold", "Observations"], 4)

    def test_history_summary_filters_invalid_prices_and_handles_single_observation(self):
        history = pd.DataFrame({"Copper": [100.0, np.nan, -1.0, np.inf]}, index=pd.date_range("2025-01-01", periods=4))
        result = summarize_commodity_history(history).iloc[0]
        self.assertEqual(result["Observations"], 1)
        self.assertTrue(np.isnan(result["Period Return (%)"]))
        self.assertTrue(np.isnan(result["Annualized Volatility (%)"]))

    def test_history_summary_validates_frame_columns_dates_and_annualization(self):
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            summarize_commodity_history([])
        duplicate = pd.DataFrame([[1.0, 2.0]], columns=["Gold", "Gold"])
        with self.assertRaisesRegex(ValueError, "columns must be unique"):
            summarize_commodity_history(duplicate)
        with self.assertRaisesRegex(ValueError, "Annualization"):
            summarize_commodity_history(pd.DataFrame({"Gold": [1.0]}), True)
        invalid_dates = pd.DataFrame({"Gold": [1.0]}, index=["not-a-date"])
        with self.assertRaisesRegex(ValueError, "valid dates"):
            summarize_commodity_history(invalid_dates)

    def test_history_summary_rejects_boolean_prices_and_duplicate_dates(self):
        history = pd.DataFrame({"Gold": pd.array([100.0, True], dtype=object)}, index=pd.date_range("2025-01-01", periods=2))
        with self.assertRaisesRegex(ValueError, "booleans"):
            summarize_commodity_history(history)
        duplicate_dates = pd.DataFrame({"Gold": [100.0, 101.0]}, index=pd.to_datetime(["2025-01-01", "2025-01-01"]))
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            summarize_commodity_history(duplicate_dates)


    def test_curve_history_tracks_structure_transitions_by_commodity(self):
        frame = pd.DataFrame({
            "Date": pd.to_datetime(["2025-01-01"] * 2 + ["2025-01-02"] * 2),
            "Commodity": ["WTI"] * 4,
            "Contract": ["FRONT", "BACK", "FRONT", "BACK"],
            "Expiry": pd.to_datetime(["2025-02-01", "2025-04-01", "2025-02-01", "2025-04-01"]),
            "Price": [70.0, 72.0, 73.0, 71.0],
        })
        result = summarize_futures_curve_history(frame)
        self.assertEqual(result["Structure"].tolist(), ["Contango", "Backwardation"])
        self.assertAlmostEqual(result.loc[0, "Annualized Roll Yield Proxy (%)"],
                               -result.loc[0, "Annualized Curve Slope (%)"], places=10)
        self.assertAlmostEqual(result.loc[1, "Monthly Roll Yield Proxy (%)"],
                               -result.loc[1, "Annualized Curve Slope (%)"] * 30.4375 / 365.0, places=10)
        self.assertAlmostEqual(result.loc[0, "Curve Carry per Front Unit"], -2.0, places=10)
        self.assertTrue(pd.isna(result["Prior Structure"].iloc[0]))
        self.assertFalse(bool(result["Structure Transition"].iloc[0]))
        self.assertTrue(bool(result["Structure Transition"].iloc[1]))
        self.assertEqual(int(result["Structure Transition"].sum()), 1)

    def test_curve_history_rejects_duplicate_contract_keys_and_invalid_prices(self):
        frame = pd.DataFrame({
            "Date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "Commodity": ["WTI", "WTI"], "Contract": ["FRONT", "FRONT"],
            "Expiry": pd.to_datetime(["2025-02-01", "2025-02-01"]),
            "Price": [70.0, 71.0],
        })
        with self.assertRaisesRegex(ValueError, "duplicate Date/Commodity/Contract"):
            summarize_futures_curve_history(frame)
        frame = frame.iloc[:1].copy()
        frame["Price"] = [np.inf]
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            summarize_futures_curve_history(frame)

    def test_curve_history_requires_valid_dates_and_dataframe(self):
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            summarize_futures_curve_history([])
        frame = pd.DataFrame({
            "Date": ["bad"], "Commodity": ["WTI"], "Contract": ["FRONT"],
            "Expiry": ["2025-02-01"], "Price": [70.0],
        })
        with self.assertRaisesRegex(ValueError, "valid"):
            summarize_futures_curve_history(frame)



if __name__ == "__main__":
    unittest.main()
