from __future__ import annotations

import io
import unittest

import numpy as np
import pandas as pd

from streamlit_app.global_commodities import (
    calculate_calendar_spread,
    futures_curve_metrics,
    parse_futures_chain,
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


if __name__ == "__main__":
    unittest.main()
