from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from streamlit_app.fx_currency_intelligence import _metrics


class FXCurrencyIntelligenceTests(unittest.TestCase):
    def test_metrics_reject_duplicate_pair_columns(self):
        frame = pd.DataFrame([[1.0, 2.0], [1.1, 2.1]], columns=["USD/IDR", "USD/IDR"])
        with self.assertRaisesRegex(ValueError, "duplicate pair columns"):
            _metrics(frame)

    def test_metrics_reject_duplicate_dates(self):
        frame = pd.DataFrame(
            {"USD/IDR": [15000.0, 15100.0]},
            index=pd.to_datetime(["2025-01-01", "2025-01-01"]),
        )
        with self.assertRaisesRegex(ValueError, "duplicate observation dates"):
            _metrics(frame)

    def test_metrics_reject_boolean_observations(self):
        frame = pd.DataFrame({"USD/IDR": [15000.0, True]})
        with self.assertRaisesRegex(ValueError, "boolean observations"):
            _metrics(frame)

    def test_metrics_omit_nonpositive_and_nonfinite_prices(self):
        frame = pd.DataFrame({
            "USD/IDR": [15000.0, 15100.0, 0.0, np.inf, -np.inf],
            "USD/JPY": [150.0, 151.0, 152.0, 153.0, 154.0],
        })
        result = _metrics(frame)
        self.assertEqual(set(result["Ticker"]), {"USD/IDR", "USD/JPY"})
        self.assertTrue(np.isfinite(result["Last"]).all())
        self.assertTrue(np.isfinite(result["Period return (%)"]).all())

    def test_metrics_skip_series_with_insufficient_valid_prices(self):
        frame = pd.DataFrame({"USD/IDR": [15000.0, np.nan, 0.0]})
        self.assertTrue(_metrics(frame).empty)

    def test_metrics_reject_non_dataframe_input(self):
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            _metrics([15000.0, 15100.0])


if __name__ == "__main__":
    unittest.main()
