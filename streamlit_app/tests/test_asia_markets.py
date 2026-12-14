import unittest
import numpy as np
import pandas as pd
from streamlit_app.asia_markets import summarize_market_history

class AsiaMarketDiagnosticsTests(unittest.TestCase):
    def test_return_volatility_drawdown_and_positive_rate(self):
        result = summarize_market_history(pd.Series([100.0, 110.0, 99.0, 108.9]))
        self.assertEqual(result["observations"], 4)
        self.assertAlmostEqual(result["period_return_pct"], 8.9)
        self.assertAlmostEqual(result["max_drawdown_pct"], -10.0)
        self.assertAlmostEqual(result["positive_day_rate_pct"], 2 / 3 * 100)
        self.assertGreater(result["annualized_volatility_pct"], 0)

    def test_filters_invalid_and_nonpositive_closes(self):
        result = summarize_market_history(pd.Series([100.0, np.nan, 0.0, -2.0, 105.0, np.inf]))
        self.assertEqual(result["observations"], 2)
        self.assertAlmostEqual(result["period_return_pct"], 5.0)

    def test_single_observation_has_no_invented_return_or_volatility(self):
        result = summarize_market_history(pd.Series([100.0]))
        self.assertEqual(result["observations"], 1)
        self.assertTrue(np.isnan(result["period_return_pct"]))
        self.assertTrue(np.isnan(result["annualized_volatility_pct"]))
        self.assertEqual(result["max_drawdown_pct"], 0.0)
        self.assertTrue(np.isnan(result["positive_day_rate_pct"]))

    def test_empty_series_is_stable(self):
        result = summarize_market_history(pd.Series(dtype=float))
        self.assertEqual(result["observations"], 0)
        self.assertTrue(np.isnan(result["max_drawdown_pct"]))

    def test_rejects_non_series_input(self):
        with self.assertRaises(TypeError):
            summarize_market_history([100, 101])

if __name__ == "__main__":
    unittest.main()
