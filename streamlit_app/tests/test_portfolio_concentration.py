import unittest

import numpy as np
import pandas as pd

from streamlit_app.portfolio_concentration import calculate_concentration, normalize_holdings


class PortfolioConcentrationTests(unittest.TestCase):
    def setUp(self):
        self.holdings = pd.DataFrame({
            "Date": ["2026-01-01"] * 4 + ["2026-01-02"] * 4,
            "Symbol": ["AAA", "BBB", "CCC", "DDD"] * 2,
            "Market Value": [40, 30, 20, 10, 50, 25, 15, 10],
            "Sector": ["Tech", "Finance", "Tech", "Energy"] * 2,
            "Industry": ["Software", "Bank", "Hardware", "Oil"] * 2,
            "Issuer": ["A Corp", "B Corp", "C Corp", "D Corp"] * 2,
        })

    def test_latest_snapshot_and_concentration_metrics(self):
        result = calculate_concentration(self.holdings)
        self.assertEqual(result["holdings_count"], 4)
        self.assertAlmostEqual(result["total_market_value"], 100.0)
        self.assertAlmostEqual(result["hhi"], 3750.0)
        self.assertAlmostEqual(result["effective_holdings"], 1 / 0.375)
        self.assertAlmostEqual(result["top5_weight"], 1.0)
        self.assertAlmostEqual(float(result["sector"]["Weight"].sum()), 1.0)

    def test_rejects_duplicate_symbol_on_same_date(self):
        duplicate = pd.concat([self.holdings, self.holdings.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplikasi Symbol"):
            normalize_holdings(duplicate)

    def test_rejects_nonfinite_or_nonpositive_market_values(self):
        bad = self.holdings.copy()
        bad.loc[0, "Market Value"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_holdings(bad)
        bad.loc[0, "Market Value"] = 0
        with self.assertRaisesRegex(ValueError, "lebih besar dari nol"):
            normalize_holdings(bad)

    def test_optional_classifications_are_filled(self):
        bare = self.holdings[["Date", "Symbol", "Market Value"]]
        result = calculate_concentration(bare)
        self.assertEqual(result["sector"]["Sector"].iloc[0], "UNCLASSIFIED")


if __name__ == "__main__":
    unittest.main()
