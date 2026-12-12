import unittest

import pandas as pd

from streamlit_app.credit_portfolio_intelligence import (
    analyze_credit_portfolio,
    validate_credit_exposures,
)


class CreditPortfolioNumericSafetyTests(unittest.TestCase):
    def test_rejects_derived_exposure_overflow(self):
        frame = pd.DataFrame([{
            "obligor_id": "A", "sector": "Tech", "rating": "A",
            "ead": 1e308, "pd": 0.5, "lgd": 0.5,
            "spread_bps": 100.0, "spread_duration": 1e308,
        }])
        with self.assertRaisesRegex(ValueError, "Derived credit exposure metrics overflowed"):
            validate_credit_exposures(frame)

    def test_rejects_portfolio_total_ead_overflow(self):
        frame = pd.DataFrame([
            {"obligor_id": "A", "sector": "Tech", "rating": "A",
             "ead": 1e308, "pd": 0.0, "lgd": 0.0,
             "spread_bps": 0.0, "spread_duration": 0.0},
            {"obligor_id": "B", "sector": "Energy", "rating": "BBB",
             "ead": 1e308, "pd": 0.0, "lgd": 0.0,
             "spread_bps": 0.0, "spread_duration": 0.0},
        ])
        with self.assertRaisesRegex(ValueError, "Credit portfolio totals exceed"):
            analyze_credit_portfolio(frame, simulations=1000)


if __name__ == "__main__":
    unittest.main()
