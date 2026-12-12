from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pretrade_risk import evaluate_pretrade, validate_holdings


class PretradeRiskNumericSafetyTests(unittest.TestCase):
    def setUp(self):
        self.holdings = pd.DataFrame([{"Symbol": "BBCA.JK", "Quantity": 100, "Market Price": 1000}])
        self.orders = pd.DataFrame([{"Symbol": "BBCA.JK", "Side": "BUY", "Quantity": 10, "Reference Price": 1000, "ADV": 10000}])
        self.limits = dict(cash_available=1_000_000, max_order_notional=500_000,
                           max_gross_exposure=2_000_000, max_symbol_concentration_pct=90)

    def test_positive_position_requires_positive_market_price(self):
        bad = pd.DataFrame([{"Symbol": "AAA", "Quantity": 1, "Market Price": 0}])
        with self.assertRaisesRegex(ValueError, "Market Price"):
            validate_holdings(bad)

    def test_holdings_market_value_overflow_is_rejected(self):
        bad = pd.DataFrame([{"Symbol": "AAA", "Quantity": 1e308, "Market Price": 1e308}])
        with self.assertRaisesRegex(ValueError, "market value|Market value"):
            validate_holdings(bad)

    def test_order_notional_overflow_is_rejected(self):
        bad_orders = pd.DataFrame([{"Symbol": "AAA", "Side": "BUY", "Quantity": 1e308,
                                    "Reference Price": 1e308, "ADV": 1e308}])
        with self.assertRaisesRegex(ValueError, "notional"):
            evaluate_pretrade(pd.DataFrame(columns=["Symbol", "Quantity", "Market Price"]),
                              bad_orders, **self.limits)

    def test_valid_order_still_produces_policy_decision(self):
        result, summary = evaluate_pretrade(self.holdings, self.orders, **self.limits)
        self.assertEqual(len(result), 1)
        self.assertIn(result.iloc[0]["Decision"], {"APPROVE", "WARNING", "REJECT"})
        self.assertEqual(summary["Orders Reviewed"], 1)


if __name__ == "__main__":
    unittest.main()
