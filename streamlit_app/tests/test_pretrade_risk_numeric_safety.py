from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pretrade_risk import evaluate_pretrade, validate_holdings, validate_orders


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


    def test_holdings_reject_boolean_numeric_fields_and_null_symbol(self):
        bad = pd.DataFrame([{"Symbol": "AAA", "Quantity": True, "Market Price": 100}])
        with self.assertRaisesRegex(ValueError, "boolean"):
            validate_holdings(bad)
        missing = pd.DataFrame([{"Symbol": None, "Quantity": 1, "Market Price": 100}])
        with self.assertRaisesRegex(ValueError, "Symbol"):
            validate_holdings(missing)

    def test_orders_reject_duplicate_columns_and_boolean_adv(self):
        duplicate = pd.DataFrame([[ "AAA", "BUY", 1, 100, 1000, "AAA" ]],
            columns=["Symbol", "Side", "Quantity", "Reference Price", "ADV", "Symbol"])
        with self.assertRaisesRegex(ValueError, "unique columns"):
            validate_orders(duplicate)
        bad_adv = pd.DataFrame([{"Symbol": "AAA", "Side": "BUY", "Quantity": 1,
                                 "Reference Price": 100, "ADV": True}])
        with self.assertRaisesRegex(ValueError, "ADV"):
            validate_orders(bad_adv)

    def test_pretrade_rejects_boolean_policy_limits(self):
        with self.assertRaisesRegex(ValueError, "not boolean"):
            evaluate_pretrade(self.holdings, self.orders, **{**self.limits, "cash_available": True})


if __name__ == "__main__":
    unittest.main()
