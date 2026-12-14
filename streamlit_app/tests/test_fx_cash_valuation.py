import unittest
from datetime import date

import pandas as pd

from streamlit_app.fx_cash_valuation import value_fx_cash_balances


class FXCashValuationTests(unittest.TestCase):
    def setUp(self):
        self.account = {"base_currency": "IDR"}
        self.balances = [
            {"currency": "IDR", "quantity": 10_000_000, "base_cost": 10_000_000},
            {"currency": "USD", "quantity": 1000, "base_cost": 15_000_000},
            {"currency": "EUR", "quantity": 500, "base_cost": 8_000_000},
        ]
        self.rates = pd.DataFrame([
            {"Currency": "IDR", "Rate to Base": 1.0, "Valuation Date": "2026-12-15"},
            {"Currency": "USD", "Rate to Base": 16000.0, "Valuation Date": "2026-12-15"},
            {"Currency": "EUR", "Rate to Base": 17500.0, "Valuation Date": "2026-12-14"},
        ])

    def test_cash_valuation_and_unrealized_fx_bridge_reconcile(self):
        result = value_fx_cash_balances(
            self.account, self.balances, self.rates, date(2026, 12, 15)
        )
        self.assertAlmostEqual(result["base_cost"], 33_000_000)
        self.assertAlmostEqual(result["current_base_value"], 34_750_000)
        self.assertAlmostEqual(result["unrealized_fx_pnl"], 1_750_000)
        self.assertAlmostEqual(
            result["positions"]["Unrealized FX P&L"].sum(),
            result["unrealized_fx_pnl"],
        )

    def test_stale_rates_are_flagged_without_silent_rejection(self):
        result = value_fx_cash_balances(
            self.account, self.balances, self.rates, date(2026, 12, 15), max_age_days=0
        )
        self.assertEqual(result["stale_currency_count"], 1)
        self.assertEqual(
            result["positions"].loc[result["positions"]["Currency"] == "EUR", "FX Status"].iloc[0],
            "STALE",
        )

    def test_missing_and_invalid_rates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing FX rate"):
            value_fx_cash_balances(
                self.account, self.balances, self.rates[self.rates.Currency != "USD"],
                date(2026, 12, 15),
            )
        bad = self.rates.copy()
        bad.loc[bad.Currency == "USD", "Rate to Base"] = 0
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            value_fx_cash_balances(self.account, self.balances, bad, date(2026, 12, 15))
        bad_base = self.rates.copy()
        bad_base.loc[bad_base.Currency == "IDR", "Rate to Base"] = 2
        with self.assertRaisesRegex(ValueError, "equal 1"):
            value_fx_cash_balances(self.account, self.balances, bad_base, date(2026, 12, 15))

    def test_invalid_balances_and_future_rates_are_rejected(self):
        bad = [dict(row) for row in self.balances]
        bad[1]["quantity"] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            value_fx_cash_balances(self.account, bad, self.rates, date(2026, 12, 15))
        future = self.rates.copy()
        future.loc[future.Currency == "USD", "Valuation Date"] = "2026-12-16"
        with self.assertRaisesRegex(ValueError, "after"):
            value_fx_cash_balances(self.account, self.balances, future, date(2026, 12, 15))

    def test_boolean_values_and_bad_base_currency_are_rejected(self):
        bad = [dict(row) for row in self.balances]
        bad[0]["base_cost"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            value_fx_cash_balances(self.account, bad, self.rates, date(2026, 12, 15))
        with self.assertRaisesRegex(ValueError, "three-letter"):
            value_fx_cash_balances({"base_currency": "ID"}, self.balances, self.rates, date(2026, 12, 15))


if __name__ == "__main__":
    unittest.main()
