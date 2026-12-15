from __future__ import annotations

import unittest

import pandas as pd

from streamlit_app.settlement_custody import (
    reconcile_custody_positions,
    reconcile_settlements,
)


class SettlementCustodyValidationTests(unittest.TestCase):
    def trade_frames(self):
        internal = pd.DataFrame([{
            "Trade Ref": "T-1", "Account": "A1", "Settle Date": "2026-12-15",
            "Symbol": "BBCA.JK", "Side": "BUY", "Quantity": 100,
            "Price": 1000, "Currency": "IDR", "Net Amount": 100000,
        }])
        custodian = internal.copy()
        custodian["Settlement Status"] = "SETTLED"
        return internal, custodian

    def test_matched_settlement_is_recognized(self):
        internal, custodian = self.trade_frames()
        result = reconcile_settlements(internal, custodian)
        self.assertEqual(result.iloc[0]["Reconciliation Status"], "MATCHED_SETTLED")

    def test_trade_reconciliation_rejects_blank_identity_and_invalid_side(self):
        internal, custodian = self.trade_frames()
        internal.loc[0, "Trade Ref"] = " "
        with self.assertRaisesRegex(ValueError, "identitas"):
            reconcile_settlements(internal, custodian)
        internal, custodian = self.trade_frames()
        custodian.loc[0, "Side"] = "HOLD"
        with self.assertRaisesRegex(ValueError, "BUY atau SELL"):
            reconcile_settlements(internal, custodian)

    def test_trade_reconciliation_rejects_nonpositive_amount_fields(self):
        internal, custodian = self.trade_frames()
        internal.loc[0, "Quantity"] = -1
        with self.assertRaisesRegex(ValueError, "Quantity harus positif"):
            reconcile_settlements(internal, custodian)
        internal, custodian = self.trade_frames()
        custodian.loc[0, "Net Amount"] = -1
        with self.assertRaisesRegex(ValueError, "Net Amount tidak boleh negatif"):
            reconcile_settlements(internal, custodian)

    def test_trade_reconciliation_rejects_infinite_tolerance(self):
        internal, custodian = self.trade_frames()
        with self.assertRaisesRegex(ValueError, "finite"):
            reconcile_settlements(internal, custodian, amount_tolerance=float("inf"))

    def test_position_reconciliation_rejects_overflowed_aggregation(self):
        base = pd.DataFrame([
            {"Account": "A1", "Custodian": "C1", "Symbol": "AAA",
             "Currency": "USD", "Quantity": 1e308, "Market Value": 1e308},
            {"Account": "A1", "Custodian": "C1", "Symbol": "AAA",
             "Currency": "USD", "Quantity": 1e308, "Market Value": 1e308},
        ])
        statement = pd.DataFrame([{
            "Account": "A1", "Custodian": "C1", "Symbol": "AAA",
            "Currency": "USD", "Quantity": 1, "Market Value": 1,
        }])
        with self.assertRaisesRegex(ValueError, "overflowed"):
            reconcile_custody_positions(base, statement)

    def test_position_reconciliation_rejects_negative_positions(self):
        internal = pd.DataFrame([{
            "Account": "A1", "Custodian": "C1", "Symbol": "AAA",
            "Currency": "USD", "Quantity": -1, "Market Value": 10,
        }])
        with self.assertRaisesRegex(ValueError, "Quantity harus positif"):
            reconcile_custody_positions(internal, internal.copy())


    def test_price_tolerance_is_configurable_in_basis_points(self):
        internal, custodian = self.trade_frames()
        custodian.loc[0, "Price"] = 1000.001
        result = reconcile_settlements(internal, custodian, price_tolerance_bps=0.02)
        self.assertEqual(result.iloc[0]["Reconciliation Status"], "MATCHED_SETTLED")
        self.assertAlmostEqual(result.iloc[0]["Price Difference (bps)"], 0.01, places=6)
        result = reconcile_settlements(internal, custodian, price_tolerance_bps=0.005)
        self.assertEqual(result.iloc[0]["Reconciliation Status"], "BREAK")
        self.assertIn("Price", result.iloc[0]["Exception"])

    def test_price_tolerance_rejects_negative_and_nonfinite_values(self):
        internal, custodian = self.trade_frames()
        for tolerance in [-0.01, float("inf"), float("nan"), True]:
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    reconcile_settlements(internal, custodian, price_tolerance_bps=tolerance)


if __name__ == "__main__":
    unittest.main()
