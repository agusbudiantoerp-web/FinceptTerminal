from __future__ import annotations

import unittest

import pandas as pd

from streamlit_app.trade_reconciliation import normalize_trades, reconcile_trades


class TradeReconciliationNumericSafetyTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([{
            "Order ID": "O-1", "Symbol": "BBCA.JK", "Side": "BUY",
            "Quantity": 10.0, "Price": 100.0,
        }])

    def test_rejects_nonfinite_quantity_and_price(self):
        frame = self.frame()
        frame.loc[0, "Quantity"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_trades(frame, "Broker")
        frame = self.frame()
        frame.loc[0, "Price"] = float("nan")
        with self.assertRaisesRegex(ValueError, "kosong atau numerik tidak valid|finite"):
            normalize_trades(frame, "Broker")

    def test_rejects_notional_overflow(self):
        frame = self.frame()
        frame.loc[0, "Quantity"] = 1e308
        frame.loc[0, "Price"] = 1e308
        with self.assertRaisesRegex(ValueError, "notional overflow"):
            normalize_trades(frame, "Broker")

    def test_rejects_nonfinite_tolerances(self):
        frame = self.frame()
        with self.assertRaisesRegex(ValueError, "finite"):
            reconcile_trades(frame, frame, price_tolerance_bps=float("nan"))

    def test_identical_valid_trades_match(self):
        frame = self.frame()
        result = reconcile_trades(frame, frame.copy())
        self.assertEqual(result.iloc[0]["Status"], "MATCHED")
        self.assertEqual(result.iloc[0]["Qty Difference"], 0.0)


if __name__ == "__main__":
    unittest.main()
