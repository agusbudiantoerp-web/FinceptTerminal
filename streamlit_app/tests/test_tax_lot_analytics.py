from __future__ import annotations

import unittest

import pandas as pd

from streamlit_app.tax_lot_analytics import calculate_tax_lots


class TaxLotAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.transactions = pd.DataFrame([
            {"timestamp_utc": "2026-01-01T00:00:00Z", "symbol": "AAA", "side": "BUY",
             "quantity": 10, "price": 100, "fees": 10, "transaction_id": 1},
            {"timestamp_utc": "2026-01-02T00:00:00Z", "symbol": "AAA", "side": "BUY",
             "quantity": 5, "price": 120, "fees": 5, "transaction_id": 2},
            {"timestamp_utc": "2026-02-01T00:00:00Z", "symbol": "AAA", "side": "SELL",
             "quantity": 12, "price": 150, "fees": 12, "transaction_id": 3},
        ])

    def test_fifo_matches_oldest_lots_and_allocates_fees(self):
        realized, open_lots = calculate_tax_lots(self.transactions, "FIFO")
        self.assertEqual(len(realized), 2)
        self.assertAlmostEqual(realized["Quantity"].sum(), 12)
        self.assertAlmostEqual(realized.iloc[0]["Cost Basis"], 1010)
        self.assertAlmostEqual(realized.iloc[0]["Allocated Sell Fees"], 10)
        self.assertAlmostEqual(open_lots["Remaining Quantity"].sum(), 3)

    def test_hifo_selects_highest_basis_first(self):
        realized, _ = calculate_tax_lots(self.transactions, "HIFO")
        self.assertEqual(float(realized.iloc[0]["Buy Price"]), 120)

    def test_rejects_boolean_or_nonfinite_numeric_inputs(self):
        bad = self.transactions.copy()
        bad["quantity"] = bad["quantity"].astype(object)
        bad.loc[0, "quantity"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_tax_lots(bad)
        bad = self.transactions.copy()
        bad["price"] = bad["price"].astype(object)
        bad.loc[0, "price"] = float("inf")
        with self.assertRaisesRegex(ValueError, "tidak valid"):
            calculate_tax_lots(bad)

    def test_rejects_duplicate_columns_and_transaction_ids(self):
        duplicate_columns = pd.DataFrame(
            [["2026-01-01", "AAA", "BUY", 1, 10, 0, 1, 2]],
            columns=["timestamp_utc", "symbol", "side", "quantity", "price",
                     "fees", "transaction_id", "transaction_id"]
        )
        with self.assertRaisesRegex(ValueError, "duplikat"):
            calculate_tax_lots(duplicate_columns)
        bad = self.transactions.copy()
        bad.loc[1, "transaction_id"] = 1
        with self.assertRaisesRegex(ValueError, "unik"):
            calculate_tax_lots(bad)

    def test_rejects_disposal_exceeding_open_lots(self):
        bad = self.transactions.copy()
        bad.loc[2, "quantity"] = 100
        with self.assertRaisesRegex(ValueError, "melebihi lot tersedia"):
            calculate_tax_lots(bad)

    def test_rejects_cost_basis_overflow(self):
        bad = pd.DataFrame([
            {"timestamp_utc": "2026-01-01", "symbol": "AAA", "side": "BUY",
             "quantity": 1e308, "price": 1e308, "fees": 0}
        ])
        with self.assertRaisesRegex(ValueError, "overflowed"):
            calculate_tax_lots(bad)


if __name__ == "__main__":
    unittest.main()
