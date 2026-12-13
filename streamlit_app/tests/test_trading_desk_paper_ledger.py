import os
import tempfile
import unittest
from unittest.mock import patch

from trading_desk import clear_paper_orders, get_paper_orders, save_paper_order, _paper_submit


class PersistentPaperLedgerTests(unittest.TestCase):
    def test_order_survives_independent_reads_and_has_stable_id(self):
        with tempfile.TemporaryDirectory() as directory:
            db = os.path.join(directory, "paper.sqlite3")
            with patch.dict(os.environ, {"ULIL_PAPER_TRADING_DB": db}):
                saved = save_paper_order({
                    "Timestamp UTC": "2026-12-13 10:00:00",
                    "Asset class": "Equity",
                    "Symbol": "BBCA.JK",
                    "Side": "BUY",
                    "Quantity": 10,
                    "Status": "PAPER FILLED",
                    "Execution": "SIMULATED ONLY",
                })
                first = get_paper_orders()
                second = get_paper_orders()
                self.assertEqual(len(first), 1)
                self.assertEqual(len(second), 1)
                self.assertEqual(first.iloc[0]["Order ID"], saved["Order ID"])
                self.assertEqual(second.iloc[0]["Symbol"], "BBCA.JK")

    def test_clear_removes_persisted_orders(self):
        with tempfile.TemporaryDirectory() as directory:
            db = os.path.join(directory, "paper.sqlite3")
            with patch.dict(os.environ, {"ULIL_PAPER_TRADING_DB": db}):
                save_paper_order({"Timestamp UTC": "2026-12-13", "Symbol": "BTCUSDT"})
                self.assertEqual(clear_paper_orders(), 1)
                self.assertTrue(get_paper_orders().empty)

    def test_rejects_non_json_numeric_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            db = os.path.join(directory, "paper.sqlite3")
            with patch.dict(os.environ, {"ULIL_PAPER_TRADING_DB": db}):
                with self.assertRaises(ValueError):
                    save_paper_order({"Timestamp UTC": "2026-12-13", "price": float("nan")})


if __name__ == "__main__":
    unittest.main()
