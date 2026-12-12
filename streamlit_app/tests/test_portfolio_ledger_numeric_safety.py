from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio_ledger import create_account, post_fill


class PortfolioLedgerNumericSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "portfolio.sqlite3"
        create_account("TEST", "Test Account", 1_000_000, path=self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def _post(self, qty=10, price=100, fees=0, side="BUY", order_id="O-1", cumulative=10):
        order = {"Side": side, "Symbol": "AAA", "Order ID": order_id, "Filled Quantity": cumulative}
        event = {"Fill Quantity": qty, "Fill Price": price}
        return post_fill("TEST", order, event, fees=fees, path=self.db)

    def test_rejects_nonfinite_initial_cash(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                create_account("BAD", "Bad", value, path=self.db)

    def test_rejects_nonfinite_fill_fields(self):
        for qty, price, fees in ((float("nan"), 100, 0), (1, float("inf"), 0), (1, 100, float("nan"))):
            with self.subTest(qty=qty, price=price, fees=fees), self.assertRaises(ValueError):
                self._post(qty=qty, price=price, fees=fees)

    def test_rejects_fill_notional_overflow(self):
        with self.assertRaisesRegex(ValueError, "notional"):
            self._post(qty=1e308, price=1e308)

    def test_valid_buy_fill_is_posted(self):
        result = self._post()
        self.assertEqual(result["status"], "posted")
        self.assertAlmostEqual(result["cash_delta"], -1000)

    def test_duplicate_fill_is_idempotent(self):
        first = self._post()
        second = self._post()
        self.assertEqual(first["status"], "posted")
        self.assertEqual(second["status"], "duplicate")


if __name__ == "__main__":
    unittest.main()
