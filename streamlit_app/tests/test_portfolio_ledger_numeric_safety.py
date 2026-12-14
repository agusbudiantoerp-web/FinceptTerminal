from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio_ledger import account_snapshot, create_account, post_cash_adjustment, post_fill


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

    def test_rejects_boolean_financial_inputs(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            create_account("BOOL", "Boolean Cash", True, path=self.db)
        for qty, price, fees in ((True, 100, 0), (1, False, 0), (1, 100, True)):
            with self.subTest(qty=qty, price=price, fees=fees), self.assertRaisesRegex(ValueError, "boolean"):
                self._post(qty=qty, price=price, fees=fees)
        with self.assertRaisesRegex(ValueError, "boolean"):
            post_cash_adjustment("TEST", "BOOL-CASH", True, "IDR", "Boolean", path=self.db)

    def test_rejects_nonfinite_fill_fields(self):
        for qty, price, fees in ((float("nan"), 100, 0), (1, float("inf"), 0), (1, 100, float("nan"))):
            with self.subTest(qty=qty, price=price, fees=fees), self.assertRaises(ValueError):
                self._post(qty=qty, price=price, fees=fees)

    def test_rejects_fill_notional_overflow(self):
        with self.assertRaisesRegex(ValueError, "notional"):
            self._post(qty=1e308, price=1e308)


    def test_cash_adjustment_supports_deposit_and_withdrawal(self):
        deposit = post_cash_adjustment("TEST", "DEP-1", 250_000, "IDR", "Deposit", path=self.db)
        withdrawal = post_cash_adjustment("TEST", "WDR-1", -100_000, "IDR", "Withdrawal", path=self.db)
        self.assertEqual(deposit["status"], "posted")
        self.assertEqual(withdrawal["status"], "posted")
        self.assertAlmostEqual(account_snapshot("test", path=self.db)["cash"], 1_150_000)

    def test_cash_adjustment_rejects_withdrawal_over_available_cash(self):
        with self.assertRaisesRegex(ValueError, "Cash debit ditolak"):
            post_cash_adjustment("TEST", "WDR-OVER", -1_000_001, "IDR", "Overdraw", path=self.db)
        self.assertAlmostEqual(account_snapshot("TEST", path=self.db)["cash"], 1_000_000)

    def test_cash_adjustment_duplicate_is_idempotent(self):
        first = post_cash_adjustment("TEST", "DIV-1", 10_000, "IDR", "Dividend", path=self.db)
        second = post_cash_adjustment("TEST", "DIV-1", 10_000, "IDR", "Dividend", path=self.db)
        self.assertEqual(first["status"], "posted")
        self.assertEqual(second["status"], "duplicate")

    def test_cash_adjustment_rejects_zero_and_nonfinite_amounts(self):
        for amount in (0, float("nan"), float("inf")):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                post_cash_adjustment("TEST", "BAD-AMOUNT", amount, "IDR", "Invalid", path=self.db)

    def test_valid_buy_fill_is_posted(self):
        result = self._post()
        self.assertEqual(result["status"], "posted")
        self.assertAlmostEqual(result["cash_delta"], -1000)

    def test_duplicate_fill_is_idempotent(self):
        first = self._post()
        second = self._post()
        self.assertEqual(first["status"], "posted")
        self.assertEqual(second["status"], "duplicate")

    def test_execution_ids_block_cumulative_snapshot_overlap(self):
        first = post_fill(
            "TEST", {"Side": "BUY", "Symbol": "AAA", "Order ID": "EMS-1", "Filled Quantity": 2},
            {"Fill Quantity": 2, "Fill Price": 100}, path=self.db,
            idempotency_key="EMS-1:first", execution_ids=["EX-1", "EX-2"],
        )
        self.assertEqual(first["status"], "posted")
        with self.assertRaisesRegex(ValueError, "overlaps previously posted"):
            post_fill(
                "TEST", {"Side": "BUY", "Symbol": "AAA", "Order ID": "EMS-1", "Filled Quantity": 3},
                {"Fill Quantity": 3, "Fill Price": 101}, path=self.db,
                idempotency_key="EMS-1:cumulative", execution_ids=["EX-1", "EX-2", "EX-3"],
            )
        self.assertAlmostEqual(account_snapshot("TEST", path=self.db)["positions"][0]["quantity"], 2)

    def test_execution_ids_are_idempotent_even_with_changed_report_fingerprint(self):
        first = post_fill(
            "TEST", {"Side": "BUY", "Symbol": "AAA", "Order ID": "EMS-2", "Filled Quantity": 1},
            {"Fill Quantity": 1, "Fill Price": 100}, path=self.db,
            idempotency_key="EMS-2:report-a", execution_ids=["BROKER-EXEC-77"],
        )
        second = post_fill(
            "TEST", {"Side": "BUY", "Symbol": "AAA", "Order ID": "EMS-2", "Filled Quantity": 1},
            {"Fill Quantity": 1, "Fill Price": 100}, path=self.db,
            idempotency_key="EMS-2:report-b", execution_ids=["BROKER-EXEC-77"],
        )
        self.assertEqual(first["status"], "posted")
        self.assertEqual(second["status"], "duplicate")
        self.assertAlmostEqual(account_snapshot("TEST", path=self.db)["positions"][0]["quantity"], 1)

    def test_execution_ids_reject_null_and_boolean_values(self):
        for values in ([None], [True], [False]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "non-null, non-boolean"):
                post_fill(
                    "TEST", {"Side": "BUY", "Symbol": "AAA", "Order ID": "EMS-4", "Filled Quantity": 1},
                    {"Fill Quantity": 1, "Fill Price": 100}, path=self.db,
                    idempotency_key="EMS-4:" + str(values), execution_ids=values,
                )

    def test_execution_ids_must_be_nonempty_and_unique(self):
        for values in ([], ["", "EX-1"], ["EX-1", "EX-1"]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                post_fill(
                    "TEST", {"Side": "BUY", "Symbol": "AAA", "Order ID": "EMS-3", "Filled Quantity": 1},
                    {"Fill Quantity": 1, "Fill Price": 100}, path=self.db,
                    idempotency_key="EMS-3:" + str(values), execution_ids=values,
                )

if __name__ == "__main__":
    unittest.main()
