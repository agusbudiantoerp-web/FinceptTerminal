import unittest
import pandas as pd

from intercompany_netting_optimization import optimize_intercompany_netting


AS_OF = "2026-12-16"


def agreements(**overrides):
    row = {
        "Agreement Reference": "ICN-1", "Netting Set ID": "NET-1",
        "Entity A": "ALPHA", "Entity B": "BETA", "Currency": "USD",
        "Effective From": "2026-01-01", "Effective To": "2027-12-31",
        "Enforceable": "YES", "Legal Approval": "YES", "Tax Approval": "YES", "Status": "ACTIVE",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def obligations(rows=None):
    base = {
        "Obligation ID": "O-1", "Debtor Entity": "ALPHA", "Creditor Entity": "BETA",
        "Currency": "USD", "Netting Set ID": "NET-1", "Agreement Reference": "ICN-1",
        "Due Date": AS_OF, "Amount": 100.0, "Status": "OPEN",
    }
    return pd.DataFrame([{**base, **r} for r in (rows or [{}])])


class IntercompanyNettingTests(unittest.TestCase):
    def test_bilateral_netting_generates_single_payer_and_receiver(self):
        data = obligations([
            {"Obligation ID": "O-1", "Amount": 100.0},
            {"Obligation ID": "O-2", "Debtor Entity": "BETA", "Creditor Entity": "ALPHA", "Amount": 35.0},
        ])
        result = optimize_intercompany_netting(data, agreements(), AS_OF)
        proposal = result["netting_proposals"].iloc[0]
        self.assertEqual(proposal["Settlement Payer"], "ALPHA")
        self.assertEqual(proposal["Settlement Receiver"], "BETA")
        self.assertEqual(proposal["Net Amount"], 65.0)
        self.assertEqual(proposal["Proposal Status"], "PROPOSAL_ONLY")

    def test_different_currency_or_netting_set_never_cross_nets(self):
        data = obligations([
            {"Obligation ID": "O-1", "Amount": 100.0},
            {"Obligation ID": "O-2", "Currency": "EUR", "Amount": 100.0},
        ])
        result = optimize_intercompany_netting(data, agreements(), AS_OF)
        self.assertEqual(len(result["netting_proposals"]), 1)
        self.assertIn("AGREEMENT_CURRENCY_MISMATCH", set(result["exceptions"]["Reason"]))

    def test_agreement_approval_gate_blocks_obligations(self):
        result = optimize_intercompany_netting(obligations(), agreements(**{"Tax Approval": "NO"}), AS_OF)
        self.assertTrue(result["netting_proposals"].empty)
        self.assertIn("AGREEMENT_APPROVAL_GATE_FAILED", set(result["exceptions"]["Reason"]))

    def test_future_due_obligation_is_not_in_current_settlement(self):
        data = obligations([{"Due Date": "2026-12-20"}])
        result = optimize_intercompany_netting(data, agreements(), AS_OF)
        self.assertTrue(result["netting_proposals"].empty)
        self.assertIn("NOT_YET_DUE", set(result["exceptions"]["Reason"]))

    def test_invalid_entity_pair_and_negative_amount_are_exceptions(self):
        data = obligations([
            {"Obligation ID": "O-1", "Debtor Entity": "ALPHA", "Creditor Entity": "ALPHA"},
            {"Obligation ID": "O-2", "Amount": -1.0},
        ])
        result = optimize_intercompany_netting(data, agreements(), AS_OF)
        reasons = set(result["exceptions"]["Reason"])
        self.assertIn("INVALID_ENTITY_PAIR", reasons)
        self.assertIn("INVALID_AMOUNT", reasons)

    def test_blank_due_date_is_reported_as_invalid_not_counted(self):
        result = optimize_intercompany_netting(obligations([{"Due Date": ""}]), agreements(), AS_OF)
        self.assertTrue(result["netting_proposals"].empty)
        self.assertIn("INVALID_DUE_DATE", set(result["exceptions"]["Reason"]))

    def test_missing_agreement_is_reported_without_crashing(self):
        data = obligations([{"Agreement Reference": "MISSING"}])
        result = optimize_intercompany_netting(data, agreements(), AS_OF)
        self.assertTrue(result["netting_proposals"].empty)
        self.assertIn("AGREEMENT_NOT_FOUND", set(result["exceptions"]["Reason"]))

    def test_duplicate_obligation_ids_are_excluded_from_netting(self):
        result = optimize_intercompany_netting(obligations([{"Obligation ID": "O-1"}, {"Obligation ID": "O-1"}]), agreements(), AS_OF)
        self.assertTrue(result["netting_proposals"].empty)
        self.assertEqual((result["exceptions"]["Reason"] == "DUPLICATE_OBLIGATION_ID").sum(), 2)

    def test_non_open_obligation_is_excluded(self):
        result = optimize_intercompany_netting(obligations([{"Status": "SETTLED"}]), agreements(), AS_OF)
        self.assertTrue(result["netting_proposals"].empty)
        self.assertIn("OBLIGATION_NOT_OPEN", set(result["exceptions"]["Reason"]))


if __name__ == "__main__":
    unittest.main()
