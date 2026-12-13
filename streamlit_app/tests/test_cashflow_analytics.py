from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from cashflow_analytics import ledger_external_flows, modified_dietz, prepare_external_flows, xirr


class PortfolioCashFlowAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.flows = pd.DataFrame({
            "Date": ["2025-01-01", "2025-07-01", "2025-10-01"],
            "External Flow": [25_000.0, 10_000.0, -5_000.0],
        })


    def test_ledger_bridge_uses_only_explicit_external_cash_adjustments(self):
        snapshot = {"transactions": [
            {"side": "BUY", "cash_delta": -500.0, "timestamp_utc": "2025-01-02"},
            {"side": "DIVIDEND", "cash_delta": 20.0, "timestamp_utc": "2025-02-02"},
            {"side": "CASH_ADJUSTMENT", "cash_delta": 100.0, "timestamp_utc": "2025-03-02"},
            {"side": "CASH_ADJUSTMENT", "cash_delta": -25.0, "timestamp_utc": "2025-04-02"},
        ]}
        flows = ledger_external_flows(snapshot)
        self.assertEqual(flows["External Flow"].tolist(), [100.0, -25.0])
        self.assertEqual(len(flows), 2)


    def test_ledger_bridge_includes_positive_deposits_and_negative_withdrawals_only(self):
        snapshot = {"transactions": [
            {"side": "BUY", "cash_delta": -500.0, "timestamp_utc": "2025-01-02"},
            {"side": "DIVIDEND", "cash_delta": 20.0, "timestamp_utc": "2025-02-02"},
            {"side": "CASH_ADJUSTMENT", "cash_delta": 100.0, "timestamp_utc": "2025-03-02"},
            {"side": "CASH_ADJUSTMENT", "cash_delta": -25.0, "timestamp_utc": "2025-04-02"},
        ]}
        flows = ledger_external_flows(snapshot)
        self.assertEqual(flows["External Flow"].tolist(), [100.0, -25.0])

    def test_ledger_bridge_rejects_missing_external_flows_and_bad_snapshot(self):
        with self.assertRaisesRegex(ValueError, "snapshot"):
            ledger_external_flows({})
        with self.assertRaisesRegex(ValueError, "belum memiliki"):
            ledger_external_flows({"transactions": [
                {"side": "DIVIDEND", "cash_delta": 10.0, "timestamp_utc": "2025-01-01"}
            ]})

    def test_prepare_external_flows_sorts_and_aggregates_same_day(self):
        raw = pd.DataFrame({
            "Date": ["2025-02-01", "2025-01-01", "2025-01-01"],
            "External Flow": [3.0, 2.0, 4.0],
        })
        prepared = prepare_external_flows(raw)
        self.assertEqual(len(prepared), 2)
        self.assertEqual(prepared.iloc[0]["External Flow"], 6.0)
        self.assertLess(prepared.iloc[0]["Date"], prepared.iloc[1]["Date"])

    def test_prepare_rejects_boolean_nonfinite_and_duplicate_columns(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            prepare_external_flows(pd.DataFrame({"Date": ["2025-01-01"], "External Flow": [True]}))
        with self.assertRaisesRegex(ValueError, "finite"):
            prepare_external_flows(pd.DataFrame({"Date": ["2025-01-01"], "External Flow": [np.inf]}))
        duplicated = pd.DataFrame([["2025-01-01", 1.0]], columns=["Date", "Date"])
        with self.assertRaisesRegex(ValueError, "duplikat"):
            prepare_external_flows(duplicated)

    def test_xirr_returns_unique_annualized_root_and_reconciles_npv(self):
        flows = pd.DataFrame({
            "Date": ["2025-01-01", "2025-07-01"],
            "External Flow": [100.0, 100.0],
        })
        result = xirr(flows, 100.0, 220.0, "2026-01-01")
        self.assertEqual(result["status"], "UNIQUE_ROOT")
        self.assertTrue(np.isfinite(result["xirr"]))
        cf = result["cashflows"]
        years = (cf["Date"] - cf["Date"].min()).dt.total_seconds().to_numpy() / (365 * 86400)
        npv = np.sum(cf["Cash Flow"].to_numpy() / (1 + result["xirr"]) ** years)
        self.assertAlmostEqual(float(npv), 0.0, places=5)

    def test_xirr_rejects_invalid_dates_and_boolean_cashflows(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            xirr(pd.DataFrame({"Date": ["2025-01-01"], "External Flow": [True]}),
                 100.0, 110.0, "2026-01-01")
        with self.assertRaisesRegex(ValueError, "setelah"):
            xirr(self.flows, 100.0, 110.0, "2025-01-01")

    def test_modified_dietz_matches_weighted_external_flow_formula(self):
        result = modified_dietz(self.flows, 100_000.0, 145_000.0, "2026-01-01")
        self.assertAlmostEqual(result["net_external_flows"], 30_000.0)
        self.assertAlmostEqual(result["pnl"], 15_000.0)
        self.assertGreater(result["weighted_capital"], 100_000.0)
        self.assertAlmostEqual(result["return"], result["pnl"] / result["weighted_capital"])

    def test_modified_dietz_rejects_nonpositive_denominator_and_bad_valuation_date(self):
        flows = pd.DataFrame({"Date": ["2025-01-01"], "External Flow": [-200.0]})
        with self.assertRaisesRegex(ValueError, "denominator"):
            modified_dietz(flows, 100.0, 10.0, "2026-01-01")
        with self.assertRaisesRegex(ValueError, "valuation date"):
            modified_dietz(self.flows, 100.0, 110.0, "2025-01-01")


if __name__ == "__main__":
    unittest.main()
