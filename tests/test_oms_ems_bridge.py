from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
from oms_ems_bridge import build_ems_plan, apply_pretrade_gate


def parent(**overrides):
    row = {
        "Order ID": "ULIL-TEST-001", "Symbol": "BBCA.JK", "Side": "BUY",
        "Status": "PAPER PARTIALLY FILLED", "Quantity": 100,
        "Filled Quantity": 25, "Remaining Quantity": 75,
    }
    row.update(overrides)
    return row


def bars(symbol="BBCA.JK"):
    return pd.DataFrame({
        "Date": pd.date_range("2026-01-01", periods=3, freq="D"),
        "Symbol": [symbol] * 3,
        "Close": [9000.0, 9100.0, 9200.0],
        "Volume": [1000.0, 1200.0, 800.0],
    })


class OMSEMSBridgeTests(unittest.TestCase):
    def test_twap_plan_matches_parent_remaining_and_child_ids(self):
        schedule, summary = build_ems_plan(parent(), bars(), "TWAP")
        self.assertAlmostEqual(schedule["Filled Qty"].sum(), 75.0)
        self.assertEqual(schedule["Parent Order ID"].unique().tolist(), ["ULIL-TEST-001"])
        self.assertEqual(len(schedule["Child Order ID"].unique()), len(schedule))
        self.assertEqual(summary["Unfilled Qty"], 0.0)
        self.assertFalse(summary["Broker Routed"])
        self.assertEqual(summary["Execution Mode"], "PAPER PLAN ONLY")

    def test_vwap_plan_uses_volume_weights_and_preserves_quantity(self):
        schedule, summary = build_ems_plan(parent(), bars(), "VWAP")
        self.assertAlmostEqual(schedule["Filled Qty"].sum(), 75.0)
        self.assertEqual(summary["Fill Rate (%)"], 100.0)

    def test_pov_plan_reports_unfilled_remainder_instead_of_fabricating_fills(self):
        schedule, summary = build_ems_plan(parent(), bars(), "POV", participation=0.01)
        self.assertAlmostEqual(schedule["Filled Qty"].sum(), 30.0)
        self.assertAlmostEqual(summary["Unfilled Qty"], 45.0)

    def test_rejects_terminal_order_and_symbol_mismatch(self):
        with self.assertRaises(ValueError):
            build_ems_plan(parent(Status="PAPER FILLED"), bars())
        with self.assertRaises(ValueError):
            build_ems_plan(parent(), bars("BBRI.JK"))

    def test_rejects_invalid_remaining_quantity(self):
        for value in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_ems_plan(parent(**{"Remaining Quantity": value}), bars())



    def test_pretrade_gate_approves_child_schedule_and_reports_paper_only(self):
        schedule, _ = build_ems_plan(parent(), bars(), "TWAP")
        holdings = pd.DataFrame(columns=["Symbol", "Quantity", "Market Price"])
        gated, report = apply_pretrade_gate(
            schedule, holdings, cash_available=10_000_000,
            max_order_notional=10_000_000, max_gross_exposure=20_000_000,
            max_symbol_concentration_pct=100, max_adv_participation_pct=100,
        )
        self.assertTrue(gated["Risk Decision"].eq("APPROVE").all())
        self.assertEqual(report["Gate Status"], "PASS")
        self.assertFalse(report["Broker Routed"])

    def test_pretrade_gate_blocks_restricted_symbol(self):
        schedule, _ = build_ems_plan(parent(), bars(), "TWAP")
        holdings = pd.DataFrame(columns=["Symbol", "Quantity", "Market Price"])
        gated, report = apply_pretrade_gate(
            schedule, holdings, cash_available=10_000_000,
            max_order_notional=10_000_000, max_gross_exposure=20_000_000,
            max_symbol_concentration_pct=100, max_adv_participation_pct=100,
            restricted_symbols=["BBCA.JK"],
        )
        self.assertTrue(gated["Risk Decision"].eq("REJECT").all())
        self.assertEqual(report["Gate Status"], "BLOCKED")
        self.assertTrue(gated["Risk Reasons"].str.contains("RESTRICTED_SYMBOL").all())

    def test_pretrade_gate_rejects_missing_holdings_and_bad_limits(self):
        schedule, _ = build_ems_plan(parent(), bars(), "TWAP")
        with self.assertRaises(ValueError):
            apply_pretrade_gate(
                schedule, pd.DataFrame(columns=["Wrong"]),
                cash_available=10_000_000, max_order_notional=10_000_000,
                max_gross_exposure=20_000_000,
            )
        holdings = pd.DataFrame(columns=["Symbol", "Quantity", "Market Price"])
        with self.assertRaises(ValueError):
            apply_pretrade_gate(
                schedule, holdings, cash_available=float("inf"),
                max_order_notional=10_000_000, max_gross_exposure=20_000_000,
            )

if __name__ == "__main__":
    unittest.main()
