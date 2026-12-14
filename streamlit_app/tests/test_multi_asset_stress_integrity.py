from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_asset_stress import normalize_holdings, normalize_shocks, calculate_portfolio_stress


def sample_holdings():
    return pd.DataFrame({
        "Ticker": ["AAA", "BBB"],
        "Asset Class": ["Equity", "Bonds"],
        "Market Value": [60_000.0, 40_000.0],
    })


def sample_shocks():
    return pd.DataFrame({"Asset Class": ["Equity", "Bonds"], "Shock %": [-20.0, 5.0]})


class MultiAssetStressIntegrityTests(unittest.TestCase):
    def test_stress_results_reconcile(self):
        result = calculate_portfolio_stress(sample_holdings(), sample_shocks())
        self.assertAlmostEqual(result["base_value"], 100_000)
        self.assertAlmostEqual(result["pnl"], -10_000)
        self.assertAlmostEqual(result["stressed_value"], 90_000)
        self.assertAlmostEqual(result["return_pct"], -10)
        self.assertAlmostEqual(result["positions"]["P&L Impact"].sum(), result["pnl"])
        self.assertAlmostEqual(result["positions"]["Post-Stress Weight %"].sum(), 100.0)
        self.assertAlmostEqual(result["positions"]["Allocation Drift pp"].sum(), 0.0)
        self.assertAlmostEqual(result["positions"]["Contribution to Portfolio P&L %"].sum(), result["return_pct"])
        self.assertAlmostEqual(result["positions"]["Share of Gross Losses %"].sum(), 100.0)
        self.assertAlmostEqual(result["gross_losses"], 12_000.0)
        self.assertAlmostEqual(result["gross_gains"], 2_000.0)
        self.assertGreaterEqual(result["loss_concentration_pct"], 0.0)

    def test_rejects_boolean_market_values(self):
        frame = sample_holdings().astype({"Market Value": "object"})
        frame.loc[0, "Market Value"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            normalize_holdings(frame)

    def test_rejects_boolean_shocks(self):
        frame = sample_shocks().astype({"Shock %": "object"})
        frame.loc[0, "Shock %"] = False
        with self.assertRaisesRegex(ValueError, "boolean"):
            normalize_shocks(frame)

    def test_rejects_null_identifiers(self):
        frame = sample_holdings()
        frame.loc[0, "Ticker"] = None
        with self.assertRaisesRegex(ValueError, "ticker"):
            normalize_holdings(frame)
        frame = sample_shocks()
        frame.loc[0, "Asset Class"] = None
        with self.assertRaisesRegex(ValueError, "asset class"):
            normalize_shocks(frame)

    def test_rejects_duplicate_columns(self):
        frame = sample_holdings()
        frame.columns = ["Ticker", "Asset Class", "Asset Class"]
        with self.assertRaisesRegex(ValueError, "columns must be unique"):
            normalize_holdings(frame)
        frame = sample_shocks()
        frame.columns = ["Shock %", "Shock %"]
        with self.assertRaisesRegex(ValueError, "columns must be unique"):
            normalize_shocks(frame)

    def test_rejects_market_value_sum_overflow(self):
        frame = pd.DataFrame({
            "Ticker": ["AAA", "BBB"],
            "Asset Class": ["Equity", "Bonds"],
            "Market Value": [1e308, 1e308],
        })
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_holdings(frame)

    def test_rejects_incomplete_or_duplicate_scenario_classes(self):
        with self.assertRaisesRegex(ValueError, "No shock supplied"):
            calculate_portfolio_stress(sample_holdings(), sample_shocks().iloc[[0]])
        shocks = pd.concat([sample_shocks(), sample_shocks().iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "one shock"):
            normalize_shocks(shocks)


if __name__ == "__main__":
    unittest.main()
