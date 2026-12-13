from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from broker_flow_intelligence import normalize_broker_flow, summarize_broker_flow


def sample(**overrides):
    row = {
        "Date": "2026-12-01",
        "Ticker": "BBCA",
        "Broker": "YP",
        "Buy Value": 1250.0,
        "Sell Value": 950.0,
        "Foreign Buy Value": 500.0,
        "Foreign Sell Value": 300.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


class BrokerFlowValidationTests(unittest.TestCase):
    def test_normalizes_ticker_broker_and_calculates_net_values(self):
        result = normalize_broker_flow(sample(Ticker=" bbca ", Broker=" yp "))
        self.assertEqual(result.loc[0, "Ticker"], "BBCA")
        self.assertEqual(result.loc[0, "Broker"], "YP")
        self.assertEqual(result.loc[0, "Net Value"], 300.0)
        self.assertEqual(result.loc[0, "Foreign Net Value"], 200.0)

    def test_allows_foreign_flow_to_be_absent(self):
        result = normalize_broker_flow(sample().drop(columns=["Foreign Buy Value", "Foreign Sell Value"]))
        self.assertTrue(pd.isna(result.loc[0, "Foreign Net Value"]))

    def test_rejects_one_sided_foreign_flow(self):
        with self.assertRaisesRegex(ValueError, "supplied together"):
            normalize_broker_flow(sample(**{"Foreign Sell Value": None}))

    def test_rejects_boolean_values(self):
        for column in ("Buy Value", "Sell Value", "Foreign Buy Value", "Foreign Sell Value"):
            frame = sample().astype({column: "object"})
            frame.loc[0, column] = True
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "boolean"):
                normalize_broker_flow(frame)

    def test_rejects_invalid_date_and_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, "Date"):
            normalize_broker_flow(sample(Date="not-a-date"))
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_broker_flow(sample(**{"Buy Value": float("inf")}))

    def test_rejects_negative_flow_and_empty_identifiers(self):
        with self.assertRaisesRegex(ValueError, "negative"):
            normalize_broker_flow(sample(**{"Sell Value": -1}))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            normalize_broker_flow(sample(Ticker=" "))

    def test_rejects_duplicate_columns_after_trimming(self):
        frame = sample()
        frame.columns = ["Date", "Ticker", "Broker", "Buy Value", "Sell Value", "Buy Value ", "Foreign Sell Value"]
        with self.assertRaisesRegex(ValueError, "unique"):
            normalize_broker_flow(frame)

    def test_summary_rejects_unsupported_group_and_reconciles_totals(self):
        normalized = normalize_broker_flow(sample())
        result = summarize_broker_flow(normalized, "Ticker")
        self.assertEqual(result.loc[0, "Net_Value"], 300.0)
        self.assertEqual(result.loc[0, "Foreign_Net_Value"], 200.0)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            summarize_broker_flow(normalized, "Currency")

    def test_summary_rejects_boolean_numeric_fields(self):
        normalized = normalize_broker_flow(sample())
        normalized["Net Value"] = normalized["Net Value"].astype("object")
        normalized.loc[0, "Net Value"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            summarize_broker_flow(normalized, "Ticker")

    def test_summary_rejects_inconsistent_net_values(self):
        normalized = normalize_broker_flow(sample())
        normalized.loc[0, "Net Value"] = 999.0
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            summarize_broker_flow(normalized, "Ticker")

    def test_summary_rejects_one_sided_foreign_values(self):
        normalized = normalize_broker_flow(sample())
        normalized.loc[0, "Foreign Sell Value"] = float("nan")
        with self.assertRaisesRegex(ValueError, "supplied together"):
            summarize_broker_flow(normalized, "Ticker")

    def test_summary_rejects_nonfinite_required_values(self):
        normalized = normalize_broker_flow(sample())
        normalized.loc[0, "Buy Value"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_broker_flow(normalized, "Ticker")

    def test_summary_preserves_partial_foreign_flow_coverage(self):
        reported = sample()
        not_reported = sample(Date="2026-12-02").drop(columns=["Foreign Buy Value", "Foreign Sell Value"])
        normalized = normalize_broker_flow(pd.concat([reported, not_reported], ignore_index=True))
        result = summarize_broker_flow(normalized, "Ticker")
        self.assertEqual(result.loc[0, "Foreign_Buy_Value"], 500.0)
        self.assertEqual(result.loc[0, "Foreign_Records"], 1)
        self.assertEqual(result.loc[0, "Foreign_Coverage_%"], 50.0)

    def test_summary_keeps_fully_unreported_foreign_flow_missing(self):
        normalized = normalize_broker_flow(
            sample().drop(columns=["Foreign Buy Value", "Foreign Sell Value"])
        )
        result = summarize_broker_flow(normalized, "Ticker")
        self.assertTrue(pd.isna(result.loc[0, "Foreign_Buy_Value"]))
        self.assertTrue(pd.isna(result.loc[0, "Foreign_Net_Value"]))
        self.assertEqual(result.loc[0, "Foreign_Coverage_%"], 0.0)


if __name__ == "__main__":
    unittest.main()
