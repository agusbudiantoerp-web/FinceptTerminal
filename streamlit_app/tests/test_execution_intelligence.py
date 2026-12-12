from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from execution_intelligence import parse_fills, summarize_fills


class ExecutionTcaTests(unittest.TestCase):
    def _csv(self, rows: str):
        return io.StringIO(rows)

    def test_parent_order_tca_uses_fill_weighting_and_fees(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity,Fees\n"
            "O-1,bbca.jk,BUY,100,100,101,25,2\n"
            "O-1,BBCA.JK,BUY,100,100,102,25,3\n"
            "O-2,TLKM.JK,SELL,50,50,49,50,1\n"
        )
        fills = parse_fills(raw)
        self.assertEqual(fills.iloc[0]["Symbol"], "BBCA.JK")
        summary = summarize_fills(fills)
        buy = summary[summary["OrderID"] == "O-1"].iloc[0]
        self.assertEqual(buy["Filled Qty"], 50)
        self.assertEqual(buy["Unfilled Qty"], 50)
        self.assertEqual(buy["Fill Rate (%)"], 50)
        self.assertAlmostEqual(buy["Average Fill Price"], 101.5)
        self.assertAlmostEqual(buy["Implementation Shortfall"], 75.0)
        self.assertAlmostEqual(buy["Fees"], 5.0)
        self.assertAlmostEqual(buy["All-in Shortfall"], 80.0)
        self.assertAlmostEqual(buy["All-in Shortfall (bps)"], 160.0)

    def test_rejects_aggregate_fills_above_parent_quantity(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity\n"
            "O-1,AAA,BUY,100,10,10,60\n"
            "O-1,AAA,BUY,100,10,10,50\n"
        )
        with self.assertRaisesRegex(ValueError, "exceed parent order"):
            parse_fills(raw)

    def test_rejects_inconsistent_order_level_arrival_prices(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity\n"
            "O-1,AAA,BUY,100,10,10,20\n"
            "O-1,AAA,BUY,100,11,10,20\n"
        )
        with self.assertRaisesRegex(ValueError, "consistent"):
            parse_fills(raw)

    def test_rejects_negative_fees_and_invalid_side(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity,Fees\n"
            "O-1,AAA,BUY,100,10,10,20,-1\n"
        )
        with self.assertRaisesRegex(ValueError, "Fees cannot be negative"):
            parse_fills(raw)

    def test_missing_fees_default_to_zero(self):
        raw = self._csv(
            "OrderID,Symbol,Side,Quantity,ArrivalPrice,FillPrice,FilledQuantity\n"
            "O-1,AAA,SELL,10,20,19,10\n"
        )
        summary = summarize_fills(parse_fills(raw))
        self.assertEqual(summary.iloc[0]["Fees"], 0.0)
        self.assertEqual(summary.iloc[0]["Fill Rate (%)"], 100.0)


if __name__ == "__main__":
    unittest.main()
