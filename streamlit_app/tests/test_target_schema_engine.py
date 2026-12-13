from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from target_schema_engine import SCHEMAS, get_schema, suggest_columns, validate_schema_output


class TargetSchemaEngineTests(unittest.TestCase):
    def test_all_nine_native_target_schemas_are_registered(self):
        self.assertEqual(set(SCHEMAS), {"OHLCV","QUOTE","TICK","ORDER","POSITION","PORTFOLIO","INSTRUMENT","TIMESERIES","MACRO"})
        self.assertTrue(all(schema.fields for schema in SCHEMAS.values()))

    def test_alias_mapping_suggestions(self):
        schema = get_schema("OHLCV")
        suggestions = suggest_columns(schema, ["Ticker","Date","Open Price","High","Low","Adj Close","Vol"])
        self.assertEqual(suggestions["symbol"], "Ticker")
        self.assertEqual(suggestions["timestamp"], "Date")
        self.assertEqual(suggestions["open"], "Open Price")
        self.assertEqual(suggestions["close"], "Adj Close")

    def test_ohlcv_cross_field_validation(self):
        frame = pd.DataFrame({
            "symbol":["AAA","BBB"], "timestamp":["2026-01-01","2026-01-02"],
            "open":[10.0,11.0], "high":[8.0,12.0], "low":[9.0,10.0],
            "close":[9.5,-1.0], "volume":[100.0,-5.0],
        })
        issues = validate_schema_output(frame,"OHLCV")
        self.assertGreaterEqual(len(issues),3)
        self.assertIn("high is below low",issues["issue"].tolist())
        self.assertIn("price must be positive",issues["issue"].tolist())
        self.assertIn("volume cannot be negative",issues["issue"].tolist())

    def test_quote_and_order_integrity(self):
        quote = validate_schema_output(pd.DataFrame({"bid":[102.0],"ask":[101.0]}),"QUOTE")
        self.assertIn("bid exceeds ask",quote["issue"].tolist())
        order = validate_schema_output(pd.DataFrame({"quantity":[2.0],"filledQuantity":[3.0]}),"ORDER")
        self.assertIn("filled quantity is outside [0, quantity]",order["issue"].tolist())

    def test_tick_and_instrument_domain_checks(self):
        ticks = validate_schema_output(
            pd.DataFrame({"price":[0.0],"quantity":[-1.0],"side":["HOLD"]}), "TICK"
        )
        self.assertIn("trade price must be positive", ticks["issue"].tolist())
        self.assertIn("trade quantity must be positive", ticks["issue"].tolist())
        self.assertIn("side must be BUY, SELL or UNKNOWN", ticks["issue"].tolist())
        instruments = validate_schema_output(
            pd.DataFrame({"lotSize":[0.0],"tickSize":[-0.01]}), "INSTRUMENT"
        )
        self.assertEqual(int(instruments["issue"].isin(["lotSize must be positive", "tickSize must be positive"]).sum()), 2)

    def test_required_schema_fields_report_missing_mapping(self):
        issues = validate_schema_output(pd.DataFrame({"symbol":["AAA"]}),"OHLCV")
        self.assertGreaterEqual(len(issues),5)
        self.assertIn("required schema field is not mapped",issues["issue"].tolist())


if __name__ == "__main__":
    unittest.main()
