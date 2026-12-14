from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping_spec_io import parse_mapping_spec_json, serialize_mapping_spec_json


def sample_spec():
    return {
        "version": 1,
        "name": "Portable OHLCV",
        "target_schema": "OHLCV",
        "mapping": {
            "symbol": "ticker", "timestamp": "date", "open": "o",
            "high": "h", "low": "l", "close": "c", "volume": "v",
        },
        "field_types": {
            "symbol": "string", "timestamp": "date", "open": "number",
            "high": "number", "low": "number", "close": "number", "volume": "number",
        },
        "options": {
            "decimal": "auto",
            "required_fields": ["symbol", "timestamp", "open", "high", "low", "close", "volume"],
            "key_fields": ["symbol", "timestamp"],
            "duplicate_policy": "flag",
            "drop_invalid_rows": False,
        },
    }


class MappingSpecIOTests(unittest.TestCase):
    def test_json_round_trip_preserves_native_schema_and_rules(self):
        original = sample_spec()
        encoded = serialize_mapping_spec_json(original)
        restored = parse_mapping_spec_json(encoded.encode("utf-8"))
        self.assertEqual(restored, original)

    def test_import_accepts_utf8_bom(self):
        encoded = serialize_mapping_spec_json(sample_spec()).encode("utf-8")
        self.assertEqual(parse_mapping_spec_json(b"\xef\xbb\xbf" + encoded)["name"], "Portable OHLCV")

    def test_rejects_malformed_oversized_and_non_object_json(self):
        for payload in ("{broken", "[]", b"\xff", b"x" * 1_000_001):
            with self.subTest(payload=str(payload)[:20]), self.assertRaises((ValueError, TypeError)):
                parse_mapping_spec_json(payload)

    def test_rejects_credentials_and_invalid_native_target_fields(self):
        unsafe = sample_spec()
        unsafe["api_key"] = "never-export"
        with self.assertRaisesRegex(ValueError, "Credential-like"):
            serialize_mapping_spec_json(unsafe)
        invalid = sample_spec()
        invalid["mapping"]["not_a_schema_field"] = "extra"
        with self.assertRaisesRegex(ValueError, "native target schema"):
            parse_mapping_spec_json(__import__("json").dumps(invalid))


    def test_reconciles_saved_columns_against_new_file_using_native_suggestions(self):
        from mapping_spec_io import reconcile_source_columns
        spec = sample_spec()
        result = reconcile_source_columns(
            spec,
            ["Ticker", "Trade Date", "Open", "High", "Low", "Close", "Volume"],
            suggestions={
                "symbol": "Ticker", "timestamp": "Trade Date", "open": "Open",
                "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
            },
        )
        self.assertEqual(result["mapping"]["symbol"], "Ticker")
        self.assertEqual(result["mapping"]["timestamp"], "Trade Date")
        self.assertEqual(result["remapped"]["symbol"], ("ticker", "Ticker"))
        self.assertEqual(result["missing"], {})

    def test_unmatched_saved_source_is_left_unmapped_not_guessed(self):
        from mapping_spec_io import reconcile_source_columns
        spec = sample_spec()
        result = reconcile_source_columns(spec, ["unrelated"], suggestions={})
        self.assertNotIn("symbol", result["mapping"])
        self.assertEqual(result["missing"]["symbol"], "ticker")
        self.assertEqual(result["remapped"], {})

    def test_rejects_non_finite_json_values(self):
        invalid = sample_spec()
        invalid["scales"] = {"close": float("inf")}
        with self.assertRaises(ValueError):
            serialize_mapping_spec_json(invalid)


if __name__ == "__main__":
    unittest.main()
