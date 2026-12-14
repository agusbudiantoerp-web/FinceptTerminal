from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping_spec_store import MappingSpecStore, validate_spec


def sample_spec(name="Daily Equity Import"):
    return {
        "version": 1,
        "name": name,
        "mapping": {"Date": "date", "Symbol": "ticker", "Close": "last"},
        "field_types": {"Date": "date", "Symbol": "string", "Close": "number"},
        "options": {
            "decimal": "auto",
            "required_fields": ["Date", "Symbol", "Close"],
            "key_fields": ["Date", "Symbol"],
            "duplicate_policy": "flag",
            "drop_invalid_rows": False,
        },
    }


class MappingSpecStoreTests(unittest.TestCase):
    def test_save_creates_revision_and_loads_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MappingSpecStore(Path(tmp) / "mapping.sqlite3")
            saved = store.save(sample_spec())
            loaded = store.get(saved["mapping_id"])
            self.assertEqual(saved["revision"], 1)
            self.assertEqual(loaded["spec"]["mapping"]["Close"], "last")
            self.assertEqual(len(store.revisions(saved["mapping_id"])), 1)

    def test_update_creates_immutable_revision_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MappingSpecStore(Path(tmp) / "mapping.sqlite3")
            first = store.save(sample_spec())
            changed = sample_spec()
            changed["options"]["decimal"] = "comma"
            second = store.save(changed, first["mapping_id"])
            old = store.get(first["mapping_id"], revision=1)
            current = store.get(first["mapping_id"])
            self.assertEqual(second["revision"], 2)
            self.assertEqual(old["spec"]["options"]["decimal"], "auto")
            self.assertEqual(current["spec"]["options"]["decimal"], "comma")

    def test_accepts_explicit_constant_mapping_and_rejects_whitespace_source(self):
        spec = sample_spec()
        spec["mapping"]["Asset Class"] = ""
        spec["field_types"]["Asset Class"] = "string"
        spec["defaults"] = {"Asset Class": "Equity"}
        clean = validate_spec(spec)
        self.assertEqual(clean["mapping"]["Asset Class"], "")
        bad = sample_spec()
        bad["mapping"]["Close"] = "   "
        with self.assertRaisesRegex(ValueError, "Each mapping"):
            validate_spec(bad)

    def test_rejects_credentials_nonfinite_and_invalid_references(self):
        bad = sample_spec()
        bad["source"] = {"api_key": "should-never-be-stored"}
        with self.assertRaisesRegex(ValueError, "Credential-like"):
            validate_spec(bad)
        bad = sample_spec()
        bad["options"]["required_fields"] = ["Unknown"]
        with self.assertRaisesRegex(ValueError, "mapped target"):
            validate_spec(bad)
        bad = sample_spec()
        bad["extra"] = float("nan")
        with self.assertRaises(ValueError):
            validate_spec(bad)

    def test_validates_native_schema_and_advanced_field_rules(self):
        spec = {
            "version": 1,
            "name": "OHLCV Mapping",
            "target_schema": "OHLCV",
            "mapping": {
                "symbol": "ticker", "timestamp": "date", "open": "o",
                "high": "h", "low": "l", "close": "c", "volume": "v",
            },
            "field_types": {"symbol":"string","timestamp":"date","open":"number",
                            "high":"number","low":"number","close":"number","volume":"number"},
            "defaults": {"symbol":"IDX"},
            "date_formats": {"timestamp": None},
            "transforms": {"symbol": None},
            "scales": {"close": 0.01},
            "options": {"decimal":"auto","required_fields":["symbol","timestamp","open","high","low","close","volume"],
                        "key_fields":["symbol","timestamp"],"duplicate_policy":"flag","drop_invalid_rows":False},
        }
        clean = validate_spec(spec)
        self.assertEqual(clean["target_schema"], "OHLCV")
        bad = {**spec, "mapping": {**spec["mapping"], "invented": "extra"}}
        with self.assertRaisesRegex(ValueError, "native target schema"):
            validate_spec(bad)
        bad = {**spec, "scales": {"close": float("inf")}}
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_spec(bad)

    def test_rejects_invalid_schema_and_duplicate_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MappingSpecStore(Path(tmp) / "mapping.sqlite3")
            store.save(sample_spec())
            with self.assertRaises(Exception):
                store.save(sample_spec())
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                validate_spec({**sample_spec(), "version": 99})

    def test_list_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MappingSpecStore(Path(tmp) / "mapping.sqlite3")
            saved = store.save(sample_spec())
            self.assertEqual(store.list_specs()[0]["mapping_id"], saved["mapping_id"])
            self.assertTrue(store.delete(saved["mapping_id"]))
            self.assertEqual(store.list_specs(), [])
            self.assertEqual(store.revisions(saved["mapping_id"]), [])


if __name__ == "__main__":
    unittest.main()
