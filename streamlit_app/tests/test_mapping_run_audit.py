from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping_run_audit import MappingRunAuditStore, dataframe_fingerprint


class MappingRunAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "audit.sqlite3"
        self.store = MappingRunAuditStore(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def append(self, **overrides):
        values = {
            "source_label": "prices.csv",
            "source_sha256": "a" * 64,
            "target_schema": "OHLCV",
            "spec": {"mapping": {"close": "Last"}},
            "rows_in": 10,
            "rows_out": 9,
            "invalid_rows": 1,
            "error_cells": 1,
            "duplicate_rows": 0,
            "schema_issues": 0,
            "mapping_issues": 1,
        }
        values.update(overrides)
        return self.store.append_run(**values)

    def test_appends_hash_linked_entries_and_verifies_chain(self):
        first = self.append()
        second = self.append(source_label="prices-2.csv")
        self.assertEqual(second["previous_sha256"], first["entry_sha256"])
        verified = self.store.verify_chain()
        self.assertTrue(verified["valid"])
        self.assertEqual(verified["entries"], 2)

    def test_detects_modified_audit_entry(self):
        entry = self.append()
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "UPDATE mapping_run_audit SET rows_out=999 WHERE run_id=?",
                (entry["run_id"],),
            )
        result = self.store.verify_chain()
        self.assertFalse(result["valid"])
        self.assertEqual(result["failed_run_id"], entry["run_id"])
        self.assertEqual(result["reason"], "entry-hash mismatch")

    def test_detects_broken_previous_hash_link(self):
        self.append()
        second = self.append()
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "UPDATE mapping_run_audit SET previous_sha256=? WHERE run_id=?",
                ("b" * 64, second["run_id"]),
            )
        result = self.store.verify_chain()
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "previous-hash mismatch")

    def test_rejects_invalid_counts_hashes_and_limits(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self.append(rows_in=-1)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.append(source_sha256="bad")
        self.append()
        for limit in (0, 501, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.store.list_runs(limit=limit)

    def test_rejects_mapping_run_counts_that_exceed_input_rows(self):
        for overrides in (
            {"rows_in": 2, "rows_out": 3},
            {"rows_in": 2, "invalid_rows": 3},
            {"rows_in": 2, "duplicate_rows": 3},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.append(**overrides)

    def test_source_fingerprint_is_stable_and_sensitive_to_content(self):
        first = pd.DataFrame({"Symbol": ["AAA", "BBB"], "Close": [10.0, 11.0]})
        same = first.copy()
        changed = first.copy()
        changed.loc[0, "Close"] = 10.5
        self.assertEqual(dataframe_fingerprint(first), dataframe_fingerprint(same))
        self.assertNotEqual(dataframe_fingerprint(first), dataframe_fingerprint(changed))

    def test_audit_does_not_store_source_rows_or_mapping_payload(self):
        self.append(spec={"mapping": {"Close": "last"}, "defaults": {"Close": "10"}})
        rows = self.store.list_runs()
        self.assertNotIn("spec_json", rows[0])
        self.assertNotIn("source_data", rows[0])
        self.assertNotIn("mapping", rows[0])


if __name__ == "__main__":
    unittest.main()
