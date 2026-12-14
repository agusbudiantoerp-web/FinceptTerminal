from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from data_mapping_store import (
    list_mapping_revisions, load_mapping_revision, save_mapping_revision,
)


class DataMappingStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "mapping.sqlite3"

    def tearDown(self):
        self.tmp.cleanup()

    def test_saves_immutable_sequential_revisions_and_loads_exact_spec(self):
        spec1 = {"mapping": {"Ticker": "symbol"}, "required": ["Ticker"]}
        first = save_mapping_revision(self.db, "IDX Equity", spec1)
        second = save_mapping_revision(self.db, "IDX Equity", {"mapping": {"Price": "close"}})
        self.assertEqual((first["revision"], second["revision"]), (1, 2))
        loaded = load_mapping_revision(self.db, first["id"])
        self.assertEqual(loaded["spec"], spec1)
        self.assertEqual(loaded["spec_sha256"], first["spec_sha256"])

    def test_lists_by_name_latest_first(self):
        save_mapping_revision(self.db, "Portfolio A", {"version": 1})
        save_mapping_revision(self.db, "Portfolio A", {"version": 2})
        save_mapping_revision(self.db, "Portfolio B", {"version": 1})
        rows = list_mapping_revisions(self.db, "Portfolio A")
        self.assertEqual([row["revision"] for row in rows], [2, 1])
        self.assertTrue(all(row["mapping_name"] == "Portfolio A" for row in rows))

    def test_rejects_invalid_names_specs_and_non_finite_values(self):
        for name, spec in [("", {"x": 1}), ("x" * 121, {"x": 1}),
                           ("valid", {}), ("valid", {"bad": float("nan")})]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                save_mapping_revision(self.db, name, spec)

    def test_rejects_bad_limits_and_revision_ids(self):
        for limit in (0, 501, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                list_mapping_revisions(self.db, limit=limit)
        for revision_id in (0, -1, True, "1"):
            with self.subTest(revision_id=revision_id), self.assertRaises(ValueError):
                load_mapping_revision(self.db, revision_id)

    def test_missing_revision_raises_key_error(self):
        with self.assertRaises(KeyError):
            load_mapping_revision(self.db, 99)


if __name__ == "__main__":
    unittest.main()
