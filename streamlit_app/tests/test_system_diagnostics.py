from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from system_diagnostics import (
    configured_secret_names,
    inspect_runtime,
    summarize_catalog,
)


class SystemDiagnosticsTests(unittest.TestCase):
    def test_catalog_summary_counts_statuses(self):
        result = summarize_catalog({"modules": [
            {"name": "Markets", "status": "implemented"},
            {"name": "Risk", "status": "partial"},
            {"name": "Trading", "status": "missing"},
        ]})
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["statuses"], {
            "implemented": 1, "partial": 1, "missing": 1, "invalid": 0
        })
        self.assertTrue(result["valid"])

    def test_catalog_rejects_duplicate_and_unnamed_records(self):
        result = summarize_catalog({"modules": [
            {"name": "Markets", "status": "partial"},
            {"name": " markets ", "status": "partial"},
            {"name": "", "status": "unknown"},
        ]})
        self.assertFalse(result["valid"])
        self.assertEqual(result["duplicates"], ["markets"])
        self.assertEqual(result["unnamed"], 1)
        self.assertEqual(result["statuses"]["invalid"], 1)

    def test_catalog_treats_null_names_and_non_object_entries_as_unnamed(self):
        result = summarize_catalog({"modules": [
            {"name": None, "status": "implemented"},
            {"name": 42, "status": "partial"},
            None,
            "Markets",
        ]})
        self.assertFalse(result["valid"])
        self.assertEqual(result["unnamed"], 4)
        self.assertEqual(result["statuses"]["invalid"], 2)

    def test_catalog_rejects_non_list_and_empty_registers(self):
        self.assertFalse(summarize_catalog({"modules": "Markets"})["valid"])
        self.assertFalse(summarize_catalog({"modules": []})["valid"])
        self.assertFalse(summarize_catalog(None)["valid"])

    def test_secret_presence_ignores_whitespace_only_values(self):
        self.assertEqual(configured_secret_names({
            "GROQ_API_KEY": "  ", "GEMINI_API_KEY": "\\t", "FRED_API_KEY": " key "
        }), ["FRED_API_KEY"])

    def test_runtime_inspection_reports_missing_and_malformed_catalogs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = inspect_runtime(root, env={})
            self.assertFalse(any(missing["files"].values()))
            self.assertIsNotNone(missing["catalog_error"])
            (root / "fincept_feature_catalog.json").write_text("{broken", encoding="utf-8")
            malformed = inspect_runtime(root, env={})
            self.assertIsNotNone(malformed["catalog_error"])
            self.assertFalse(malformed["catalog"]["valid"])

    def test_secret_check_returns_names_not_values(self):
        env = {"GROQ_API_KEY": "secret-value", "GEMINI_API_KEY": ""}
        result = configured_secret_names(env)
        self.assertEqual(result, ["GROQ_API_KEY"])
        self.assertNotIn("secret-value", result)

    def test_runtime_inspection_reports_required_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("# app", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "fincept_feature_catalog.json").write_text(
                json.dumps({"modules": [{"name": "Markets", "status": "partial"}]}),
                encoding="utf-8",
            )
            result = inspect_runtime(root, env={})
            self.assertTrue(result["files"]["app.py"])
            self.assertTrue(result["files"]["tests directory"])
            self.assertTrue(result["files"]["feature catalog"])
            self.assertTrue(result["catalog"]["valid"])
            self.assertEqual(result["configured_keys"], [])


if __name__ == "__main__":
    unittest.main()
