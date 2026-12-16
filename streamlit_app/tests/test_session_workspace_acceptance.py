from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from profile_page import DEFAULTS, build_profile_payload
from support_page import build_support_report
from advanced_workbench import build_notes_export

ROOT = Path(__file__).resolve().parents[2]


class ProfileAcceptanceTests(unittest.TestCase):
    def test_profile_defaults_and_allowed_values_are_normalized(self):
        profile = build_profile_payload({"display_name": "  Analyst  ", "base_currency": "IDR"})
        self.assertEqual(profile["display_name"], "Analyst")
        self.assertEqual(profile["base_currency"], "IDR")
        self.assertEqual(profile["home_market"], DEFAULTS["home_market"])

    def test_profile_rejects_unsupported_values_and_oversized_fields(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            build_profile_payload({"role": "Administrator"})
        with self.assertRaisesRegex(ValueError, "80 characters"):
            build_profile_payload({"display_name": "x" * 81})
        with self.assertRaisesRegex(ValueError, "1,000 characters"):
            build_profile_payload({"default_watchlist": "x" * 1001})


class SupportReportAcceptanceTests(unittest.TestCase):
    def test_support_report_is_reproducible_and_contains_privacy_checklist(self):
        report = build_support_report(
            "Bug / Error", "Markets", "High", "Quote is stale",
            "Refresh market data", "Fresh quote", "Provider returned old timestamp",
            "Edge / Windows", datetime(2026, 12, 16, tzinfo=timezone.utc),
        )
        self.assertIn("2026-12-16 00:00 UTC", report)
        self.assertIn("## Steps to reproduce", report)
        self.assertIn("Remove API keys", report)

    def test_support_report_requires_summary_and_actual_result(self):
        with self.assertRaisesRegex(ValueError, "required"):
            build_support_report("Bug / Error", "Markets", "Low", "", actual="")

    def test_support_report_rejects_oversized_input(self):
        with self.assertRaisesRegex(ValueError, "10,000 characters"):
            build_support_report("Bug / Error", "Markets", "Low", "summary",
                                 actual="x" * 10001)


class NotesAcceptanceTests(unittest.TestCase):
    def test_notes_export_preserves_utf8_markdown(self):
        notes = "# Research\\n\\nHarga BBCA: Rp 9.250"
        self.assertEqual(build_notes_export(notes), notes.encode("utf-8"))

    def test_notes_export_enforces_text_and_size_limits(self):
        with self.assertRaisesRegex(ValueError, "must be text"):
            build_notes_export(None)
        with self.assertRaisesRegex(ValueError, "500 KB"):
            build_notes_export("x" * 500001)


class DocumentationAndAboutAcceptanceTests(unittest.TestCase):
    def test_documentation_explains_provider_limits_and_research_risk(self):
        source = (ROOT / "streamlit_app" / "parity.py").read_text(encoding="utf-8")
        self.assertIn("Yahoo Finance is a reference-data source", source)
        self.assertIn("Historical simulations do not predict future performance", source)
        self.assertIn("not verified facts", source)

    def test_about_page_disclaims_native_desktop_parity_and_live_execution(self):
        source = (ROOT / "streamlit_app" / "parity.py").read_text(encoding="utf-8")
        self.assertIn("not the native Fincept desktop application", source)
        self.assertIn("does not claim complete feature or runtime parity", source)
        self.assertIn("No live order execution", source)


if __name__ == "__main__":
    unittest.main()
