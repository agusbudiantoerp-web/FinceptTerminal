from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_studio import build_research_report


class ResearchReportBuilderTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "Symbol": ["AAA", "BBB", "AAA"],
            "Return": [0.12, -0.04, 0.08],
            "Date": ["2026-01-02", "2026-01-03", "2026-01-04"],
        })

    def test_builds_markdown_html_and_pdf(self):
        artifacts = build_research_report(
            self.frame, "Quarterly Research", "Reviewed by analyst", "Return", "Symbol", "sample.csv"
        )
        self.assertIn("# Quarterly Research", artifacts["markdown"])
        self.assertIn("\nGenerated: ", artifacts["markdown"])
        self.assertNotIn("\\nGenerated: ", artifacts["markdown"])
        self.assertIn("Reviewed by analyst", artifacts["markdown"])
        self.assertIn("Quarterly Research", artifacts["html"])
        self.assertIn("AAA", artifacts["html"])
        self.assertTrue(artifacts["pdf"].startswith(b"%PDF-"))

    def test_escapes_untrusted_html_and_preserves_source_fields(self):
        artifacts = build_research_report(
            self.frame, "<script>alert(1)</script>", "<img src=x onerror=alert(1)>", source_name="data<&.csv"
        )
        self.assertNotIn("<script>", artifacts["html"])
        self.assertNotIn("<img", artifacts["html"])
        self.assertIn("&lt;script&gt;", artifacts["html"])
        self.assertIn("&lt;&amp;.csv", artifacts["html"])

    def test_rejects_empty_data_duplicate_columns_and_unknown_metric(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            build_research_report(pd.DataFrame(), "Report")
        duplicate_columns = pd.DataFrame([[1, 2]], columns=["Value", "Value"])
        with self.assertRaisesRegex(ValueError, "unique"):
            build_research_report(duplicate_columns, "Report")
        with self.assertRaisesRegex(ValueError, "metric"):
            build_research_report(self.frame, "Report", metric_col="Missing")

    def test_handles_nonfinite_numeric_observations_without_fabricating_statistics(self):
        frame = pd.DataFrame({"Value": [float("inf"), float("nan")], "Group": ["A", "B"]})
        artifacts = build_research_report(frame, "Finite Check", metric_col="Value", dimension="Group")
        self.assertIn("No valid numeric metric selected", artifacts["markdown"])


if __name__ == "__main__":
    unittest.main()
