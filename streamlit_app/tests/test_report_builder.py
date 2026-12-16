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
        self.assertEqual(len(artifacts["dataset_sha256"]), 64)
        self.assertIn("Field-level data quality", artifacts["markdown"])
        self.assertIn("Duplicate rows: 0", artifacts["markdown"])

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

    def test_reports_duplicate_rows_and_field_quality_without_changing_source(self):
        frame = pd.DataFrame({"Code": ["A", "A", "B"], "Value": [1.0, 1.0, None]})
        before = frame.copy(deep=True)
        artifacts = build_research_report(frame, "Quality")
        self.assertEqual(artifacts["duplicate_rows"], 1)
        self.assertEqual(int(artifacts["quality_profile"].loc[0, "Distinct"]), 2)
        self.assertIn("Duplicate rows: 1", artifacts["markdown"])
        self.assertIn("Dataset SHA-256:", artifacts["html"])
        pd.testing.assert_frame_equal(frame, before)

    def test_report_preserves_upstream_handoff_provenance_in_all_formats(self):
        provenance = {"source_label": "mapped.csv", "provenance": {"workflow": "Data Mapping", "mapping_fingerprint": "abc123"}}
        artifacts = build_research_report(self.frame, "Lineage", provenance=provenance)
        self.assertIn("Source provenance", artifacts["markdown"])
        self.assertIn("abc123", artifacts["markdown"])
        self.assertIn("abc123", artifacts["html"])
        import base64
        import re
        import zlib
        pdf_streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", artifacts["pdf"], re.S)
        decoded_streams = []
        for stream in pdf_streams:
            candidates = [stream.strip()]
            # ReportLab may emit ASCII85 + Flate, Flate only, or an uncompressed
            # content stream depending on its PDF configuration/version.
            for adobe in (False, True):
                try:
                    decoded = base64.a85decode(stream.strip(), adobe=adobe)
                    if decoded not in candidates:
                        candidates.append(decoded)
                except (ValueError, TypeError):
                    pass
            for candidate in candidates:
                try:
                    decoded_streams.append(zlib.decompress(candidate))
                except zlib.error:
                    decoded_streams.append(candidate)
        self.assertTrue(any(b"abc123" in stream for stream in decoded_streams))
        self.assertEqual(artifacts["provenance"], provenance)

    def test_dataset_fingerprint_changes_when_data_changes(self):
        first = build_research_report(self.frame, "Fingerprint A")["dataset_sha256"]
        changed = self.frame.copy()
        changed.loc[0, "Return"] = 0.99
        second = build_research_report(changed, "Fingerprint B")["dataset_sha256"]
        self.assertNotEqual(first, second)

    def test_handles_nonfinite_numeric_observations_without_fabricating_statistics(self):
        frame = pd.DataFrame({"Value": [float("inf"), float("nan")], "Group": ["A", "B"]})
        artifacts = build_research_report(frame, "Finite Check", metric_col="Value", dimension="Group")
        self.assertIn("No valid numeric metric selected", artifacts["markdown"])


if __name__ == "__main__":
    unittest.main()
