import unittest
from unittest.mock import patch

import pandas as pd

import government_data as gov


class GovernmentCatalogueTests(unittest.TestCase):
    def test_ckan_response_normalizes_nested_metadata(self):
        payload = {
            "success": True,
            "result": {"results": [{
                "id": "abc-123",
                "title": "Energy production",
                "organization": {"title": "Statistics Office"},
                "metadata_modified": "2026-01-02T00:00:00",
                "resources": [{"format": "CSV"}, {"format": "json"}, {}],
                "tags": [{"display_name": "energy"}, {"name": "economy"}],
                "url": "https://catalog.example/dataset/energy",
            }]},
        }
        frame = gov.normalize_ckan_results(payload)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "Publisher"], "Statistics Office")
        self.assertEqual(frame.loc[0, "Formats"], "CSV, JSON")
        self.assertEqual(frame.loc[0, "Resource Count"], 3)
        self.assertEqual(frame.loc[0, "Tags"], "energy, economy")

    def test_ckan_response_handles_optional_and_malformed_rows(self):
        frame = gov.normalize_ckan_results({"success": True, "result": {"results": [
            {"title": "Minimal"}, None, {"title": "No nested metadata", "resources": "bad"},
        ]}})
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.loc[0, "Title"], "Minimal")
        self.assertEqual(frame.loc[1, "Resource Count"], 0)
        self.assertEqual(frame.loc[0, "Publisher"], "")

    def test_ckan_response_rejects_failed_or_invalid_schema(self):
        with self.assertRaisesRegex(ValueError, "did not report success"):
            gov.normalize_ckan_results({"success": False})
        with self.assertRaisesRegex(ValueError, "invalid result schema"):
            gov.normalize_ckan_results({"success": True, "result": {}})

    def test_ckan_search_uses_allowlisted_portal_and_validates_input(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            gov.search_ckan_datasets("Unknown", "GDP")
        with self.assertRaisesRegex(ValueError, "search term"):
            gov.search_ckan_datasets("United States", " ")
        with self.assertRaisesRegex(ValueError, "200 characters"):
            gov.search_ckan_datasets("United States", "x" * 201)
        with self.assertRaisesRegex(ValueError, "between 1 and 100"):
            gov.search_ckan_datasets("United States", "GDP", 101)

    def test_ckan_search_calls_only_selected_allowlisted_host(self):
        payload = {"success": True, "result": {"results": []}}
        with patch.object(gov, "_json", return_value=payload) as request:
            result = gov.search_ckan_datasets("United States", "GDP", 10)
        request.assert_called_once_with(
            "https://catalog.data.gov/api/3/action/package_search", {"q": "GDP", "rows": 10}
        )
        self.assertTrue(result.empty)

    def test_catalogue_quality_metrics_use_returned_metadata_only(self):
        frame = pd.DataFrame([
            {"Publisher": "Agency", "Modified": "2026-01-01", "Dataset URL": "https://a.test"},
            {"Publisher": "", "Modified": None, "Dataset URL": ""},
        ])
        quality = gov.government_dataset_quality(frame)
        self.assertEqual(quality["datasets"], 2)
        self.assertEqual(quality["publisher_coverage_pct"], 50.0)
        self.assertEqual(quality["modified_coverage_pct"], 50.0)
        self.assertEqual(quality["resource_link_coverage_pct"], 50.0)

    def test_empty_catalogue_quality_has_zero_coverage(self):
        quality = gov.government_dataset_quality(pd.DataFrame())
        self.assertEqual(quality["datasets"], 0)
        self.assertEqual(quality["publisher_coverage_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
