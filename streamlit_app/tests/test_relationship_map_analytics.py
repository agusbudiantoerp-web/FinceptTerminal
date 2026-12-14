import unittest

import pandas as pd

from streamlit_app.ulil_relationship_map import _clean_edges, build_entity_metrics


class RelationshipMapAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.edges = pd.DataFrame([
            {"Source": "Alpha", "Target": "Beta", "Relationship": "Owns",
             "Source URL": "https://example.com/filing-a"},
            {"Source": "Alpha", "Target": "Gamma", "Relationship": "Supplies",
             "Source URL": ""},
            {"Source": "Beta", "Target": "Alpha", "Relationship": "Partner of",
             "Source URL": "https://example.com/filing-b"},
            {"Source": "Gamma", "Target": "Beta", "Relationship": "Customer of",
             "Source URL": ""},
        ])

    def test_directed_degree_and_unique_counterparty_centrality(self):
        metrics = build_entity_metrics(self.edges).set_index("Entity")
        self.assertEqual(metrics.loc["Alpha", "Out-Degree"], 2)
        self.assertEqual(metrics.loc["Alpha", "In-Degree"], 1)
        self.assertEqual(metrics.loc["Alpha", "Total Degree"], 3)
        self.assertEqual(metrics.loc["Alpha", "Unique Counterparties"], 2)
        self.assertAlmostEqual(metrics.loc["Alpha", "Degree Centrality"], 1.0)
        self.assertEqual(metrics.loc["Alpha", "Attributed Relationships"], 2)

    def test_relationship_type_count_and_sorting(self):
        metrics = build_entity_metrics(self.edges)
        self.assertEqual(metrics.iloc[0]["Entity"], "Alpha")
        self.assertEqual(int(metrics.set_index("Entity").loc["Beta", "Relationship Types"]), 3)

    def test_empty_graph_returns_stable_schema(self):
        metrics = build_entity_metrics(pd.DataFrame(columns=["Source", "Target", "Relationship"]))
        self.assertTrue(metrics.empty)
        self.assertIn("Degree Centrality", metrics.columns)

    def test_null_entities_are_not_stringified_as_nan(self):
        frame = self.edges.copy()
        frame.loc[0, "Source"] = None
        cleaned = _clean_edges(frame)
        self.assertFalse(cleaned["Source"].eq("None").any())
        self.assertFalse(cleaned["Source"].eq("nan").any())

    def test_evidence_url_requires_http_or_https_host(self):
        frame = self.edges.copy()
        frame.loc[0, "Source URL"] = "javascript:alert(1)"
        with self.assertRaisesRegex(ValueError, "http"):
            _clean_edges(frame)

    def test_duplicate_edges_are_deduplicated_but_distinct_evidence_is_retained(self):
        frame = pd.concat([self.edges, self.edges.iloc[[0]], self.edges.iloc[[0]].assign(
            **{"Source URL": "https://example.com/second-source"}
        )], ignore_index=True)
        cleaned = _clean_edges(frame)
        self.assertEqual(len(cleaned), len(self.edges) + 1)


if __name__ == "__main__":
    unittest.main()
