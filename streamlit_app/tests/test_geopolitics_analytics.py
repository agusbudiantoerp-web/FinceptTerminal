import unittest

import pandas as pd

from streamlit_app.geopolitics_analytics import build_geopolitical_attention, normalize_gdelt_articles


class GeopoliticsAnalyticsTests(unittest.TestCase):
    def test_normalizes_valid_rows_and_rejects_invalid_urls(self):
        frame = pd.DataFrame([
            {"Title": "Shipping disruption in Red Sea", "Source": "News.Example", "Published": "2026-12-13T10:00:00Z", "Country": "us", "URL": "https://news.example/a"},
            {"Title": "Unsafe link", "URL": "javascript:alert(1)"},
            {"Title": "", "URL": "https://news.example/empty"},
        ])
        result = normalize_gdelt_articles(frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["Source"], "news.example")
        self.assertEqual(result.iloc[0]["Country"], "US")
        self.assertEqual(result.iloc[0]["Topic"], "Conflict & security" if "security" in result.iloc[0]["Title"].casefold() else "Maritime & chokepoints")

    def test_duplicate_urls_are_deduplicated(self):
        frame = pd.DataFrame([
            {"Title": "Oil tanker shipping", "URL": "https://example.com/story"},
            {"Title": "Oil tanker shipping updated", "URL": "https://example.com/story"},
        ])
        self.assertEqual(len(normalize_gdelt_articles(frame)), 1)

    def test_attention_metrics_are_descriptive_and_reconcile(self):
        frame = pd.DataFrame([
            {"Title": "Military security talks", "Source": "a.example", "Published": "2026-12-12", "Country": "US", "URL": "https://a.example/1"},
            {"Title": "Oil tanker shipping route", "Source": "b.example", "Published": "2026-12-13", "Country": "GB", "URL": "https://b.example/2"},
            {"Title": "Trade sanctions policy", "Source": "a.example", "Published": "bad-date", "Country": "US", "URL": "https://a.example/3"},
        ])
        result = build_geopolitical_attention(frame)
        self.assertEqual(result["total_articles"], 3)
        self.assertEqual(result["unique_sources"], 2)
        self.assertEqual(result["unique_countries"], 2)
        self.assertAlmostEqual(result["dated_share_pct"], 200 / 3)
        self.assertEqual(int(result["topic_counts"]["Articles"].sum()), 3)
        self.assertAlmostEqual(result["source_hhi"], (2 / 3) ** 2 * 10000 + (1 / 3) ** 2 * 10000)

    def test_empty_input_returns_stable_empty_outputs(self):
        result = build_geopolitical_attention(pd.DataFrame())
        self.assertEqual(result["total_articles"], 0)
        self.assertTrue(result["daily_counts"].empty)
        self.assertEqual(result["source_hhi"], 0.0)

    def test_non_dataframe_input_is_rejected(self):
        with self.assertRaises(TypeError):
            normalize_gdelt_articles([{"Title": "x"}])


if __name__ == "__main__":
    unittest.main()
