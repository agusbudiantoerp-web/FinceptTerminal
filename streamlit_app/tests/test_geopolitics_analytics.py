import unittest

import pandas as pd

from streamlit_app.geopolitics_analytics import build_geopolitical_attention, cluster_cross_source_headlines, normalize_gdelt_articles, summarize_geopolitical_geography, summarize_media_attention_trends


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


    def test_country_attention_concentration_and_topic_matrix_reconcile(self):
        frame = pd.DataFrame([
            {"Title": "Military security talks", "Country": "US", "URL": "https://a.example/1"},
            {"Title": "Oil tanker shipping", "Country": "us", "URL": "https://a.example/2"},
            {"Title": "Trade sanctions policy", "Country": "GB", "URL": "https://b.example/1"},
            {"Title": "Energy pipeline update", "Country": "", "URL": "https://c.example/1"},
        ])
        result = summarize_geopolitical_geography(frame)
        self.assertEqual(result["tagged_articles"], 3)
        self.assertEqual(result["untagged_articles"], 1)
        self.assertEqual(result["unique_countries"], 2)
        self.assertAlmostEqual(result["country_hhi"], (2 / 3) ** 2 * 10000 + (1 / 3) ** 2 * 10000)
        self.assertAlmostEqual(result["top_three_country_share_pct"], 100.0)
        self.assertEqual(int(result["country_counts"]["Articles"].sum()), 3)
        self.assertEqual(int(result["topic_mix"].iloc[:, 1:].to_numpy().sum()), 3)

    def test_country_attention_empty_and_invalid_input(self):
        result = summarize_geopolitical_geography(pd.DataFrame())
        self.assertEqual(result["tagged_articles"], 0)
        self.assertEqual(result["country_hhi"], 0.0)
        self.assertEqual(result["top_three_country_share_pct"], 0.0)
        with self.assertRaises(TypeError):
            summarize_geopolitical_geography(None)


    def test_cross_source_story_clusters_group_similar_titles_and_keep_provenance(self):
        frame = pd.DataFrame([
            {"Title": "Red Sea shipping disruption forces vessel rerouting", "Source": "a.example", "Published": "2026-12-14T08:00:00Z", "Country": "US", "URL": "https://a.example/1"},
            {"Title": "Vessel rerouting after Red Sea shipping disruption", "Source": "b.example", "Published": "2026-12-14T09:00:00Z", "Country": "GB", "URL": "https://b.example/2"},
            {"Title": "Central bank cuts interest rates unexpectedly", "Source": "c.example", "Published": "2026-12-14T10:00:00Z", "Country": "JP", "URL": "https://c.example/3"},
        ])
        result = cluster_cross_source_headlines(frame, 0.45)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["Headlines"], 2)
        self.assertEqual(result.iloc[0]["Unique sources"], 2)
        self.assertIn("a.example", result.iloc[0]["Sources"])
        self.assertIn("b.example", result.iloc[0]["Sources"])
        self.assertIn("https://a.example/1", result.iloc[0]["Original URLs"])
        self.assertAlmostEqual(result.iloc[0]["Source diversity %"], 100.0)
        self.assertGreaterEqual(result.iloc[0]["Mean pairwise title similarity %"], 45.0)
        self.assertLessEqual(result.iloc[0]["Minimum pairwise title similarity %"], result.iloc[0]["Mean pairwise title similarity %"])
        self.assertGreater(result.iloc[0]["Minimum pairwise title similarity %"], 0.0)

    def test_cross_source_story_clusters_validate_threshold_and_empty_input(self):
        self.assertTrue(cluster_cross_source_headlines(pd.DataFrame()).empty)
        for value in [True, 0.1, 1.1, "0.5"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                cluster_cross_source_headlines(pd.DataFrame(), value)

    def test_empty_input_returns_stable_empty_outputs(self):
        result = build_geopolitical_attention(pd.DataFrame())
        self.assertEqual(result["total_articles"], 0)
        self.assertTrue(result["daily_counts"].empty)
        self.assertEqual(result["source_hhi"], 0.0)

    def test_non_dataframe_input_is_rejected(self):
        with self.assertRaises(TypeError):
            normalize_gdelt_articles([{"Title": "x"}])


    def test_attention_trend_compares_equal_calendar_windows(self):
        frame = pd.DataFrame([
            {"Title": "Oil tanker shipping", "Source": "a.example", "Published": "2026-12-01T10:00:00Z", "URL": "https://a.example/1"},
            {"Title": "Trade sanctions", "Source": "b.example", "Published": "2026-12-07T10:00:00Z", "URL": "https://b.example/2"},
            {"Title": "Shipping vessel port", "Source": "c.example", "Published": "2026-12-08T10:00:00Z", "URL": "https://c.example/3"},
            {"Title": "Shipping vessel route", "Source": "c.example", "Published": "2026-12-09T10:00:00Z", "URL": "https://c.example/4"},
            {"Title": "Oil energy supply", "Source": "d.example", "Published": "2026-12-14T10:00:00Z", "URL": "https://d.example/5"},
        ])
        result = summarize_media_attention_trends(frame, window_days=7)
        self.assertEqual(result["recent_articles"], 3)
        self.assertEqual(result["prior_articles"], 2)
        self.assertAlmostEqual(result["change_pct"], 50.0)
        self.assertEqual(result["recent_sources"], 2)
        self.assertEqual(result["prior_sources"], 2)
        self.assertEqual(int(result["topic_trend"]["Recent Articles"].sum()), 3)
        self.assertEqual(int(result["topic_trend"]["Prior Articles"].sum()), 2)
        self.assertIn("Rolling Average", result["daily"].columns)

    def test_attention_trend_does_not_invent_growth_without_prior_baseline(self):
        frame = pd.DataFrame([
            {"Title": "Oil market update", "Published": "2026-12-14", "URL": "https://example.com/1"}
        ])
        result = summarize_media_attention_trends(frame, 7)
        self.assertEqual(result["recent_articles"], 1)
        self.assertEqual(result["prior_articles"], 0)
        self.assertIsNone(result["change_pct"])

    def test_attention_trend_empty_and_invalid_window(self):
        result = summarize_media_attention_trends(pd.DataFrame(), 7)
        self.assertEqual(result["dated_articles"], 0)
        self.assertIsNone(result["change_pct"])
        for window in [True, 1, 31, 7.5]:
            with self.subTest(window=window), self.assertRaises(ValueError):
                summarize_media_attention_trends(pd.DataFrame(), window)


if __name__ == "__main__":
    unittest.main()
