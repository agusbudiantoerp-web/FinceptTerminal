import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from intelligence import enrich_news_frame


class NewsFeedSanitizationTests(unittest.TestCase):
    def test_rejects_non_http_article_links(self):
        frame = pd.DataFrame([
            {"Headline": "Valid", "URL": "https://example.com/story"},
            {"Headline": "Script URL", "URL": "javascript:alert(1)"},
            {"Headline": "Relative URL", "URL": "/article/123"},
        ])
        result = enrich_news_frame(frame)
        self.assertEqual(result.loc[result["Headline"] == "Valid", "URL"].iloc[0], "https://example.com/story")
        self.assertEqual(result.loc[result["Headline"] == "Script URL", "URL"].iloc[0], "")
        self.assertEqual(result.loc[result["Headline"] == "Relative URL", "URL"].iloc[0], "")

    def test_bounds_untrusted_feed_text_fields(self):
        frame = pd.DataFrame([{
            "Headline": "H" * 1200, "URL": "https://example.com/" + "x" * 2100,
            "Publisher": "P" * 250, "Source": "S" * 150, "Published": "D" * 150,
        }])
        result = enrich_news_frame(frame)
        row = result.iloc[0]
        self.assertEqual(len(row["Headline"]), 1000)
        self.assertEqual(len(row["URL"]), 2048)
        self.assertEqual(len(row["Publisher"]), 200)
        self.assertEqual(len(row["Source"]), 100)
        self.assertEqual(len(row["Published"]), 100)

    def test_deduplicates_by_safe_url_and_headline_fallback(self):
        frame = pd.DataFrame([
            {"Headline": "Same", "URL": "javascript:bad"},
            {"Headline": " same ", "URL": "https://example.com/a"},
        ])
        result = enrich_news_frame(frame)
        self.assertEqual(len(result), 1)


if __name__ == "__main__":
    unittest.main()
