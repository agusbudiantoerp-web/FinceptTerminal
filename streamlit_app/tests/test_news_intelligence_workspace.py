import unittest
from unittest.mock import patch

import pandas as pd

from streamlit_app import news_intelligence_workspace as news


class NewsIntelligenceWorkspaceTests(unittest.TestCase):
    def test_normalize_watch_tickers_deduplicates_and_rejects_bad_symbols(self):
        self.assertEqual(
            news.normalize_watch_tickers(" bbca.jk, AAPL, BBCA.JK, BAD TICKER, X/Y, BTC-USD "),
            ["BBCA.JK", "AAPL", "BTC-USD"],
        )

    def test_normalize_watch_tickers_enforces_limit_and_max_items(self):
        self.assertEqual(news.normalize_watch_tickers("A,B,C", max_items=2), ["A", "B"])
        with self.assertRaisesRegex(ValueError, "integer"):
            news.normalize_watch_tickers("A", max_items=True)

    def test_collect_survives_one_provider_failure(self):
        expected = pd.DataFrame([{
            "Headline": "Central bank holds rates", "URL": "https://example.com/a",
            "Publisher": "Example", "Source": "GDELT", "Published": "2026-12-12T10:00:00Z"
        }])
        with patch.object(news, "_gdelt_headlines", side_effect=RuntimeError("offline")), \
             patch.object(news, "_google_news_rss", return_value=expected):
            result = news._collect("central bank", 10)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["Headline"], "Central bank holds rates")

    def test_collect_rejects_invalid_limits_and_empty_query(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            news._collect("markets", True)
        self.assertTrue(news._collect("  ", 10).empty)

    def test_collect_sorts_publication_dates_chronologically(self):
        frame = pd.DataFrame([
            {"Headline": "Older story", "URL": "https://example.com/old", "Published": "2026-01-01T00:00:00Z"},
            {"Headline": "Newer story", "URL": "https://example.com/new", "Published": "2026-12-01T00:00:00Z"},
        ])
        with patch.object(news, "_gdelt_headlines", return_value=frame), \
             patch.object(news, "_google_news_rss", return_value=pd.DataFrame()):
            result = news._collect("markets", 10)
        self.assertEqual(result.iloc[0]["Headline"], "Newer story")

    def test_safe_return_pct_rejects_nonpositive_prices_and_insufficient_history(self):
        self.assertIsNone(news._safe_return_pct(pd.Series([100.0]), 1))
        self.assertIsNone(news._safe_return_pct(pd.Series([0.0, 100.0]), 1))
        self.assertAlmostEqual(news._safe_return_pct(pd.Series([100.0, 110.0]), 1), 10.0)

    def test_safe_return_pct_does_not_emit_infinite_result(self):
        result = news._safe_return_pct(pd.Series([1e-308, 1e308]), 1)
        self.assertTrue(result is None or abs(result) != float("inf"))

    def test_news_event_impact_calculates_benchmark_relative_window_return(self):
        dates = pd.bdate_range("2026-01-01", periods=40, tz="UTC")
        ticker_prices = pd.Series([100.0 + i for i in range(40)], index=dates)
        benchmark = pd.Series([100.0] * 40, index=dates)
        event = pd.DataFrame([{"Headline": "Issuer reports strong results", "Published": dates[20].isoformat(), "Matched ticker": "TEST"}])
        result = news.build_news_event_impact(event, {"TEST": ticker_prices}, benchmark, 5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["Ticker"], "TEST")
        self.assertAlmostEqual(result.iloc[0]["Ticker return %"], (125.0 / 119.0 - 1.0) * 100.0)
        self.assertAlmostEqual(result.iloc[0]["Benchmark return %"], 0.0)
        self.assertAlmostEqual(result.iloc[0]["Active return (pp)"], result.iloc[0]["Ticker return %"])

    def test_news_event_impact_skips_events_without_complete_window(self):
        dates = pd.bdate_range("2026-01-01", periods=10, tz="UTC")
        prices = pd.Series([100.0 + i for i in range(10)], index=dates)
        event = pd.DataFrame([{"Headline": "Late event", "Published": dates[-1].isoformat(), "Matched ticker": "TEST"}])
        result = news.build_news_event_impact(event, {"TEST": prices}, prices, 5)
        self.assertTrue(result.empty)

    def test_news_event_impact_validates_window_and_schema(self):
        with self.assertRaises(ValueError):
            news.build_news_event_impact(pd.DataFrame(), {}, pd.Series(dtype=float), 0)
        with self.assertRaises(ValueError):
            news.build_news_event_impact(pd.DataFrame(), {}, pd.Series(dtype=float), 5)


    def test_event_impact_summary_aggregates_ticker_outcomes(self):
        frame = pd.DataFrame([
            {"Ticker": "TEST", "Ticker return %": 4.0, "Benchmark return %": 1.0, "Active return (pp)": 3.0},
            {"Ticker": "TEST", "Ticker return %": -2.0, "Benchmark return %": 0.0, "Active return (pp)": -2.0},
            {"Ticker": "ABC", "Ticker return %": 1.0, "Benchmark return %": 2.0, "Active return (pp)": -1.0},
        ])
        result = news.summarize_news_event_impact(frame).set_index("Ticker")
        self.assertEqual(int(result.loc["TEST", "Events"]), 2)
        self.assertAlmostEqual(result.loc["TEST", "Mean ticker return %"], 1.0)
        self.assertAlmostEqual(result.loc["TEST", "Positive event rate %"], 50.0)
        self.assertAlmostEqual(result.loc["TEST", "Benchmark outperformance rate %"], 50.0)
        self.assertAlmostEqual(result.loc["ABC", "Mean active return (pp)"], -1.0)

    def test_event_impact_summary_empty_and_invalid_values(self):
        self.assertTrue(news.summarize_news_event_impact(pd.DataFrame(columns=[
            "Ticker", "Ticker return %", "Benchmark return %", "Active return (pp)"
        ])).empty)
        bad = pd.DataFrame([{"Ticker": "X", "Ticker return %": float("inf"),
                             "Benchmark return %": 0.0, "Active return (pp)": 0.0}])
        with self.assertRaises(ValueError):
            news.summarize_news_event_impact(bad)
        with self.assertRaises(ValueError):
            news.summarize_news_event_impact(pd.DataFrame())

if __name__ == "__main__":
    unittest.main()
