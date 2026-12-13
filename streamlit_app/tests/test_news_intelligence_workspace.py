import pandas as pd
import pytest

from streamlit_app import news_intelligence_workspace as news


def test_normalize_watch_tickers_deduplicates_and_rejects_bad_symbols():
    assert news.normalize_watch_tickers(" bbca.jk, AAPL, BBCA.JK, BAD TICKER, X/Y, BTC-USD ") == [
        "BBCA.JK", "AAPL", "BTC-USD"
    ]


def test_normalize_watch_tickers_enforces_limit_and_max_items():
    assert news.normalize_watch_tickers("A,B,C", max_items=2) == ["A", "B"]
    with pytest.raises(ValueError, match="integer"):
        news.normalize_watch_tickers("A", max_items=True)


def test_collect_survives_one_provider_failure(monkeypatch):
    expected = pd.DataFrame([{
        "Headline": "Central bank holds rates", "URL": "https://example.com/a",
        "Publisher": "Example", "Source": "GDELT", "Published": "2026-12-12T10:00:00Z"
    }])
    monkeypatch.setattr(news, "_gdelt_headlines", lambda query, limit: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(news, "_google_news_rss", lambda query, limit: expected)
    result = news._collect("central bank", 10)
    assert len(result) == 1
    assert result.iloc[0]["Headline"] == "Central bank holds rates"


def test_collect_rejects_invalid_limits_and_empty_query():
    with pytest.raises(ValueError, match="integer"):
        news._collect("markets", True)
    assert news._collect("  ", 10).empty


def test_collect_sorts_publication_dates_chronologically(monkeypatch):
    frame = pd.DataFrame([
        {"Headline": "Older story", "URL": "https://example.com/old", "Published": "2026-01-01T00:00:00Z"},
        {"Headline": "Newer story", "URL": "https://example.com/new", "Published": "2026-12-01T00:00:00Z"},
    ])
    monkeypatch.setattr(news, "_gdelt_headlines", lambda query, limit: frame)
    monkeypatch.setattr(news, "_google_news_rss", lambda query, limit: pd.DataFrame())
    result = news._collect("markets", 10)
    assert result.iloc[0]["Headline"] == "Newer story"


def test_safe_return_pct_rejects_nonpositive_prices_and_insufficient_history():
    assert news._safe_return_pct(pd.Series([100.0]), 1) is None
    assert news._safe_return_pct(pd.Series([0.0, 100.0]), 1) is None
    assert news._safe_return_pct(pd.Series([100.0, 110.0]), 1) == pytest.approx(10.0)


def test_safe_return_pct_does_not_emit_infinite_result():
    result = news._safe_return_pct(pd.Series([1e-308, 1e308]), 1)
    assert result is None or abs(result) != float("inf")
