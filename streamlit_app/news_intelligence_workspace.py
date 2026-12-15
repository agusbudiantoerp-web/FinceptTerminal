from __future__ import annotations

import re
import math

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from .news_alert_store import add_news_alert_rule, evaluate_news_alert_rules, list_news_alert_events, list_news_alert_rules, remove_news_alert_rule, set_news_alert_enabled, set_news_alert_match_mode, set_news_alert_events_acknowledged
except ImportError:
    from news_alert_store import add_news_alert_rule, evaluate_news_alert_rules, list_news_alert_events, list_news_alert_rules, remove_news_alert_rule, set_news_alert_enabled, set_news_alert_match_mode, set_news_alert_events_acknowledged

try:
    from .intelligence import _gdelt_headlines, _google_news_rss, enrich_news_frame
except ImportError:
    from intelligence import _gdelt_headlines, _google_news_rss, enrich_news_frame


def normalize_watch_tickers(raw: str, max_items: int = 12) -> list[str]:
    if isinstance(max_items, bool) or not isinstance(max_items, int) or not 1 <= max_items <= 50:
        raise ValueError("Batas ticker harus integer antara 1 dan 50.")
    seen: set[str] = set()
    tickers: list[str] = []
    for token in str(raw or "").split(","):
        ticker = token.strip().upper()
        if not ticker:
            continue
        if len(ticker) > 32 or not re.fullmatch(r"[A-Z0-9.^=_-]+", ticker):
            continue
        if ticker not in seen:
            seen.add(ticker)
            tickers.append(ticker)
        if len(tickers) >= max_items:
            break
    return tickers


def _collect(query: str, limit: int) -> pd.DataFrame:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("Batas headline harus integer antara 1 dan 100.")
    query = str(query or "").strip()
    if not query:
        return pd.DataFrame()
    frames = []
    # A failing provider must not suppress the other independent news source.
    for provider in (_gdelt_headlines, _google_news_rss):
        try:
            frame = provider(query, limit)
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                frames.append(frame.copy())
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    combined = enrich_news_frame(pd.concat(frames, ignore_index=True))
    if combined.empty:
        return combined
    combined["_published_sort"] = pd.to_datetime(combined["Published"], errors="coerce", utc=True)
    combined = combined.sort_values("_published_sort", ascending=False, na_position="last")
    return combined.drop(columns=["_published_sort"]).head(limit).reset_index(drop=True)


def _safe_return_pct(prices: pd.Series, periods: int) -> float | None:
    values = pd.to_numeric(prices, errors="coerce").dropna()
    if len(values) <= periods:
        return None
    start, end = float(values.iloc[-(periods + 1)]), float(values.iloc[-1])
    if not (pd.notna(start) and pd.notna(end)) or start <= 0 or end <= 0:
        return None
    result = (end / start - 1.0) * 100.0
    return float(result) if pd.notna(result) and abs(result) != float("inf") else None


def build_news_event_impact(
    news: pd.DataFrame,
    price_histories: dict[str, pd.Series],
    benchmark_prices: pd.Series,
    event_window_sessions: int = 5,
) -> pd.DataFrame:
    """Measure descriptive ticker and benchmark returns around matched news dates.

    The event date is mapped to the first available trading session on/after
    the publication date. Returns run from the prior close through the event
    window end; active return is the difference of compounded simple returns.
    Overlapping events are retained and are not independent observations.
    """
    if isinstance(event_window_sessions, bool) or not isinstance(event_window_sessions, int) or not 1 <= event_window_sessions <= 20:
        raise ValueError("event_window_sessions must be an integer from 1 to 20")
    required = {"Headline", "Published", "Matched ticker"}
    if not isinstance(news, pd.DataFrame) or not required.issubset(news.columns):
        raise ValueError("news requires Headline, Published and Matched ticker columns")
    def clean_prices(series: pd.Series) -> pd.Series:
        if not isinstance(series, pd.Series):
            raise ValueError("Price histories must be pandas Series")
        values = pd.to_numeric(series, errors="coerce")
        index = pd.to_datetime(values.index, errors="coerce", utc=True)
        clean = pd.Series(values.to_numpy(dtype=float), index=index).dropna()
        clean = clean[clean.index.notna() & clean.gt(0)]
        return clean[~clean.index.duplicated(keep="last")].sort_index()
    benchmark = clean_prices(benchmark_prices)
    if benchmark.empty:
        return pd.DataFrame(columns=["Ticker", "Headline", "Published", "Event session", "Ticker return %", "Benchmark return %", "Active return (pp)", "Observations"])
    rows = []
    for _, event in news.iterrows():
        ticker = str(event.get("Matched ticker", "") or "").strip().upper()
        headline = str(event.get("Headline", "") or "").strip()
        published = pd.to_datetime(event.get("Published"), errors="coerce", utc=True)
        if not ticker or not headline or pd.isna(published) or ticker not in price_histories:
            continue
        prices = clean_prices(price_histories[ticker])
        common = prices.index.intersection(benchmark.index)
        if len(common) < event_window_sessions + 2:
            continue
        prices, bench = prices.loc[common], benchmark.loc[common]
        event_pos = int(common.searchsorted(published, side="left"))
        end_pos = event_pos + event_window_sessions
        if event_pos < 1 or end_pos >= len(common):
            continue
        start_ticker, end_ticker = float(prices.iloc[event_pos - 1]), float(prices.iloc[end_pos])
        start_bench, end_bench = float(bench.iloc[event_pos - 1]), float(bench.iloc[end_pos])
        ticker_return = (end_ticker / start_ticker - 1.0) * 100.0
        benchmark_return = (end_bench / start_bench - 1.0) * 100.0
        if not all(math.isfinite(x) for x in (ticker_return, benchmark_return)):
            continue
        rows.append({
            "Ticker": ticker, "Headline": headline, "Published": published.isoformat(),
            "Event session": common[event_pos].isoformat(), "Ticker return %": ticker_return,
            "Benchmark return %": benchmark_return, "Active return (pp)": ticker_return - benchmark_return,
            "Observations": event_window_sessions + 1,
        })
    return pd.DataFrame(rows)

def summarize_news_event_impact(event_impact: pd.DataFrame) -> pd.DataFrame:
    """Aggregate descriptive event-window returns by ticker; no causal inference."""
    required = {"Ticker", "Ticker return %", "Benchmark return %", "Active return (pp)"}
    if not isinstance(event_impact, pd.DataFrame) or not required.issubset(event_impact.columns):
        raise ValueError("event_impact requires ticker, ticker return, benchmark return and active return columns")
    if event_impact.empty:
        return pd.DataFrame(columns=[
            "Ticker", "Events", "Mean ticker return %", "Median ticker return %",
            "Positive event rate %", "Mean benchmark return %",
            "Mean active return (pp)", "Benchmark outperformance rate %",
            "Active return standard deviation (pp)",
        ])
    frame = event_impact[list(required)].copy()
    frame["Ticker"] = frame["Ticker"].astype(str).str.strip().str.upper()
    if frame["Ticker"].eq("").any():
        raise ValueError("Ticker values cannot be empty")
    numeric = ["Ticker return %", "Benchmark return %", "Active return (pp)"]
    for column in numeric:
        raw = frame[column]
        if raw.map(lambda value: isinstance(value, (bool,))).any():
            raise ValueError(f"{column} must contain finite numeric values")
        frame[column] = pd.to_numeric(raw, errors="coerce")
        if frame[column].isna().any() or not frame[column].map(math.isfinite).all():
            raise ValueError(f"{column} must contain finite numeric values")
    grouped = frame.groupby("Ticker", sort=True)
    summary = grouped.agg(
        Events=("Ticker return %", "size"),
        **{
            "Mean ticker return %": ("Ticker return %", "mean"),
            "Median ticker return %": ("Ticker return %", "median"),
            "Mean benchmark return %": ("Benchmark return %", "mean"),
            "Mean active return (pp)": ("Active return (pp)", "mean"),
            "Active return standard deviation (pp)": ("Active return (pp)", "std"),
        },
    ).reset_index()
    positive = grouped["Ticker return %"].apply(lambda values: float(values.gt(0).mean() * 100))
    outperform = grouped["Active return (pp)"].apply(lambda values: float(values.gt(0).mean() * 100))
    summary["Positive event rate %"] = summary["Ticker"].map(positive)
    summary["Benchmark outperformance rate %"] = summary["Ticker"].map(outperform)
    summary["Active return standard deviation (pp)"] = summary["Active return standard deviation (pp)"].fillna(0.0)
    return summary[
        ["Ticker", "Events", "Mean ticker return %", "Median ticker return %",
         "Positive event rate %", "Mean benchmark return %",
         "Mean active return (pp)", "Benchmark outperformance rate %",
         "Active return standard deviation (pp)"]
    ]


def news_workspace_page(history, close_series, fmt):
    st.title("NEWS & INTELLIGENCE WORKSPACE")
    st.caption("Unified headline wire · ticker watch · sentiment and event clustering · refresh-based alerts")
    left, mid, right = st.columns([2, 1, 1])
    with left:
        query = st.text_input("Global search / entities / sectors", "Indonesia equities OR global markets", key="niw_query")
    with mid:
        region = st.selectbox("Region", ["Global", "Indonesia", "United States", "China", "Australia"], key="niw_region")
    with right:
        limit = st.selectbox("Headline limit", [20, 40, 60, 100], index=1, key="niw_limit")
    region_suffix = {"Global": "", "Indonesia": " Indonesia OR IDX OR Jakarta OR rupiah OR BI",
                     "United States": " United States OR Federal Reserve OR Wall Street",
                     "China": " China OR PBOC OR yuan", "Australia": " Australia OR RBA OR ASX"}[region]
    tickers_raw = st.text_input("Ticker watch (comma-separated)", "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, AAPL, MSFT, NVDA", key="niw_tickers")
    tickers = normalize_watch_tickers(tickers_raw)
    col_a, col_b = st.columns([1, 4])
    with col_a:
        refresh = st.button("↻ REFRESH NEWS WIRE", type="primary", key="niw_refresh", use_container_width=True)
    with col_b:
        st.caption("Sources: GDELT and Google News RSS. Results depend on provider availability; sentiment is explainable headline lexicon, not AI probability.")
    if refresh:
        with st.spinner("Collecting global headlines and ticker-specific coverage…"):
            broad = _collect(f"({query}) {region_suffix}", limit)
            ticker_frames = []
            for ticker in tickers:
                part = _collect(f'"{ticker}" {region_suffix}', min(12, limit))
                if not part.empty:
                    part["Matched ticker"] = ticker
                    ticker_frames.append(part)
            if not broad.empty:
                broad["Matched ticker"] = ""
            frames = [x for x in [broad, *ticker_frames] if not x.empty]
            result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if not result.empty:
                result = enrich_news_frame(result)
                result["_published_sort"] = pd.to_datetime(result["Published"], errors="coerce", utc=True)
                result = result.sort_values("_published_sort", ascending=False, na_position="last")
                result = result.drop(columns=["_published_sort"]).head(limit * 2)
            st.session_state["niw_news"] = result.reset_index(drop=True)
            st.session_state["niw_refreshed"] = pd.Timestamp.utcnow().isoformat()
    frame = st.session_state.get("niw_news", pd.DataFrame())
    if frame.empty:
        st.info("Belum ada hasil. Tekan REFRESH NEWS WIRE untuk mengambil berita terbaru.")
        return
    positive = int(frame["Sentiment"].eq("Positive").sum())
    negative = int(frame["Sentiment"].eq("Negative").sum())
    neutral = int(frame["Sentiment"].eq("Neutral / mixed").sum())
    metrics = st.columns(5)
    for col, label, value in zip(metrics, ["HEADLINES", "PUBLISHERS", "POSITIVE", "NEUTRAL / MIXED", "NEGATIVE"],
                                 [len(frame), frame["Publisher"].replace("", pd.NA).nunique(), positive, neutral, negative]):
        col.metric(label, f"{value:,}")
    st.caption(f"Last refresh: {st.session_state.get('niw_refreshed', '—')} · No continuous polling or push notification.")
    tab_wire, tab_sent, tab_ticker, tab_alerts = st.tabs(["News Wire", "Sentiment & Events", "Ticker Context", "Alert Rules"])
    with tab_wire:
        source_options = sorted(frame["Source"].dropna().unique())
        selected_sources = st.multiselect("Sources", source_options, default=source_options, key="niw_sources")
        sentiment_options = ["Positive", "Neutral / mixed", "Negative"]
        selected_sentiments = st.multiselect("Sentiment", sentiment_options, default=sentiment_options, key="niw_sentiments")
        view = frame[frame["Source"].isin(selected_sources) & frame["Sentiment"].isin(selected_sentiments)].copy()
        st.dataframe(view, use_container_width=True, hide_index=True, height=520,
                     column_config={"URL": st.column_config.LinkColumn("Article", display_text="Open source"),
                                    "Headline": st.column_config.TextColumn("Headline", width="large")})
        st.download_button("EXPORT NEWS CSV", view.to_csv(index=False).encode("utf-8"), "ulil_news_workspace.csv", "text/csv")
    with tab_sent:
        a, b = st.columns(2)
        sentiment_counts = frame["Sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Headlines")
        themes = frame["Event themes"].fillna("Unclassified").str.split(", ").explode().value_counts().rename_axis("Theme").reset_index(name="Headlines")
        with a:
            st.plotly_chart(px.pie(sentiment_counts, names="Sentiment", values="Headlines", hole=.45,
                                   title="Headline sentiment mix", template="plotly_dark"), use_container_width=True)
        with b:
            st.plotly_chart(px.bar(themes.head(12), x="Headlines", y="Theme", orientation="h",
                                   title="Event taxonomy", template="plotly_dark"), use_container_width=True)
        st.dataframe(frame.groupby(["Event themes", "Sentiment"], dropna=False).size().rename("Headlines").reset_index(),
                     use_container_width=True, hide_index=True)
    with tab_ticker:
        st.caption("Price movement is shown as contemporaneous market context only. It does not establish that a headline caused the move.")
        rows = []
        event_price_histories = {}
        for ticker in tickers:
            matched = frame[frame.get("Matched ticker", pd.Series("", index=frame.index)).eq(ticker)]
            prices = close_series(history(ticker, "1y"))
            event_price_histories[ticker] = prices
            daily = _safe_return_pct(prices, 1)
            week = _safe_return_pct(prices, 5)
            rows.append({"Ticker": ticker, "Headlines": len(matched), "Positive": int(matched["Sentiment"].eq("Positive").sum()),
                         "Negative": int(matched["Sentiment"].eq("Negative").sum()), "Latest daily move %": daily,
                         "Approx. 5-session move %": week})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                     column_config={"Latest daily move %": st.column_config.NumberColumn(format="%+.2f%%"),
                                    "Approx. 5-session move %": st.column_config.NumberColumn(format="%+.2f%%")})
        for ticker in tickers:
            matched = frame[frame.get("Matched ticker", pd.Series("", index=frame.index)).eq(ticker)]
            if not matched.empty:
                with st.expander(f"{ticker} · {len(matched)} matched headlines"):
                    st.dataframe(matched[["Headline", "Publisher", "Published", "Sentiment", "Event themes", "URL"]],
                                 use_container_width=True, hide_index=True,
                                 column_config={"URL": st.column_config.LinkColumn("Article", display_text="Open")})
        st.divider()
        st.subheader("News event impact — benchmark-relative")
        benchmark_symbol = st.text_input("Benchmark symbol", "^JKSE", key="niw_event_benchmark").strip().upper()
        event_window = st.slider("Trading sessions after event", 1, 20, 5, key="niw_event_window")
        if benchmark_symbol:
            benchmark_prices = close_series(history(benchmark_symbol, "1y"))
            event_impact = build_news_event_impact(frame, event_price_histories, benchmark_prices, event_window)
            if event_impact.empty:
                st.info("Insufficient aligned price history or no matched ticker events for this event window.")
            else:
                st.metric("MATCHED NEWS EVENTS", f"{len(event_impact):,}")
                event_summary = summarize_news_event_impact(event_impact)
                st.subheader("Ticker-level event response diagnostics")
                st.dataframe(event_summary, use_container_width=True, hide_index=True)
                st.download_button("EXPORT TICKER EVENT SUMMARY CSV", event_summary.to_csv(index=False).encode("utf-8"),
                                   "ulil_news_event_impact_summary.csv", "text/csv", key="niw_event_summary_export")
                st.subheader("Individual event observations")
                st.dataframe(event_impact, use_container_width=True, hide_index=True)
                st.download_button("EXPORT NEWS EVENT IMPACT CSV", event_impact.to_csv(index=False).encode("utf-8"), "ulil_news_event_impact.csv", "text/csv")
        st.caption("Descriptive event-window price context only: first trading session on/after publication date, prior-close baseline, and benchmark-relative compounded return difference. Overlapping headlines are not independent; this is not causal attribution.")
    with tab_alerts:
        st.caption("Persistent SQLite keyword rules scan headline, summary, description, publisher/source, matched ticker and event themes. Evaluation is user-triggered; no background polling or push delivery.")
        import os
        alert_db = os.environ.get("ULIL_NEWS_ALERT_DB", ".ulil_news/news_alerts.sqlite3")
        with st.form("niw_add_persistent_alert_form"):
            new_keyword = st.text_input("New keyword / phrase", placeholder="central bank, downgrade, sanctions", max_chars=100)
            match_mode_label = st.selectbox(
                "Matching mode", ["Phrase contains", "Whole word / phrase"],
                help="Phrase contains finds the text anywhere. Whole word / phrase avoids partial-word matches.",
            )
            match_mode = "phrase" if match_mode_label == "Phrase contains" else "whole_word"
            add_rule = st.form_submit_button("SAVE ALERT RULE", type="primary")
        if add_rule:
            try:
                add_news_alert_rule(new_keyword, alert_db, match_mode=match_mode)
                st.success("Alert rule saved.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if st.button("EVALUATE RULES AGAINST LOADED HEADLINES", key="niw_eval_persistent_alerts", use_container_width=True):
            try:
                matches = evaluate_news_alert_rules(frame, alert_db)
                st.success(f"{len(matches)} new matching alert event(s) recorded.")
            except ValueError as exc:
                st.error(str(exc))
        rules = list_news_alert_rules(alert_db)
        if not rules.empty:
            st.dataframe(rules, use_container_width=True, hide_index=True)
            with st.form("niw_manage_alert_rule_form"):
                selected_rule = st.selectbox("Rule ID", rules["Rule ID"].tolist())
                selected_row = rules.loc[rules["Rule ID"] == selected_rule].iloc[0]
                enabled = st.checkbox("Rule enabled", value=bool(selected_row["Enabled"]))
                current_mode = str(selected_row["Match Mode"])
                mode_label = st.selectbox(
                    "Matching mode",
                    ["Phrase contains", "Whole word / phrase"],
                    index=0 if current_mode == "phrase" else 1,
                    key="niw_edit_alert_match_mode",
                )
                updated_mode = "phrase" if mode_label == "Phrase contains" else "whole_word"
                col1, col2 = st.columns(2)
                save_rule = col1.form_submit_button("SAVE RULE SETTINGS")
                delete_rule = col2.form_submit_button("DELETE RULE")
            if save_rule:
                set_news_alert_enabled(int(selected_rule), bool(enabled), alert_db)
                set_news_alert_match_mode(int(selected_rule), updated_mode, alert_db)
                st.success("Alert rule settings updated.")
                st.rerun()
            if delete_rule:
                remove_news_alert_rule(int(selected_rule), alert_db)
                st.rerun()
        events = list_news_alert_events(db_path=alert_db)
        if not events.empty:
            st.subheader("Persistent matched headline history")
            pending_count = int(events["Acknowledged"].eq(0).sum())
            acknowledged_count = int(events["Acknowledged"].eq(1).sum())
            m1, m2 = st.columns(2)
            m1.metric("NEEDS FOLLOW-UP", f"{pending_count:,}")
            m2.metric("ACKNOWLEDGED", f"{acknowledged_count:,}")
            event_status = st.selectbox("History filter", ["All events", "Needs follow-up", "Acknowledged"], key="niw_alert_event_status")
            visible_events = events if event_status == "All events" else events[events["Acknowledged"].eq(0 if event_status == "Needs follow-up" else 1)]
            st.caption(f"Showing {len(visible_events):,} of {len(events):,} stored alert events.")
            st.dataframe(visible_events, use_container_width=True, hide_index=True, column_config={"URL": st.column_config.LinkColumn("Article", display_text="Open"), "Acknowledged": st.column_config.CheckboxColumn("Acknowledged")})
            with st.form("niw_alert_event_ack_form"):
                event_ids = st.multiselect("Alert event IDs", visible_events["Event ID"].astype(int).tolist(), key="niw_ack_event_ids")
                ack_col, reopen_col = st.columns(2)
                acknowledge = ack_col.form_submit_button("ACKNOWLEDGE SELECTED")
                reopen = reopen_col.form_submit_button("REOPEN SELECTED")
            if acknowledge or reopen:
                try:
                    changed = set_news_alert_events_acknowledged(event_ids, bool(acknowledge), alert_db)
                    st.success(f"{changed} alert event(s) updated.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            st.download_button("EXPORT NEWS ALERT HISTORY CSV", visible_events.to_csv(index=False).encode("utf-8"), "ulil_news_alert_history.csv", "text/csv")
        st.caption("SQLite uses ULIL_NEWS_ALERT_DB or .ulil_news. Cloud filesystems may be ephemeral without persistent storage.")
    st.caption("News content remains with its publisher. Headlines may be syndicated, stale or incomplete. Sentiment tags are lexical heuristics; ticker matching is query-based, and market returns are not causal attribution.")
