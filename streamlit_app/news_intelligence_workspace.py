from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from intelligence import _gdelt_headlines, _google_news_rss, enrich_news_frame


def _collect(query: str, limit: int) -> pd.DataFrame:
    frames = [_gdelt_headlines(query, limit), _google_news_rss(query, limit)]
    valid = [frame for frame in frames if frame is not None and not frame.empty]
    if not valid:
        return pd.DataFrame()
    return enrich_news_frame(pd.concat(valid, ignore_index=True)).sort_values(
        "Published", ascending=False, na_position="last"
    ).head(limit).reset_index(drop=True)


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
    tickers = list(dict.fromkeys(x.strip().upper() for x in tickers_raw.split(",") if x.strip()))[:12]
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
                result = result.drop_duplicates(subset=["URL"] if result["URL"].fillna("").astype(str).str.strip().ne("").any() else ["Headline"])
                result = result.sort_values("Published", ascending=False, na_position="last").head(limit * 2)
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
        for ticker in tickers:
            matched = frame[frame.get("Matched ticker", pd.Series("", index=frame.index)).eq(ticker)]
            prices = close_series(history(ticker, "1mo"))
            daily = float(prices.pct_change().iloc[-1] * 100) if len(prices) > 1 else None
            week = float((prices.iloc[-1] / prices.iloc[-6] - 1) * 100) if len(prices) > 5 else None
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
    with tab_alerts:
        st.caption("Rules are evaluated against the currently loaded headlines when the page is rerun. They are not background monitoring.")
        keywords = st.text_input("Alert keywords (comma-separated)", "default, downgrade, investigation, sanctions, rate hike, earnings miss", key="niw_alert_terms")
        terms = [x.strip().casefold() for x in keywords.split(",") if x.strip()]
        if terms:
            hits = frame[frame["Headline"].str.casefold().apply(lambda headline: any(term in headline for term in terms))]
            if hits.empty:
                st.success("No matching headline in the current loaded set.")
            else:
                st.warning(f"{len(hits)} matching headlines in current loaded set.")
                st.dataframe(hits, use_container_width=True, hide_index=True,
                             column_config={"URL": st.column_config.LinkColumn("Article", display_text="Open")})
    st.caption("News content remains with its publisher. Headlines may be syndicated, stale or incomplete. Sentiment tags are lexical heuristics; ticker matching is query-based, and market returns are not causal attribution.")
