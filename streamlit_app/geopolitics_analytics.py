from __future__ import annotations

from urllib.parse import urlparse

import pandas as pd
import plotly.express as px
import streamlit as st

from maritime_intelligence import maritime_port_catalog_page


REQUIRED_COLUMNS = ["Title", "Source", "Published", "Language", "Country", "URL"]
TOPIC_RULES = {
    "Conflict & security": ("conflict", "attack", "military", "war", "ceasefire", "missile", "security", "naval"),
    "Maritime & chokepoints": ("shipping", "maritime", "vessel", "port", "strait", "suez", "red sea", "malacca", "bab el-mandeb", "tanker", "piracy"),
    "Energy & commodities": ("oil", "lng", "gas", "energy", "pipeline", "electricity", "commodity"),
    "Trade & sanctions": ("trade", "tariff", "sanction", "export control", "embargo", "customs"),
    "Diplomacy & policy": ("diplomacy", "minister", "summit", "treaty", "negotiation", "foreign policy"),
}


def _safe_http_url(value: object) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    return raw


def _classify_topic(title: object) -> str:
    text = str(title or "").casefold()
    for topic, terms in TOPIC_RULES.items():
        if any(term in text for term in terms):
            return topic
    return "Other / unclassified"


def normalize_gdelt_articles(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize GDELT headline metadata; this does not verify reported events."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("GDELT results must be a pandas DataFrame.")
    out = frame.copy()
    for column in REQUIRED_COLUMNS:
        if column not in out.columns:
            out[column] = ""
    out = out[REQUIRED_COLUMNS].copy()
    for column in ("Title", "Source", "Language", "Country", "URL"):
        out[column] = out[column].fillna("").astype(str).str.strip()
    out["Published"] = pd.to_datetime(out["Published"], errors="coerce", utc=True)
    out["URL"] = out["URL"].map(_safe_http_url)
    out = out[(out["Title"] != "") & (out["URL"] != "")]
    out["Source"] = out["Source"].str.casefold()
    out["Country"] = out["Country"].str.upper()
    out["Topic"] = out["Title"].map(_classify_topic)
    out["Published Date"] = out["Published"].dt.date.astype("string")
    out = out.drop_duplicates(subset=["URL"], keep="first")
    return out.sort_values(["Published", "Title"], ascending=[False, True], na_position="last").reset_index(drop=True)


def build_geopolitical_attention(frame: pd.DataFrame) -> dict:
    """Build descriptive media-attention metrics, never a threat or conflict score."""
    articles = normalize_gdelt_articles(frame)
    total = len(articles)
    sources = articles.loc[articles["Source"] != "", "Source"]
    source_counts = sources.value_counts().rename_axis("Source").reset_index(name="Articles")
    geography = summarize_geopolitical_geography(articles)
    country_counts = geography["country_counts"]
    topic_counts = articles["Topic"].value_counts().rename_axis("Topic").reset_index(name="Articles")
    dated = articles.dropna(subset=["Published"]).copy()
    daily_counts = (
        dated.assign(Date=dated["Published"].dt.floor("D"))
        .groupby("Date", as_index=False).size().rename(columns={"size": "Articles"})
        .sort_values("Date")
    )
    source_hhi = 0.0
    if total and not sources.empty:
        shares = sources.value_counts(normalize=True)
        source_hhi = float((shares.pow(2).sum()) * 10000)
    return {
        "articles": articles,
        "total_articles": total,
        "unique_sources": int(sources.nunique()),
        "unique_countries": int(articles.loc[articles["Country"] != "", "Country"].nunique()),
        "dated_share_pct": float(dated.shape[0] / total * 100) if total else 0.0,
        "source_hhi": source_hhi,
        "source_counts": source_counts,
        "country_counts": country_counts,
        "country_topic_mix": geography["topic_mix"],
        "country_hhi": geography["country_hhi"],
        "top_three_country_share_pct": geography["top_three_country_share_pct"],
        "tagged_country_articles": geography["tagged_articles"],
        "untagged_country_articles": geography["untagged_articles"],
        "topic_counts": topic_counts,
        "daily_counts": daily_counts,
    }


def summarize_geopolitical_geography(frame: pd.DataFrame) -> dict:
    """Summarize publisher-country tags and their topic mix; not event geography."""
    articles = normalize_gdelt_articles(frame)
    tagged = articles.loc[articles["Country"] != ""].copy()
    counts = tagged["Country"].value_counts().rename_axis("Country").reset_index(name="Articles")
    total = int(counts["Articles"].sum())
    if total:
        counts["Share (%)"] = counts["Articles"] / total * 100
        counts["Cumulative share (%)"] = counts["Share (%)"].cumsum()
        shares = counts["Articles"] / total
        hhi = float(shares.pow(2).sum() * 10000)
        top_three_share = float(counts.head(3)["Articles"].sum() / total * 100)
    else:
        counts["Share (%)"] = pd.Series(dtype=float)
        counts["Cumulative share (%)"] = pd.Series(dtype=float)
        hhi, top_three_share = 0.0, 0.0
    topic_mix = (
        pd.crosstab(tagged["Country"], tagged["Topic"])
        .rename_axis(index="Country", columns="Topic")
        .reset_index()
    )
    return {
        "country_counts": counts,
        "topic_mix": topic_mix,
        "tagged_articles": total,
        "untagged_articles": int(len(articles) - total),
        "country_hhi": hhi,
        "top_three_country_share_pct": top_three_share,
        "unique_countries": int(tagged["Country"].nunique()),
    }



def summarize_media_attention_trends(frame: pd.DataFrame, window_days: int = 7) -> dict:
    """Compare recent headline volume with the preceding equal-length period."""
    if isinstance(window_days, bool) or not isinstance(window_days, int) or not 2 <= window_days <= 30:
        raise ValueError("Attention window must be an integer from 2 to 30 days.")
    articles = normalize_gdelt_articles(frame)
    dated = articles.dropna(subset=["Published"]).copy()
    if dated.empty:
        return {
            "daily": pd.DataFrame(columns=["Date", "Articles", "Rolling Average"]),
            "topic_trend": pd.DataFrame(columns=["Topic", "Recent Articles", "Prior Articles", "Change"]),
            "recent_articles": 0, "prior_articles": 0, "change_pct": None,
            "recent_sources": 0, "prior_sources": 0, "dated_articles": 0,
        }
    dated["Date"] = dated["Published"].dt.floor("D")
    daily = dated.groupby("Date").size().rename("Articles").asfreq("D", fill_value=0).reset_index()
    daily["Rolling Average"] = daily["Articles"].rolling(window_days, min_periods=1).mean()
    last_day = daily["Date"].max()
    recent_start = last_day - pd.Timedelta(days=window_days - 1)
    prior_start = recent_start - pd.Timedelta(days=window_days)
    recent = dated[dated["Date"].between(recent_start, last_day)]
    prior = dated[dated["Date"].between(prior_start, recent_start - pd.Timedelta(days=1))]
    recent_count, prior_count = len(recent), len(prior)
    change = ((recent_count / prior_count) - 1) * 100 if prior_count else None
    topic_recent = recent.groupby("Topic").size().rename("Recent Articles")
    topic_prior = prior.groupby("Topic").size().rename("Prior Articles")
    topic = pd.concat([topic_recent, topic_prior], axis=1).fillna(0).astype(int).reset_index()
    topic["Change"] = topic["Recent Articles"] - topic["Prior Articles"]
    topic = topic.sort_values(["Recent Articles", "Topic"], ascending=[False, True]).reset_index(drop=True)
    return {
        "daily": daily, "topic_trend": topic,
        "recent_articles": int(recent_count), "prior_articles": int(prior_count),
        "change_pct": float(change) if change is not None else None,
        "recent_sources": int(recent.loc[recent["Source"] != "", "Source"].nunique()),
        "prior_sources": int(prior.loc[prior["Source"] != "", "Source"].nunique()),
        "dated_articles": int(len(dated)), "window_days": window_days,
        "recent_period": f"{recent_start.date()} to {last_day.date()}",
        "prior_period": f"{prior_start.date()} to {(recent_start - pd.Timedelta(days=1)).date()}",
    }

def geopolitics_analytics_page(search_fn) -> None:
    st.title("GEOPOLITICS & MARITIME INTELLIGENCE")
    st.caption("GDELT open-source media discovery with transparent topic, country, source-diversity and publication-time diagnostics.")
    presets = {
        "Red Sea / Suez": '("Red Sea" OR Suez OR "Bab el-Mandeb") (shipping OR vessel OR port OR security)',
        "South China Sea": '"South China Sea" (shipping OR maritime OR coast guard OR port)',
        "Strait of Malacca": '("Strait of Malacca" OR "Malacca Strait") (shipping OR vessel OR piracy)',
        "Taiwan Strait": '("Taiwan Strait" OR Taiwan) (shipping OR naval OR trade)',
        "Energy supply routes": '(oil OR LNG OR energy) (tanker OR shipping OR chokepoint)',
        "Conflict & security": '(conflict OR military OR ceasefire OR security) (Asia OR Europe OR Middle East)',
        "Trade & sanctions": '(trade OR tariff OR sanctions OR "export controls") (global OR international)',
        "Custom query": "",
    }
    left, right = st.columns([2, 1])
    with left:
        theme = st.selectbox("Monitoring theme", list(presets), key="geo_analytics_theme")
        query = st.text_input("GDELT query", presets[theme], key="geo_analytics_query")
    with right:
        count = st.selectbox("Maximum headlines", [10, 25, 50, 75], index=2, key="geo_analytics_count")
        mode = st.selectbox("Sort mode", ["HybridRel", "DateDesc", "DateAsc"], key="geo_analytics_sort")
    if st.button("SEARCH & ANALYZE OPEN-SOURCE REPORTING", type="primary", key="geo_analytics_search"):
        if not query.strip():
            st.error("Enter a search query before searching.")
        else:
            with st.spinner("Retrieving public GDELT headlines..."):
                raw = search_fn(query.strip(), mode, int(count))
            st.session_state["geo_analytics_raw"] = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame()
            st.session_state["geo_analytics_query"] = query.strip()

    raw = st.session_state.get("geo_analytics_raw", pd.DataFrame())
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        st.info("Select a monitoring theme and run a search. The analysis uses only returned public headline metadata.")
        st.warning("No live AIS positions, vessel identities, military feeds, verified incident records or threat forecasts are provided.")
        return

    result = build_geopolitical_attention(raw)
    articles = result["articles"]
    if articles.empty:
        st.warning("The provider returned no rows with a valid title and HTTP(S) source URL.")
        return

    st.caption("Query: " + str(st.session_state.get("geo_analytics_query", "")))
    a, b, c, d = st.columns(4)
    a.metric("VALID HEADLINES", f"{result['total_articles']:,}")
    b.metric("UNIQUE MEDIA SOURCES", f"{result['unique_sources']:,}")
    c.metric("COUNTRY TAGS", f"{result['unique_countries']:,}")
    d.metric("DATED HEADLINES", f"{result['dated_share_pct']:.1f}%")
    st.caption(f"Source concentration HHI: {result['source_hhi']:.0f} (descriptive media-source concentration, not market concentration or event severity).")

    overview, trends, themes, geography, evidence = st.tabs(["Attention Overview", "Attention Shifts", "Topic Classification", "Countries & Sources", "Evidence Register"])
    with overview:
        if not result["daily_counts"].empty:
            fig = px.line(result["daily_counts"], x="Date", y="Articles", markers=True, title="Headline publication volume by UTC date")
            fig.update_layout(template="plotly_dark", height=340)
            st.plotly_chart(fig, use_container_width=True)
        if not result["topic_counts"].empty:
            fig = px.bar(result["topic_counts"], x="Topic", y="Articles", title="Classified headline volume")
            fig.update_layout(template="plotly_dark", height=340, xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)
    with trends:
        window_days = st.slider("Comparison window (calendar days)", 2, 30, 7, key="geo_attention_window")
        trend = summarize_media_attention_trends(raw, int(window_days))
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("RECENT HEADLINES", f"{trend['recent_articles']:,}", help=trend.get("recent_period", ""))
        x2.metric("PRIOR HEADLINES", f"{trend['prior_articles']:,}", help=trend.get("prior_period", ""))
        x3.metric("HEADLINE VOLUME CHANGE", f"{trend['change_pct']:+.1f}%" if trend["change_pct"] is not None else "N/A", help="Unavailable when the prior comparison window contains no dated headlines.")
        x4.metric("UNIQUE RECENT SOURCES", f"{trend['recent_sources']:,}", help=f"Prior window: {trend['prior_sources']:,} unique sources.")
        if not trend["daily"].empty:
            fig = px.bar(trend["daily"], x="Date", y="Articles", title="Daily headline volume with rolling average")
            fig.add_scatter(x=trend["daily"]["Date"], y=trend["daily"]["Rolling Average"], mode="lines", name=f"{window_days}-day average")
            fig.update_layout(template="plotly_dark", height=360)
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("Topic attention: recent vs prior window")
        st.dataframe(trend["topic_trend"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT ATTENTION TREND CSV", trend["daily"].to_csv(index=False).encode("utf-8"), "ulil_geopolitical_attention_trend.csv", "text/csv")
        st.caption("Windows use calendar days and publication timestamps. A missing prior-period baseline is reported as N/A, not zero growth. Changes reflect media coverage only, not incident frequency, severity, probability or causal impact.")
    with themes:
        st.dataframe(result["topic_counts"], use_container_width=True, hide_index=True)
        st.caption("Classification is deterministic keyword tagging of headline text. Categories can overlap conceptually; the first matching category is assigned.")
    with geography:
        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Publisher-country attention")
            st.dataframe(result["country_counts"], use_container_width=True, hide_index=True)
            st.caption("Country tags describe publisher metadata, not necessarily the event location.")
        with g2:
            st.subheader("Country-tag concentration")
            st.metric("TOP-3 COUNTRY SHARE", f"{result['top_three_country_share_pct']:.1f}%")
            st.metric("COUNTRY TAG HHI", f"{result['country_hhi']:.0f}")
            st.metric("UNTAGGED HEADLINES", f"{result['untagged_country_articles']:,}")
            st.subheader("Media sources")
            st.dataframe(result["source_counts"].head(25), use_container_width=True, hide_index=True)
        st.subheader("Publisher-country × topic matrix")
        st.dataframe(result["country_topic_mix"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT COUNTRY-TOPIC MATRIX CSV", result["country_topic_mix"].to_csv(index=False).encode("utf-8"),
                           "ulil_geopolitics_country_topic.csv", "text/csv", key="geo_country_topic_export")
    with evidence:
        st.dataframe(articles, use_container_width=True, hide_index=True,
                     column_config={"URL": st.column_config.LinkColumn("Original article", display_text="Open")})
        st.download_button("EXPORT NORMALIZED EVIDENCE CSV", articles.to_csv(index=False).encode("utf-8"),
                           "ulil_geopolitics_evidence.csv", "text/csv", key="geo_analytics_export")
    st.warning("Interpretation guardrail: article counts measure retrieved media attention, not incident counts, probability, severity, causality or operational risk. Country tags describe publisher metadata, not necessarily the location of an event. Review original sources before making decisions.")

    st.divider()
    maritime_port_catalog_page()
