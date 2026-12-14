from __future__ import annotations

from datetime import datetime, timezone
import math
from urllib.parse import quote

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

DBNOMICS_API = "https://api.db.nomics.world/v22"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "UlilFinancialTerminal/1.0 (economic research)"})


def _get_json(url: str, params: dict | None = None) -> dict:
    response = SESSION.get(url, params=params, timeout=25)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Provider returned an unexpected response.")
    return payload


def normalize_dbnomics_series(periods, values) -> pd.DataFrame:
    """Validate aligned DBnomics observations and retain finite, uniquely keyed periods."""
    if not isinstance(periods, (list, tuple)) or not isinstance(values, (list, tuple)):
        raise ValueError("DBnomics period and value fields must be arrays.")
    if len(periods) != len(values):
        raise ValueError("DBnomics period/value arrays have different lengths.")
    if not periods:
        return pd.DataFrame(columns=["Period", "Value"])
    frame = pd.DataFrame({"Period": periods, "Value": values})
    frame["Period"] = frame["Period"].astype("string").str.strip()
    frame["Value"] = pd.to_numeric(frame["Value"], errors="coerce")
    valid_period = frame["Period"].notna() & frame["Period"].ne("")
    valid_value = frame["Value"].notna() & frame["Value"].map(
        lambda value: math.isfinite(float(value))
    )
    frame = frame.loc[valid_period & valid_value].copy()
    if frame.empty:
        return pd.DataFrame(columns=["Period", "Value"])
    frame = frame.drop_duplicates(subset=["Period"], keep="last")
    return frame.sort_values("Period", kind="stable").reset_index(drop=True)


def enrich_dbnomics_series(frame: pd.DataFrame, frequency: str = "Unknown", rolling_window: int = 3) -> pd.DataFrame:
    """Add frequency-aware changes and rolling context without imputing observations."""
    required = {"Period", "Value"}
    if not isinstance(frame, pd.DataFrame) or not required.issubset(frame.columns):
        raise ValueError("Series frame must contain Period and Value columns.")
    if isinstance(rolling_window, bool) or not isinstance(rolling_window, int) or not 2 <= rolling_window <= 24:
        raise ValueError("Rolling window must be an integer between 2 and 24.")
    result = frame[["Period", "Value"]].copy().reset_index(drop=True)
    result["Value"] = pd.to_numeric(result["Value"], errors="coerce")
    if not result["Value"].map(lambda value: pd.notna(value) and math.isfinite(float(value))).all():
        raise ValueError("Series values must be finite numeric observations.")
    if result["Period"].isna().any() or result["Period"].astype(str).str.strip().eq("").any():
        raise ValueError("Series periods must be present.")
    if result["Period"].astype(str).duplicated().any():
        raise ValueError("Series periods must be unique before enrichment.")
    frequency_key = str(frequency).strip().lower()
    seasonal_lag = {"monthly": 12, "month": 12, "m": 12, "quarterly": 4, "quarter": 4, "q": 4, "annual": 1, "yearly": 1, "year": 1, "a": 1, "annualy": 1}.get(frequency_key)
    previous = result["Value"].shift(1)
    result["Change"] = result["Value"] - previous
    result["Change %"] = result["Value"].div(previous.where(previous.ne(0))).sub(1.0) * 100.0
    if seasonal_lag is not None:
        seasonal = result["Value"].shift(seasonal_lag)
        result["YoY / Seasonal Change"] = result["Value"] - seasonal
        result["YoY / Seasonal Change %"] = result["Value"].div(seasonal.where(seasonal.ne(0))).sub(1.0) * 100.0
    else:
        result["YoY / Seasonal Change"] = float("nan")
        result["YoY / Seasonal Change %"] = float("nan")
    result["Rolling Mean"] = result["Value"].rolling(rolling_window, min_periods=rolling_window).mean()
    result["Rolling Std"] = result["Value"].rolling(rolling_window, min_periods=rolling_window).std(ddof=1)
    return result


@st.cache_data(ttl=900, show_spinner=False)
def search_dbnomics(query: str, limit: int = 30) -> list[dict]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("DBnomics search query must not be empty.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("DBnomics search limit must be an integer between 1 and 100.")
    payload = _get_json(f"{DBNOMICS_API}/search", {"q": query.strip(), "limit": limit})
    docs = payload.get("docs", [])
    if isinstance(docs, dict):
        docs = docs.get("docs", [])
    return [doc for doc in docs if isinstance(doc, dict)] if isinstance(docs, list) else []


@st.cache_data(ttl=900, show_spinner=False)
def get_dbnomics_series(provider: str, dataset: str, series: str) -> pd.DataFrame:
    identifiers = (provider, dataset, series)
    if any(not isinstance(value, str) or not value.strip() for value in identifiers):
        raise ValueError("DBnomics provider, dataset and series identifiers are required.")
    path = "/".join(quote(x.strip(), safe="") for x in identifiers)
    payload = _get_json(f"{DBNOMICS_API}/series/{path}")
    series_payload = payload.get("series", {})
    docs = series_payload.get("docs", []) if isinstance(series_payload, dict) else []
    if not isinstance(docs, list) or not docs or not isinstance(docs[0], dict):
        return pd.DataFrame(columns=["Period", "Value"])
    doc = docs[0]
    return normalize_dbnomics_series(doc.get("period", []), doc.get("value", []))


def dbnomics_page() -> None:
    st.title("DBNOMICS · GLOBAL ECONOMIC SERIES")
    st.caption("Search and retrieve published economic time series from DBnomics providers. Values and release dates follow the source provider.")
    query = st.text_input("Search economic indicator", "Indonesia GDP inflation")
    limit = st.selectbox("Maximum search results", [10, 20, 30, 50], index=2)
    if st.button("SEARCH DBNOMICS", type="primary", key="dbnomics_search"):
        st.session_state["dbnomics_query"] = query.strip()
        st.session_state["dbnomics_limit"] = int(limit)
    active_query = st.session_state.get("dbnomics_query", "")
    if not active_query:
        st.info("Enter an indicator, country, provider, or dataset keyword, then search.")
        return
    try:
        with st.spinner("Searching DBnomics catalogue..."):
            docs = search_dbnomics(active_query, st.session_state.get("dbnomics_limit", 30))
    except Exception as exc:
        st.error(f"DBnomics search unavailable: {type(exc).__name__}: {exc}")
        return
    if not docs:
        st.warning("No matching DBnomics series or datasets were returned.")
        return
    rows = []
    for doc in docs:
        rows.append({
            "Provider": doc.get("provider_code") or doc.get("provider", ""),
            "Dataset": doc.get("dataset_code") or doc.get("dataset", ""),
            "Series": doc.get("series_code") or doc.get("series", ""),
            "Name": doc.get("series_name") or doc.get("name") or doc.get("title", ""),
            "Frequency": doc.get("frequency", ""),
            "Units": doc.get("unit", ""),
        })
    results = pd.DataFrame(rows).drop_duplicates()
    st.metric("CATALOG RESULTS", len(results))
    st.dataframe(results, use_container_width=True, hide_index=True)
    valid = results[(results["Provider"].astype(str) != "") & (results["Dataset"].astype(str) != "") & (results["Series"].astype(str) != "")]
    if valid.empty:
        st.info("Search returned catalogue entries without a directly addressable series identifier.")
        return
    choices = valid.apply(lambda r: f'{r["Provider"]} / {r["Dataset"]} / {r["Series"]} · {r["Name"]}', axis=1).tolist()
    selected = st.selectbox("Load a series", choices)
    row = valid.iloc[choices.index(selected)]
    if st.button("LOAD SELECTED SERIES", key="dbnomics_load"):
        st.session_state["dbnomics_selected"] = [str(row["Provider"]), str(row["Dataset"]), str(row["Series"]), str(row["Name"]), str(row["Frequency"])]
    selected_series = st.session_state.get("dbnomics_selected")
    if selected_series:
        try:
            frame = get_dbnomics_series(*selected_series[:3])
        except Exception as exc:
            st.error(f"Series retrieval failed: {type(exc).__name__}: {exc}")
            return
        if frame.empty:
            st.warning("The provider returned no numeric observations for this series.")
            return
        frequency = selected_series[4] if len(selected_series) > 4 else "Unknown"
        try:
            enriched = enrich_dbnomics_series(frame, frequency=frequency)
        except ValueError as exc:
            st.error(f"Series diagnostics unavailable: {exc}")
            return
        st.subheader(selected_series[3] or selected_series[2])
        st.caption(f"Series ID: {' / '.join(selected_series[:3])} · Frequency: {frequency or 'Not supplied'} · Retrieved {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
        latest = enriched.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Latest provider value", f"{latest['Value']:,.4g}")
        c2.metric("Latest period change", f"{latest['Change %']:.2f}%" if pd.notna(latest["Change %"]) else "N/A")
        c3.metric("Seasonal change", f"{latest['YoY / Seasonal Change %']:.2f}%" if pd.notna(latest["YoY / Seasonal Change %"]) else "N/A")
        fig = px.line(enriched, x="Period", y=["Value", "Rolling Mean"], markers=True, title=selected_series[3] or selected_series[2])
        fig.update_layout(template="plotly_dark", height=430, xaxis_title="Period", yaxis_title="Provider value")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(enriched.sort_values("Period", ascending=False), use_container_width=True, hide_index=True)
        st.download_button("EXPORT SERIES CSV", enriched.to_csv(index=False).encode("utf-8"), "dbnomics_series_analytics.csv", "text/csv")
        st.caption("Source: DBnomics API and the selected original statistical provider. Check source metadata for methodology, units, seasonal adjustment, and revision policy.")
