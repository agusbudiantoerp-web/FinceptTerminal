from __future__ import annotations

import os
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st


FRED_RELEASE_DATES_URL = "https://api.stlouisfed.org/fred/releases/dates"


def normalize_release_dates(payload: dict) -> pd.DataFrame:
    """Validate and normalize FRED release-date payloads without inventing events."""
    records = payload.get("release_dates", []) if isinstance(payload, dict) else []
    rows = []
    for item in records:
        if not isinstance(item, dict):
            continue
        raw_date = item.get("date")
        release_id = item.get("release_id")
        name = item.get("release_name") or item.get("name")
        parsed = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(parsed) or not name:
            continue
        rows.append({
            "Date": parsed.normalize(),
            "Release": str(name).strip(),
            "Release ID": str(release_id) if release_id is not None else "",
            "Source": "FRED",
        })
    frame = pd.DataFrame(rows, columns=["Date", "Release", "Release ID", "Source"])
    if frame.empty:
        return frame
    return frame.drop_duplicates(subset=["Date", "Release", "Release ID"]).sort_values(
        ["Date", "Release"], kind="stable"
    ).reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fred_release_dates(api_key: str, realtime_start: str, realtime_end: str) -> pd.DataFrame:
    """Fetch official FRED release dates for the selected real-time date window."""
    if not api_key or not api_key.strip():
        raise ValueError("FRED API key is required.")
    response = requests.get(
        FRED_RELEASE_DATES_URL,
        params={
            "api_key": api_key.strip(),
            "file_type": "json",
            "include_release_dates_with_no_data": "true",
            "sort_order": "asc",
            "limit": 1000,
            "realtime_start": realtime_start,
            "realtime_end": realtime_end,
        },
        timeout=30,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"FRED API returned HTTP {response.status_code}: {response.text[:300]}")
    payload = response.json()
    if "error_code" in payload:
        raise RuntimeError(str(payload.get("error_message", "FRED API request failed")))
    return normalize_release_dates(payload)


def economic_calendar_page() -> None:
    st.title("GLOBAL ECONOMIC RELEASE CALENDAR")
    st.caption("Official FRED release-date feed plus user-imported calendar files. Dates are provider-supplied; this page does not forecast release times or market impact.")
    today = date.today()
    left, right = st.columns(2)
    with left:
        start = st.date_input("Start date", value=today, key="fred_calendar_start")
    with right:
        end = st.date_input("End date", value=today + timedelta(days=90), key="fred_calendar_end")
    if start > end:
        st.error("Start date must be on or before end date.")
        return

    saved_key = ""
    try:
        saved_key = st.secrets.get("FRED_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input(
        "FRED API key",
        value=saved_key or os.getenv("FRED_API_KEY", ""),
        type="password",
        help="Store FRED_API_KEY in Streamlit Secrets for deployment. The key is not written to the repository.",
        key="fred_calendar_api_key",
    )
    if st.button("LOAD OFFICIAL RELEASE DATES", type="primary", key="load_fred_release_dates"):
        try:
            with st.spinner("Loading official FRED release dates…"):
                frame = fetch_fred_release_dates(api_key, start.isoformat(), end.isoformat())
            if not frame.empty:
                frame = frame[(frame["Date"].dt.date >= start) & (frame["Date"].dt.date <= end)]
            st.session_state["fred_release_calendar"] = frame
            st.session_state["fred_release_calendar_window"] = (start.isoformat(), end.isoformat())
        except Exception as exc:
            st.error(f"FRED calendar unavailable: {type(exc).__name__}: {exc}")

    frame = st.session_state.get("fred_release_calendar", pd.DataFrame())
    if not frame.empty:
        window = st.session_state.get("fred_release_calendar_window")
        if window == (start.isoformat(), end.isoformat()):
            st.metric("OFFICIAL RELEASE DATES", len(frame))
            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button(
                "EXPORT FRED CALENDAR CSV",
                frame.to_csv(index=False).encode("utf-8"),
                "fred_economic_release_calendar.csv",
                "text/csv",
            )
    elif not api_key:
        st.info("Masukkan FRED API key untuk mengambil jadwal resmi. Anda juga dapat mengimpor kalender CSV di bawah.")

    st.subheader("Import external economic calendar")
    upload = st.file_uploader("Calendar CSV", type=["csv"], key="global_economic_calendar_csv")
    if upload:
        try:
            imported = pd.read_csv(upload)
            st.dataframe(imported, use_container_width=True, hide_index=True)
            st.download_button(
                "EXPORT IMPORTED CALENDAR",
                imported.to_csv(index=False).encode("utf-8"),
                "imported_economic_calendar.csv",
                "text/csv",
            )
        except Exception as exc:
            st.error(f"Calendar CSV could not be read: {type(exc).__name__}: {exc}")
    st.caption("FRED dates are release dates, not guaranteed publication times. Coverage, revisions, and release schedules are controlled by source agencies. No surprise-index, consensus, or actual-versus-forecast values are fabricated.")
