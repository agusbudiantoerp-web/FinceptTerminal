from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


def normalize_earnings_frame(symbol: str, frame: pd.DataFrame | None) -> pd.DataFrame:
    columns = ["Date", "Symbol", "EPS estimate", "Reported EPS", "EPS surprise %", "Status"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    source = frame.copy()
    if isinstance(source.index, pd.MultiIndex):
        source.index = source.index.get_level_values(0)
    dates = pd.to_datetime(source.index, errors="coerce", utc=True)
    source = source.loc[~dates.isna()].copy()
    dates = dates[~dates.isna()].tz_convert(None).normalize()
    rows = []
    for position, (_, row) in enumerate(source.iterrows()):
        estimate = pd.to_numeric(pd.Series([row.get("EPS Estimate", np.nan)]), errors="coerce").iloc[0]
        reported = pd.to_numeric(pd.Series([row.get("Reported EPS", np.nan)]), errors="coerce").iloc[0]
        surprise = pd.to_numeric(pd.Series([row.get("Surprise(%)", np.nan)]), errors="coerce").iloc[0]
        if pd.isna(surprise) and pd.notna(estimate) and estimate != 0 and pd.notna(reported):
            surprise = (reported / estimate - 1) * 100
        status = "Reported" if pd.notna(reported) else "Estimate / scheduled"
        rows.append({
            "Date": dates[position], "Symbol": symbol.strip().upper(),
            "EPS estimate": float(estimate) if pd.notna(estimate) else np.nan,
            "Reported EPS": float(reported) if pd.notna(reported) else np.nan,
            "EPS surprise %": float(surprise) if pd.notna(surprise) else np.nan,
            "Status": status,
        })
    return pd.DataFrame(rows, columns=columns).drop_duplicates(
        subset=["Date", "Symbol"], keep="last"
    ).sort_values(["Date", "Symbol"]).reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_earnings_history(symbol: str) -> pd.DataFrame:
    return normalize_earnings_frame(symbol, yf.Ticker(symbol).earnings_dates)


def earnings_intelligence_page() -> None:
    st.title("EARNINGS INTELLIGENCE & SURPRISE MONITOR")
    st.caption("Provider-reported earnings dates, EPS estimates and reported EPS. Coverage varies by instrument and may include historical as well as scheduled estimates.")
    raw = st.text_input("Ticker universe", "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AAPL, MSFT, NVDA", key="earnings_symbols")
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:40]
    if st.button("LOAD EARNINGS INTELLIGENCE", type="primary", key="load_earnings_intel"):
        frames, failures = [], []
        progress = st.progress(0.0, text="Retrieving issuer earnings records…")
        for i, symbol in enumerate(symbols):
            try:
                frame = fetch_earnings_history(symbol)
                if not frame.empty:
                    frames.append(frame)
            except Exception as exc:
                failures.append({"Symbol": symbol, "Error": f"{type(exc).__name__}: {exc}"})
            progress.progress((i + 1) / max(1, len(symbols)), text=f"{symbol} · {i + 1}/{len(symbols)}")
        progress.empty()
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["Date", "Symbol", "EPS estimate", "Reported EPS", "EPS surprise %", "Status"])
        st.session_state["ulil_earnings_records"] = combined
        st.session_state["ulil_earnings_failures"] = failures
    records = st.session_state.get("ulil_earnings_records", pd.DataFrame())
    if records.empty:
        st.info("Load a ticker universe to retrieve earnings dates and EPS records.")
    else:
        start = st.date_input("Start date", date.today() - timedelta(days=365), key="earnings_start")
        end = st.date_input("End date", date.today() + timedelta(days=180), key="earnings_end")
        if start > end:
            st.error("Start date must be on or before end date.")
            return
        view = records[(records["Date"].dt.date >= start) & (records["Date"].dt.date <= end)].copy()
        issuers = sorted(view["Symbol"].unique())
        chosen = st.multiselect("Issuers", issuers, default=issuers, key="earnings_filter")
        view = view[view["Symbol"].isin(chosen)]
        reported = view[view["Status"].eq("Reported")]
        c1, c2, c3 = st.columns(3)
        c1.metric("EARNINGS RECORDS", len(view))
        c2.metric("REPORTED EPS", len(reported))
        c3.metric("POSITIVE SURPRISES", int((reported["EPS surprise %"] > 0).sum()))
        st.subheader("Earnings calendar and EPS surprise")
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button("EXPORT EARNINGS INTELLIGENCE CSV", view.to_csv(index=False).encode("utf-8"),
                           "ulil_earnings_intelligence.csv", "text/csv")
        valid = reported.dropna(subset=["EPS surprise %"])
        if not valid.empty:
            fig = __import__("plotly.express", fromlist=["express"]).bar(
                valid, x="Symbol", y="EPS surprise %", color="EPS surprise %",
                title="Reported EPS surprise (%)", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
    failures = st.session_state.get("ulil_earnings_failures", [])
    if failures:
        with st.expander("Provider retrieval issues"):
            st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)
    st.warning("This is not an exchange-confirmed earnings calendar. Dates and estimates can change; EPS definitions, reporting currency and fiscal periods may differ. Surprise percentages are provider values where available, otherwise calculated from reported EPS and estimate. No consensus or future event is invented.")
