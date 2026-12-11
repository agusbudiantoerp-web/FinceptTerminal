from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st
import yfinance as yf


def normalize_corporate_actions(actions: pd.DataFrame, symbol: str) -> pd.DataFrame:
    columns = ["Date", "Symbol", "Action", "Amount", "Currency / unit"]
    if actions is None or actions.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for raw_date, row in actions.iterrows():
        stamp = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(stamp):
            continue
        dividend = pd.to_numeric(row.get("Dividends", 0), errors="coerce")
        split = pd.to_numeric(row.get("Stock Splits", 0), errors="coerce")
        if pd.notna(dividend) and dividend != 0:
            rows.append({"Date": stamp.normalize(), "Symbol": symbol.upper(), "Action": "Cash dividend",
                         "Amount": float(dividend), "Currency / unit": "Provider quote currency per share"})
        if pd.notna(split) and split != 0:
            rows.append({"Date": stamp.normalize(), "Symbol": symbol.upper(), "Action": "Stock split",
                         "Amount": float(split), "Currency / unit": "New shares per old share"})
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).drop_duplicates().sort_values(["Date", "Symbol"]).reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_corporate_actions(symbol: str) -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    return normalize_corporate_actions(ticker.actions, symbol)


def corporate_actions_page() -> None:
    st.title("CORPORATE ACTIONS INTELLIGENCE")
    st.caption("Historical dividends and stock splits reported by Yahoo Finance. This is not an exchange-confirmed future ex-date calendar, corporate filing feed, or entitlement calculation.")
    raw = st.text_input("Ticker universe", "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AAPL, MSFT", key="corp_actions_symbols")
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:40]
    if st.button("LOAD CORPORATE ACTION HISTORY", type="primary", key="load_corporate_actions"):
        frames = []
        failures = []
        with st.spinner("Retrieving historical dividends and splits…"):
            for symbol in symbols:
                try:
                    frame = fetch_corporate_actions(symbol)
                    if not frame.empty:
                        frames.append(frame)
                except Exception as exc:
                    failures.append({"Symbol": symbol, "Error": f"{type(exc).__name__}: {exc}"})
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["Date", "Symbol", "Action", "Amount", "Currency / unit"])
        st.session_state["ulil_corporate_actions"] = combined
        st.session_state["ulil_corporate_actions_failures"] = failures
    frame = st.session_state.get("ulil_corporate_actions", pd.DataFrame())
    if frame.empty:
        st.info("Load a ticker universe to retrieve available historical corporate actions.")
    else:
        start = st.date_input("From", date.today() - timedelta(days=365 * 3), key="corp_actions_from")
        end = st.date_input("To", date.today(), key="corp_actions_to")
        if start > end:
            st.error("Start date must be on or before end date.")
            return
        view = frame[(frame["Date"].dt.date >= start) & (frame["Date"].dt.date <= end)].copy()
        symbols_filter = st.multiselect("Issuer filter", sorted(view["Symbol"].unique()),
                                        default=sorted(view["Symbol"].unique()), key="corp_actions_filter")
        view = view[view["Symbol"].isin(symbols_filter)]
        st.metric("HISTORICAL ACTIONS", len(view))
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button("EXPORT CORPORATE ACTIONS CSV", view.to_csv(index=False).encode("utf-8"),
                           "ulil_corporate_actions.csv", "text/csv")
    failures = st.session_state.get("ulil_corporate_actions_failures", [])
    if failures:
        with st.expander("Provider retrieval issues"):
            st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)
    st.warning("Provider histories may be incomplete, revised, delayed, or unavailable for some symbols. Dividend amounts are provider-reported per-share values; tax, withholding, payment date, record date, ex-date entitlement and adjusted cost basis are not calculated.")
