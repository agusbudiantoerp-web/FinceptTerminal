from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


def normalize_actions(history: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if history is None or history.empty:
        return pd.DataFrame(columns=["Symbol", "Date", "Action", "Value", "Source"])
    frame = history.copy()
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    rows = []
    for stamp, row in frame.iterrows():
        if pd.isna(stamp):
            continue
        dividend = float(row.get("Dividends", 0) or 0)
        split = float(row.get("Stock Splits", 0) or 0)
        if np.isfinite(dividend) and dividend > 0:
            rows.append({"Symbol": symbol.upper(), "Date": stamp.date().isoformat(), "Action": "CASH DIVIDEND", "Value": dividend, "Source": "Yahoo Finance"})
        if np.isfinite(split) and split > 0:
            rows.append({"Symbol": symbol.upper(), "Date": stamp.date().isoformat(), "Action": "STOCK SPLIT", "Value": split, "Source": "Yahoo Finance"})
    return pd.DataFrame(rows, columns=["Symbol", "Date", "Action", "Value", "Source"])


def build_adjusted_history(history: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if history is None or history.empty:
        raise ValueError("Historical price dataset is empty.")
    frame = history.copy()
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    if "close" not in frame.columns:
        raise ValueError("Historical data requires Close.")
    close = pd.to_numeric(frame["close"], errors="coerce")
    if "adj_close" in frame.columns:
        adj = pd.to_numeric(frame["adj_close"], errors="coerce")
    else:
        adj = close.copy()
    if "stock_splits" in frame.columns:
        splits = pd.to_numeric(frame["stock_splits"], errors="coerce").fillna(0)
    else:
        splits = pd.Series(0.0, index=frame.index)
    if "dividends" in frame.columns:
        dividends = pd.to_numeric(frame["dividends"], errors="coerce").fillna(0)
    else:
        dividends = pd.Series(0.0, index=frame.index)
    date_col = next((c for c in ["date", "datetime", "timestamp"] if c in frame.columns), None)
    dates = pd.to_datetime(frame[date_col], errors="coerce") if date_col else pd.Series(frame.index, index=frame.index)
    result = pd.DataFrame({
        "Date": dates.values,
        "Symbol": symbol.upper(),
        "Raw Close": close.values,
        "Adjusted Close": adj.values,
        "Adjustment Factor": np.where(close > 0, adj / close, np.nan),
        "Dividend": dividends.values,
        "Split Ratio": splits.values,
        "Raw Return %": close.pct_change(fill_method=None).values * 100,
        "Total Return %": adj.pct_change(fill_method=None).values * 100,
        "Data Quality": np.where((close > 0) & (adj > 0) & np.isfinite(adj), "VALID", "CHECK"),
    })
    return result


def fetch_corporate_history(symbol: str, period: str = "5y") -> tuple[pd.DataFrame, pd.DataFrame]:
    ticker = yf.Ticker(symbol)
    history = ticker.history(period=period, interval="1d", auto_adjust=False, actions=True)
    if history is None or history.empty:
        raise RuntimeError(f"No historical data returned for {symbol}.")
    adjusted = build_adjusted_history(history.reset_index(), symbol)
    actions = normalize_actions(history, symbol)
    return adjusted, actions


def corporate_actions_page() -> None:
    st.title("CORPORATE ACTIONS & PRICE ADJUSTMENT")
    st.caption("Dividend and split event ledger · raw versus adjusted close · total-return comparison · downloadable audit. Adjustment factors follow the selected data provider.")
    tab_live, tab_csv = st.tabs(["PROVIDER HISTORY", "CSV ANALYSIS"])
    with tab_live:
        symbols = st.text_input("Ticker symbols", "BBCA.JK, BBRI.JK, AAPL, MSFT", key="ca_symbols")
        period = st.selectbox("History period", ["1y", "2y", "5y", "10y", "max"], index=2, key="ca_period")
        if st.button("LOAD CORPORATE ACTIONS", type="primary", key="ca_load"):
            for symbol in dict.fromkeys(x.strip().upper() for x in symbols.split(",") if x.strip())[:12]:
                try:
                    adjusted, actions = fetch_corporate_history(symbol, period)
                    st.subheader(symbol)
                    latest = adjusted.dropna(subset=["Raw Close", "Adjusted Close"]).tail(1)
                    if not latest.empty:
                        row = latest.iloc[0]
                        st.write(f"Latest raw close: {row['Raw Close']:.4f} · adjusted close: {row['Adjusted Close']:.4f} · factor: {row['Adjustment Factor']:.6f}")
                    st.line_chart(adjusted.set_index("Date")[["Raw Close", "Adjusted Close"]], use_container_width=True)
                    st.dataframe(actions, use_container_width=True, hide_index=True)
                    st.download_button(f"EXPORT {symbol} ADJUSTED HISTORY", adjusted.to_csv(index=False).encode(), f"{symbol.lower()}_adjusted_history.csv", "text/csv", key=f"ca_adj_{symbol}")
                    st.download_button(f"EXPORT {symbol} ACTION LEDGER", actions.to_csv(index=False).encode(), f"{symbol.lower()}_corporate_actions.csv", "text/csv", key=f"ca_events_{symbol}")
                except Exception as exc:
                    st.warning(f"{symbol}: {exc}")
    with tab_csv:
        uploaded = st.file_uploader("Upload historical CSV with Close and optional Adj Close, Dividends, Stock Splits", type=["csv"], key="ca_csv")
        symbol = st.text_input("CSV instrument", "AAPL", key="ca_csv_symbol")
        if uploaded is not None:
            try:
                frame = pd.read_csv(uploaded)
                adjusted = build_adjusted_history(frame, symbol)
                st.dataframe(adjusted.tail(100), use_container_width=True, hide_index=True)
                st.line_chart(adjusted.set_index("Date")[["Raw Close", "Adjusted Close"]], use_container_width=True)
                st.download_button("EXPORT ADJUSTED HISTORY", adjusted.to_csv(index=False).encode(), "ulil_adjusted_history.csv", "text/csv")
                date_col = "Date" if "Date" in frame.columns else ("Datetime" if "Datetime" in frame.columns else None)
                if date_col:
                    event_index = pd.to_datetime(frame[date_col], utc=True, errors="coerce")
                    dividends = pd.to_numeric(frame["Dividends"], errors="coerce").fillna(0) if "Dividends" in frame.columns else pd.Series(0.0, index=frame.index)
                    splits = pd.to_numeric(frame["Stock Splits"], errors="coerce").fillna(0) if "Stock Splits" in frame.columns else pd.Series(0.0, index=frame.index)
                    event_frame = pd.DataFrame({"Dividends": dividends.values, "Stock Splits": splits.values}, index=event_index)
                    actions = normalize_actions(event_frame, symbol)
                else:
                    actions = pd.DataFrame(columns=["Symbol", "Date", "Action", "Value", "Source"])
                st.subheader("Corporate action event ledger")
                st.dataframe(actions, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"CSV analysis failed: {exc}")
