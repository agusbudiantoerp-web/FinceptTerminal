from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


DEFAULT_SYMBOLS = "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AAPL, MSFT, NVDA, SPY, QQQ"


def normalize_history(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalize provider history into a validated OHLCV frame with explicit source metadata."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Adj Close", "Volume"])
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.columns = [str(column).strip().title() for column in data.columns]
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(data.columns):
        raise ValueError(f"{symbol}: provider response lacks required OHLC columns.")
    for column in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["Close"])
    data = data[data["Close"] > 0].copy()
    if data.empty:
        raise ValueError(f"{symbol}: no valid positive closing prices.")
    invalid_ohlc = (data["High"] < data[["Open", "Low", "Close"]].max(axis=1)) | (
        data["Low"] > data[["Open", "High", "Close"]].min(axis=1)
    )
    data = data.loc[~invalid_ohlc].copy()
    if data.empty:
        raise ValueError(f"{symbol}: all rows failed OHLC consistency checks.")
    data.index = pd.to_datetime(data.index, utc=True).tz_convert(None)
    data.index.name = "Date"
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data["Symbol"] = str(symbol).strip().upper()
    columns = ["Symbol", "Open", "High", "Low", "Close"]
    if "Adj Close" in data:
        columns.append("Adj Close")
    if "Volume" in data:
        columns.append("Volume")
    return data[columns].reset_index()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_history(symbols: tuple[str, ...], period: str = "1y", interval: str = "1d") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch normalized market bars and per-symbol provider diagnostics."""
    frames: list[pd.DataFrame] = []
    diagnostics: list[dict] = []
    for symbol in symbols:
        try:
            raw = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False, actions=False)
            normalized = normalize_history(raw, symbol)
            if normalized.empty:
                diagnostics.append({"Symbol": symbol, "Status": "NO DATA", "Rows": 0, "Latest date": None, "Message": "Provider returned no usable bars"})
                continue
            latest = pd.to_datetime(normalized["Date"]).max()
            age_days = max(0, (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - latest.normalize()).days)
            status = "OK" if age_days <= 7 else "STALE"
            diagnostics.append({"Symbol": symbol, "Status": status, "Rows": len(normalized), "Latest date": latest.strftime("%Y-%m-%d"), "Message": "Yahoo Finance · daily history"})
            frames.append(normalized)
        except Exception as exc:
            diagnostics.append({"Symbol": symbol, "Status": "ERROR", "Rows": 0, "Latest date": None, "Message": f"{type(exc).__name__}: {str(exc)[:180]}"})
    bars = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    )
    return bars, pd.DataFrame(diagnostics)


def _symbols(raw: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(part.strip().upper() for part in str(raw).replace("\n", ",").split(",") if part.strip()))[:30]


def market_data_hub_page() -> None:
    st.title("UNIFIED MARKET DATA HUB")
    st.caption("Normalized multi-asset price history, source diagnostics and export. Provider: Yahoo Finance; data may be delayed, incomplete or unavailable for some instruments.")
    left, right = st.columns([3, 1])
    with left:
        raw = st.text_area("Tickers · comma separated", DEFAULT_SYMBOLS, height=85, key="mdh_symbols")
    with right:
        period = st.selectbox("History", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3, key="mdh_period")
        interval = st.selectbox("Interval", ["1d", "1wk", "1mo"], index=0, key="mdh_interval")
    symbols = _symbols(raw)
    if not symbols:
        st.warning("Enter at least one ticker.")
        return
    if st.button("FETCH / REFRESH DATA", type="primary", key="mdh_fetch"):
        fetch_market_history.clear()
    with st.spinner("Retrieving provider history and validating OHLC data..."):
        bars, diagnostics = fetch_market_history(symbols, period, interval)
    if diagnostics.empty or bars.empty:
        st.error("No valid market history was returned. Check ticker symbols or provider availability.")
        if not diagnostics.empty:
            st.dataframe(diagnostics, use_container_width=True, hide_index=True)
        return
    latest = bars.sort_values("Date").groupby("Symbol", as_index=False).tail(1)
    first = bars.sort_values("Date").groupby("Symbol", as_index=False).head(1).set_index("Symbol")["Close"]
    latest = latest.copy()
    latest["Period Return %"] = latest.apply(lambda row: (row["Close"] / first.get(row["Symbol"], np.nan) - 1) * 100, axis=1)
    valid_changes = latest["Period Return %"].dropna()
    a, b, c, d = st.columns(4)
    a.metric("INSTRUMENTS", len(latest))
    b.metric("VALID BARS", f"{len(bars):,}")
    c.metric("POSITIVE", int((valid_changes > 0).sum()))
    d.metric("NEGATIVE", int((valid_changes < 0).sum()))
    st.subheader("Provider & data-quality diagnostics")
    st.dataframe(diagnostics, use_container_width=True, hide_index=True)
    st.caption(f"Retrieved {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · STALE means the latest bar is more than seven calendar days old; exchange holidays may explain some gaps.")
    st.subheader("Cross-asset quote matrix")
    quote_view = latest[["Symbol", "Date", "Close", "Period Return %"]].sort_values("Symbol")
    st.dataframe(quote_view, use_container_width=True, hide_index=True, column_config={
        "Close": st.column_config.NumberColumn(format="%.4f"),
        "Period Return %": st.column_config.NumberColumn(format="%+.2f%%"),
    })
    st.subheader("Normalized performance")
    close_matrix = bars.pivot_table(index="Date", columns="Symbol", values="Close", aggfunc="last").sort_index().ffill()
    normalized = close_matrix.divide(close_matrix.bfill().iloc[0]).multiply(100)
    if not normalized.empty:
        fig = px.line(normalized, x=normalized.index, y=normalized.columns, title="Rebased close prices · first common available date = 100")
        fig.update_layout(template="plotly_dark", height=480, yaxis_title="Index (100 = start)")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Historical bars")
    selected = st.selectbox("Inspect instrument", sorted(bars["Symbol"].unique()), key="mdh_selected")
    selected_bars = bars[bars["Symbol"] == selected].sort_values("Date", ascending=False)
    st.dataframe(selected_bars, use_container_width=True, hide_index=True, height=320)
    st.download_button("EXPORT NORMALIZED BARS (CSV)", bars.to_csv(index=False).encode("utf-8"), "ulil_normalized_market_bars.csv", "text/csv")
    st.download_button("EXPORT PROVIDER DIAGNOSTICS (CSV)", diagnostics.to_csv(index=False).encode("utf-8"), "ulil_market_data_diagnostics.csv", "text/csv")
    st.info("This hub standardizes historical OHLCV data for research workflows. It is not a consolidated tape, exchange-grade real-time feed, order book, or broker execution connection.")
