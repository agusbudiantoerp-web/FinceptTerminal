from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


BAR_COLUMNS = ["symbol", "interval", "timestamp", "open", "high", "low", "close", "volume", "provider"]


def database_path() -> str:
    return os.environ.get("ULIL_MARKET_DB", str(Path(".ulil_market_data") / "market_data.sqlite3"))


def connect_store(path: str | None = None) -> sqlite3.Connection:
    target = path or database_path()
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS market_bars (
            symbol TEXT NOT NULL, interval TEXT NOT NULL, timestamp TEXT NOT NULL,
            open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
            close REAL NOT NULL, volume REAL, provider TEXT NOT NULL,
            ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(symbol, interval, timestamp)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS quote_snapshots (
            symbol TEXT NOT NULL, timestamp TEXT NOT NULL, last REAL NOT NULL,
            change REAL, change_pct REAL, volume REAL, provider TEXT NOT NULL,
            ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(symbol, timestamp, provider)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_bars_symbol_time ON market_bars(symbol, timestamp)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_quotes_symbol_time ON quote_snapshots(symbol, timestamp)")
    conn.commit()
    return conn


def normalize_ohlcv(frame: pd.DataFrame, symbol: str, interval: str, provider: str = "CSV IMPORT") -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("OHLCV dataset is empty.")
    source = frame.copy()
    source.columns = [str(c).strip().lower().replace(" ", "_") for c in source.columns]
    if "timestamp" not in source.columns:
        if "datetime" in source.columns:
            source = source.rename(columns={"datetime": "timestamp"})
        elif "date" in source.columns:
            source = source.rename(columns={"date": "timestamp"})
        else:
            raise ValueError("OHLCV needs a Date/Datetime/Timestamp column.")
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in source.columns]
    if missing:
        raise ValueError("Missing OHLC columns: " + ", ".join(missing))
    if "volume" not in source.columns:
        source["volume"] = np.nan
    source["timestamp"] = pd.to_datetime(source["timestamp"], utc=True, errors="coerce")
    for col in required + ["volume"]:
        source[col] = pd.to_numeric(source[col], errors="coerce")
    source = source.dropna(subset=["timestamp"] + required)
    source = source[(source[required] > 0).all(axis=1)]
    valid_range = (source["high"] >= source[["open", "close", "low"]].max(axis=1)) & (source["low"] <= source[["open", "close", "high"]].min(axis=1))
    source = source[valid_range & (source["volume"].isna() | (source["volume"] >= 0))]
    if source.empty:
        raise ValueError("No valid OHLCV rows remain after quality checks.")
    source["symbol"] = str(symbol).strip().upper()
    source["interval"] = str(interval).strip()
    source["provider"] = str(provider).strip()
    source["timestamp"] = source["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    source = source[BAR_COLUMNS].drop_duplicates(["symbol", "interval", "timestamp"], keep="last")
    return source.sort_values("timestamp").reset_index(drop=True)


def ingest_bars(frame: pd.DataFrame, path: str | None = None) -> int:
    if frame is None or frame.empty:
        return 0
    rows = frame[BAR_COLUMNS].itertuples(index=False, name=None)
    with connect_store(path) as conn:
        before = conn.total_changes
        conn.executemany("""
            INSERT INTO market_bars(symbol, interval, timestamp, open, high, low, close, volume, provider)
            VALUES(?,?,?,?,?,?,?,?,?)
            ON CONFLICT(symbol, interval, timestamp) DO UPDATE SET
                open=excluded.open, high=excluded.high, low=excluded.low,
                close=excluded.close, volume=excluded.volume, provider=excluded.provider
        """, list(rows))
        return conn.total_changes - before


def ingest_quotes(frame: pd.DataFrame, path: str | None = None) -> int:
    required = {"Symbol", "Timestamp UTC", "Last", "Provider"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        raise ValueError("Quote frame must include Symbol, Timestamp UTC, Last and Provider.")
    rows = []
    for _, row in frame.iterrows():
        price = float(row["Last"])
        if not np.isfinite(price) or price <= 0:
            continue
        rows.append((str(row["Symbol"]).upper(), str(row["Timestamp UTC"]), price,
                     _num(row.get("Change")), _num(row.get("Change %")), _num(row.get("Volume")), str(row["Provider"])))
    if not rows:
        return 0
    with connect_store(path) as conn:
        before = conn.total_changes
        conn.executemany("""
            INSERT OR REPLACE INTO quote_snapshots(symbol,timestamp,last,change,change_pct,volume,provider)
            VALUES(?,?,?,?,?,?,?)
        """, rows)
        return conn.total_changes - before


def _num(value):
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def read_bars(symbols: Iterable[str] | None = None, interval: str | None = None, path: str | None = None) -> pd.DataFrame:
    query = "SELECT symbol, interval, timestamp, open, high, low, close, volume, provider FROM market_bars WHERE 1=1"
    params: list = []
    if symbols:
        values = [str(s).upper() for s in symbols]
        query += " AND symbol IN (" + ",".join(["?"] * len(values)) + ")"
        params.extend(values)
    if interval:
        query += " AND interval=?"
        params.append(interval)
    query += " ORDER BY timestamp, symbol"
    with connect_store(path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def store_inventory(path: str | None = None) -> pd.DataFrame:
    with connect_store(path) as conn:
        bars = pd.read_sql_query("SELECT symbol, interval, COUNT(*) rows, MIN(timestamp) first_seen, MAX(timestamp) last_seen, COUNT(DISTINCT provider) providers FROM market_bars GROUP BY symbol, interval ORDER BY symbol, interval", conn)
        quotes = pd.read_sql_query("SELECT symbol, COUNT(*) snapshots, MAX(timestamp) latest_snapshot FROM quote_snapshots GROUP BY symbol ORDER BY symbol", conn)
    return bars, quotes


def fetch_history(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    raw = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"No historical data returned for {symbol}.")
    raw = raw.reset_index()
    timestamp_col = "Datetime" if "Datetime" in raw.columns else "Date"
    raw = raw.rename(columns={timestamp_col: "timestamp"})
    return normalize_ohlcv(raw, symbol, interval, "Yahoo Finance")


def warehouse_page() -> None:
    st.title("HISTORICAL MARKET DATA WAREHOUSE")
    st.caption("SQLite OHLCV warehouse · quote snapshot archive · deduplicated ingestion · cross-asset synchronization · data-quality controls.")
    st.info("Storage is local to the Streamlit runtime unless ULIL_MARKET_DB points to a persistent mounted volume. Streamlit-hosted ephemeral storage may reset on restart/redeploy.")
    tab_ingest, tab_view, tab_sync = st.tabs(["INGEST DATA", "WAREHOUSE INVENTORY", "CROSS-ASSET ANALYTICS"])
    with tab_ingest:
        source = st.radio("Ingestion source", ["Yahoo Finance history", "OHLCV CSV", "Latest quote snapshots"], horizontal=True)
        if source == "Yahoo Finance history":
            symbols = st.text_input("Symbols", "BBCA.JK, BBRI.JK, AAPL, MSFT, BTC-USD")
            period = st.selectbox("History period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
            interval = st.selectbox("Bar interval", ["1d", "1wk", "1mo"], index=0)
            if st.button("FETCH AND STORE HISTORY", type="primary"):
                outcomes = []
                for symbol in dict.fromkeys(x.strip().upper() for x in symbols.split(",") if x.strip())[:20]:
                    try:
                        frame = fetch_history(symbol, period, interval)
                        count = ingest_bars(frame)
                        outcomes.append({"Symbol": symbol, "Rows": len(frame), "Stored/updated": count, "Status": "SUCCESS"})
                    except Exception as exc:
                        outcomes.append({"Symbol": symbol, "Rows": 0, "Stored/updated": 0, "Status": str(exc)[:180]})
                st.dataframe(pd.DataFrame(outcomes), use_container_width=True, hide_index=True)
        elif source == "OHLCV CSV":
            uploaded = st.file_uploader("Upload OHLCV CSV", type=["csv"], key="warehouse_ohlcv")
            symbol = st.text_input("Instrument symbol", "AAPL", key="warehouse_symbol")
            interval = st.selectbox("CSV interval", ["1d", "1h", "15m", "5m", "1wk", "1mo"], key="warehouse_interval")
            if uploaded is not None and st.button("VALIDATE AND STORE CSV"):
                try:
                    clean = normalize_ohlcv(pd.read_csv(uploaded), symbol, interval)
                    count = ingest_bars(clean)
                    st.success(f"Validated {len(clean)} bars; {count} rows inserted or updated.")
                    st.dataframe(clean.tail(30), use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(str(exc))
        else:
            st.caption("Archive the latest normalized quote table from the Market Data Feed Control Tower.")
            uploaded = st.file_uploader("Upload normalized quote snapshot CSV", type=["csv"], key="warehouse_quotes")
            if uploaded is not None:
                try:
                    frame = pd.read_csv(uploaded)
                    if st.button("ARCHIVE QUOTE SNAPSHOTS"):
                        st.success(f"Archived {ingest_quotes(frame)} quote records.")
                except Exception as exc:
                    st.error(str(exc))
    with tab_view:
        bars, quotes = store_inventory()
        st.subheader("OHLCV inventory")
        st.dataframe(bars, use_container_width=True, hide_index=True)
        st.subheader("Quote snapshot inventory")
        st.dataframe(quotes, use_container_width=True, hide_index=True)
        if not bars.empty:
            selected = st.multiselect("Inspect instruments", sorted(bars["symbol"].unique().tolist()))
            interval = st.selectbox("Stored interval", sorted(bars[bars.symbol.isin(selected)]["interval"].unique()) if selected else sorted(bars["interval"].unique()))
            if st.button("LOAD STORED SERIES") and selected:
                frame = read_bars(selected, interval)
                st.dataframe(frame, use_container_width=True, hide_index=True)
                st.download_button("EXPORT STORED HISTORY", frame.to_csv(index=False).encode(), "ulil_historical_market_data.csv", "text/csv")
    with tab_sync:
        bars, _ = store_inventory()
        if bars.empty:
            st.info("Ingest at least two instruments to calculate synchronized returns.")
        else:
            available = sorted(bars["symbol"].unique().tolist())
            selected = st.multiselect("Cross-asset universe", available, default=available[:min(8, len(available))])
            intervals = sorted(bars[bars.symbol.isin(selected)]["interval"].unique()) if selected else []
            if selected and intervals:
                interval = st.selectbox("Synchronization interval", intervals)
                data = read_bars(selected, interval)
                if not data.empty:
                    pivot = data.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last").sort_index()
                    aligned = pivot.ffill().dropna(how="all")
                    returns = aligned.pct_change(fill_method=None)
                    st.metric("Synchronized observations", len(aligned))
                    st.subheader("Cross-asset return correlation")
                    st.dataframe(returns.corr(min_periods=3), use_container_width=True)
                    st.subheader("Normalized performance (base 100)")
                    normalized = aligned.divide(aligned.ffill().bfill().iloc[0]).multiply(100)
                    st.line_chart(normalized, use_container_width=True)
                    st.caption("Forward-fill aligns asynchronous bar timestamps; correlation uses pairwise valid observations. Different exchange calendars and currencies are not FX-adjusted.")
