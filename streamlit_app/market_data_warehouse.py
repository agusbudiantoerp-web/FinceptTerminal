from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import streamlit as st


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
    symbol_value, interval_value, provider_value = (str(v).strip() for v in (symbol, interval, provider))
    if not symbol_value or symbol_value.lower() in {"nan", "none"}:
        raise ValueError("Instrument symbol is required.")
    if not interval_value or interval_value.lower() in {"nan", "none"}:
        raise ValueError("Bar interval is required.")
    if not provider_value or provider_value.lower() in {"nan", "none"}:
        raise ValueError("Data provider is required.")
    source = frame.copy()
    source.columns = [str(c).strip().lower().replace(" ", "_") for c in source.columns]
    if source.columns.has_duplicates or any(not str(c).strip() for c in source.columns):
        raise ValueError("OHLCV columns must be unique and non-empty after normalization.")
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
    if any(source[col].map(lambda value: isinstance(value, (bool, np.bool_))).any()
           for col in required + (["volume"] if "volume" in source.columns else [])):
        raise ValueError("OHLCV numeric fields cannot contain boolean values.")
    source["timestamp"] = pd.to_datetime(source["timestamp"], utc=True, errors="coerce")
    for col in required + ["volume"]:
        source[col] = pd.to_numeric(source[col], errors="coerce")
    if np.isinf(source[required + ["volume"]].to_numpy(dtype=float)).any():
        raise ValueError("OHLCV prices and volume must be finite.")
    source = source.dropna(subset=["timestamp"] + required)
    numeric_cols = required + ["volume"]
    finite_mask = np.isfinite(source[numeric_cols].fillna(0).to_numpy(dtype=float)).all(axis=1)
    source = source[finite_mask & (source[required] > 0).all(axis=1)]
    valid_range = (source["high"] >= source[["open", "close", "low"]].max(axis=1)) & (source["low"] <= source[["open", "close", "high"]].min(axis=1))
    source = source[valid_range & (source["volume"].isna() | (source["volume"] >= 0))]
    if source.empty:
        raise ValueError("No valid finite OHLCV rows remain after quality checks.")
    source["symbol"] = symbol_value.upper()
    source["interval"] = interval_value
    source["provider"] = provider_value
    source["timestamp"] = source["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    source = source[BAR_COLUMNS].drop_duplicates(["symbol", "interval", "timestamp"], keep="last")
    return source.sort_values("timestamp").reset_index(drop=True)


def ingest_bars(frame: pd.DataFrame, path: str | None = None) -> int:
    if frame is None or frame.empty:
        return 0
    if frame.columns.has_duplicates:
        raise ValueError("Warehouse ingestion columns must be unique.")
    missing = [column for column in BAR_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Normalized bars are missing columns: " + ", ".join(missing))
    clean = frame[BAR_COLUMNS].copy()
    numeric_input = [column for column in ("open", "high", "low", "close", "volume") if column in clean]
    if any(clean[column].map(lambda value: isinstance(value, (bool, np.bool_))).any()
           for column in numeric_input):
        raise ValueError("Warehouse numeric fields cannot contain boolean values.")
    for column in ("symbol", "interval", "provider", "timestamp"):
        clean[column] = clean[column].astype("string").str.strip()
        if clean[column].isna().any() or clean[column].eq("").any():
            raise ValueError(f"Warehouse {column} values cannot be blank.")
    parsed_timestamps = pd.to_datetime(clean["timestamp"], utc=True, errors="coerce")
    if parsed_timestamps.isna().any():
        raise ValueError("Warehouse timestamps must be valid UTC-convertible datetimes.")
    clean["timestamp"] = parsed_timestamps.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    for column in ("open", "high", "low", "close"):
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean["volume"] = pd.to_numeric(clean["volume"], errors="coerce")
    prices = clean[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Warehouse OHLC prices must be finite and positive.")
    if not ((clean["high"] >= clean[["open", "low", "close"]].max(axis=1)) &
            (clean["low"] <= clean[["open", "high", "close"]].min(axis=1))).all():
        raise ValueError("Warehouse OHLC high/low range is inconsistent.")
    volume = clean["volume"].dropna().to_numpy(dtype=float)
    if not np.isfinite(volume).all() or (volume < 0).any():
        raise ValueError("Warehouse volume must be finite and nonnegative.")
    if clean.duplicated(["symbol", "interval", "timestamp"]).any():
        raise ValueError("Duplicate symbol/interval/timestamp keys found in ingestion batch.")
    rows = clean[BAR_COLUMNS].itertuples(index=False, name=None)
    with connect_store(path) as conn:
        before = conn.total_changes
        conn.executemany("""
            INSERT INTO market_bars(symbol, interval, timestamp, open, high, low, close, volume, provider)
            VALUES(?,?,?,?,?,?,?,?,?)
            ON CONFLICT(symbol, interval, timestamp) DO UPDATE SET
                open=excluded.open, high=excluded.high, low=excluded.low,
                close=excluded.close, volume=excluded.volume, provider=excluded.provider
            WHERE market_bars.open IS NOT excluded.open
               OR market_bars.high IS NOT excluded.high
               OR market_bars.low IS NOT excluded.low
               OR market_bars.close IS NOT excluded.close
               OR market_bars.volume IS NOT excluded.volume
               OR market_bars.provider IS NOT excluded.provider
        """, list(rows))
        return conn.total_changes - before


def ingest_quotes(frame: pd.DataFrame, path: str | None = None) -> int:
    required = {"Symbol", "Timestamp UTC", "Last", "Provider"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        raise ValueError("Quote frame must include Symbol, Timestamp UTC, Last and Provider.")
    if frame.columns.has_duplicates:
        raise ValueError("Quote archive columns must be unique.")
    rows = []
    for _, row in frame.iterrows():
        symbol = str(row["Symbol"]).strip().upper()
        parsed_timestamp = pd.to_datetime(row["Timestamp UTC"], utc=True, errors="coerce")
        timestamp = parsed_timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ") if pd.notna(parsed_timestamp) else ""
        provider = str(row["Provider"]).strip()
        price = _num(row["Last"])
        if not symbol or symbol.lower() in {"nan", "none"} or not timestamp:
            continue
        if not provider or provider.lower() in {"nan", "none"} or price is None or price <= 0:
            continue
        volume = _num(row.get("Volume"))
        if volume is not None and volume < 0:
            continue
        rows.append((symbol, timestamp, price,
                     _num(row.get("Change")), _num(row.get("Change %")), volume, provider))
    if not rows:
        return 0
    with connect_store(path) as conn:
        before = conn.total_changes
        conn.executemany("""
            INSERT OR REPLACE INTO quote_snapshots(symbol,timestamp,last,change,change_pct,volume,provider)
            VALUES(?,?,?,?,?,?,?)
        """, rows)
        return conn.total_changes - before



def archive_feed_snapshot(frame: pd.DataFrame, path: str | None = None) -> int:
    """Archive validated Market Feed Control Tower quotes into the durable quote warehouse."""
    required = {"Symbol", "Provider", "Last", "Timestamp UTC"}
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Market feed snapshot is empty.")
    if frame.columns.has_duplicates:
        raise ValueError("Market feed snapshot columns must be unique.")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Market feed snapshot is missing: " + ", ".join(missing))
    data = frame.copy()
    data["Last"] = pd.to_numeric(data["Last"], errors="coerce")
    data["Timestamp UTC"] = pd.to_datetime(data["Timestamp UTC"], utc=True, errors="coerce")
    data["Symbol"] = data["Symbol"].astype("string").str.strip().str.upper()
    data["Provider"] = data["Provider"].astype("string").str.strip()
    valid = data["Last"].notna()
    if not valid.any():
        raise ValueError("Snapshot contains no valid provider quotes to archive.")
    data = data.loc[valid].copy()
    if (data["Symbol"].isna() | data["Symbol"].eq("") |
            data["Provider"].isna() | data["Provider"].eq("") |
            data["Timestamp UTC"].isna() |
            ~np.isfinite(data["Last"]) | data["Last"].le(0)).any():
        raise ValueError("Valid quote rows require symbol, provider, timestamp and finite positive price.")
    normalized = pd.DataFrame({
        "Symbol": data["Symbol"],
        "Timestamp UTC": data["Timestamp UTC"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "Last": data["Last"],
        "Change": pd.to_numeric(data.get("Change", np.nan), errors="coerce"),
        "Change %": pd.to_numeric(data.get("Change %", np.nan), errors="coerce"),
        "Volume": pd.to_numeric(data.get("Volume", np.nan), errors="coerce"),
        "Provider": data["Provider"],
    })
    return ingest_quotes(normalized, path)


def _num(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def read_bars(symbols: Iterable[str] | None = None, interval: str | None = None,
              path: str | None = None, start: str | None = None,
              end: str | None = None, limit: int = 100000) -> pd.DataFrame:
    """Read a bounded, parameterized OHLCV slice from the local warehouse."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1_000_000:
        raise ValueError("Warehouse row limit must be an integer from 1 to 1,000,000.")
    query = "SELECT symbol, interval, timestamp, open, high, low, close, volume, provider FROM market_bars WHERE 1=1"
    params: list = []
    if symbols is not None:
        values = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
        if not values:
            return pd.DataFrame(columns=BAR_COLUMNS)
        if len(values) > 500:
            raise ValueError("At most 500 symbols can be queried at once.")
        query += " AND symbol IN (" + ",".join(["?"] * len(values)) + ")"
        params.extend(values)
    if interval:
        query += " AND interval=?"
        params.append(str(interval))
    for label, value, operator in (("start", start, ">="), ("end", end, "<=")):
        if value:
            parsed = pd.to_datetime(value, utc=True, errors="coerce")
            if pd.isna(parsed):
                raise ValueError(f"Warehouse {label} date is invalid.")
            query += f" AND timestamp {operator} ?"
            params.append(parsed.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
    if start and end and pd.to_datetime(start, utc=True) > pd.to_datetime(end, utc=True):
        raise ValueError("Warehouse start date must not be after end date.")
    query += " ORDER BY timestamp DESC, symbol LIMIT ?"
    params.append(limit)
    with connect_store(path) as conn:
        result = pd.read_sql_query(query, conn, params=params)
    return result.sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def read_quotes(symbols: Iterable[str] | None = None, path: str | None = None,
                limit: int = 100000) -> pd.DataFrame:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1_000_000:
        raise ValueError("Quote row limit must be an integer from 1 to 1,000,000.")
    query = "SELECT symbol, timestamp, last, change, change_pct, volume, provider FROM quote_snapshots WHERE 1=1"
    params: list = []
    if symbols is not None:
        values = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
        if not values:
            return pd.DataFrame(columns=["symbol", "timestamp", "last", "change", "change_pct", "volume", "provider"])
        if len(values) > 500:
            raise ValueError("At most 500 symbols can be queried at once.")
        query += " AND symbol IN (" + ",".join(["?"] * len(values)) + ")"
        params.extend(values)
    query += " ORDER BY timestamp DESC, symbol LIMIT ?"
    params.append(limit)
    with connect_store(path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def store_inventory(path: str | None = None) -> pd.DataFrame:
    with connect_store(path) as conn:
        bars = pd.read_sql_query("SELECT symbol, interval, COUNT(*) rows, MIN(timestamp) first_seen, MAX(timestamp) last_seen, COUNT(DISTINCT provider) providers FROM market_bars GROUP BY symbol, interval ORDER BY symbol, interval", conn)
        quotes = pd.read_sql_query("SELECT symbol, COUNT(*) snapshots, MAX(timestamp) latest_snapshot FROM quote_snapshots GROUP BY symbol ORDER BY symbol", conn)
    return bars, quotes



_EXPECTED_INTERVAL_SECONDS = {"1m":60,"5m":300,"15m":900,"30m":1800,"1h":3600,"4h":14400,"1d":86400,"1wk":604800,"1mo":2592000}

def build_warehouse_quality_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize OHLCV integrity, nominal gaps, return outliers and provenance."""
    columns = ["Symbol","Interval","Rows","Providers","First UTC","Last UTC","Missing Volume","Invalid OHLC","Duplicate Keys","Return Outliers","Estimated Gaps","Quality Status"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)
    if not set(BAR_COLUMNS).issubset(frame.columns):
        raise ValueError("Warehouse quality input must contain normalized OHLCV columns.")
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    rows = []
    for (symbol, interval), group in data.groupby(["symbol","interval"], dropna=False, sort=True):
        group = group.sort_values("timestamp")
        ohlc = group[["open","high","low","close"]]
        invalid = (ohlc.isna().any(axis=1) | (ohlc <= 0).any(axis=1)
                   | (group["high"] < group[["open","low","close"]].max(axis=1))
                   | (group["low"] > group[["open","high","close"]].min(axis=1))
                   | (group["volume"].notna() & (group["volume"] < 0)))
        returns = pd.to_numeric(group["close"], errors="coerce").pct_change(fill_method=None)
        outliers = returns.abs().gt(0.50) & returns.notna()
        duplicates = int(group.duplicated(["symbol","interval","timestamp"]).sum())
        stamps = group["timestamp"].dropna().sort_values()
        expected = _EXPECTED_INTERVAL_SECONDS.get(str(interval))
        gaps = 0
        if expected and len(stamps) > 1:
            seconds = stamps.diff().dt.total_seconds().dropna()
            gaps = int(np.maximum(np.floor(seconds / expected).astype(int) - 1, 0).sum())
        flags = []
        if int(invalid.sum()): flags.append("INVALID_OHLCV")
        if duplicates: flags.append("DUPLICATE_KEYS")
        if int(outliers.sum()): flags.append("LARGE_RETURN")
        if gaps: flags.append("TIME_GAPS")
        rows.append({
            "Symbol": str(symbol), "Interval": str(interval), "Rows": len(group),
            "Providers": int(group["provider"].nunique(dropna=True)),
            "First UTC": stamps.min().isoformat() if len(stamps) else None,
            "Last UTC": stamps.max().isoformat() if len(stamps) else None,
            "Missing Volume": int(group["volume"].isna().sum()),
            "Invalid OHLC": int(invalid.sum()), "Duplicate Keys": duplicates,
            "Return Outliers": int(outliers.sum()), "Estimated Gaps": gaps,
            "Quality Status": "|".join(flags) if flags else "PASS",
        })
    return pd.DataFrame(rows, columns=columns)



def build_synchronized_returns(frame: pd.DataFrame, alignment: str = "strict",
                               min_observations: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build cross-asset returns without silently manufacturing prices or returns."""
    if alignment not in {"strict", "forward_fill"}:
        raise ValueError("Alignment must be strict or forward_fill.")
    if isinstance(min_observations, bool) or not isinstance(min_observations, int) or min_observations < 2:
        raise ValueError("Minimum observations must be an integer of at least 2.")
    if not isinstance(frame, pd.DataFrame) or frame.empty or not set(BAR_COLUMNS).issubset(frame.columns):
        raise ValueError("Synchronized return input must contain normalized OHLCV columns.")
    data = frame[["symbol", "interval", "timestamp", "close"]].copy()
    data["symbol"] = data["symbol"].astype("string").str.strip().str.upper()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    if (data["symbol"].isna().any() or data["symbol"].eq("").any()
            or data["timestamp"].isna().any()
            or not np.isfinite(data["close"].to_numpy(dtype=float)).all()
            or data["close"].le(0).any()):
        raise ValueError("Symbols, timestamps and finite positive close prices are required.")
    if data["interval"].nunique(dropna=False) != 1:
        raise ValueError("All synchronized instruments must use the same interval.")
    if data.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate symbol/timestamp bars cannot be synchronized.")
    if data["symbol"].nunique() < 2:
        raise ValueError("At least two instruments are required.")
    closes = data.pivot(index="timestamp", columns="symbol", values="close").sort_index()
    closes = closes.dropna(how="any") if alignment == "strict" else closes.ffill().dropna(how="any")
    returns = closes.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < min_observations:
        raise ValueError(f"Only {len(returns)} synchronized return observations; at least {min_observations} are required.")
    return closes, returns


def warehouse_integrity_check(path: str | None = None) -> dict[str, str]:
    with connect_store(path) as conn:
        quick = str(conn.execute("PRAGMA quick_check").fetchone()[0])
        foreign = conn.execute("PRAGMA foreign_key_check").fetchall()
        bars = int(conn.execute("SELECT COUNT(*) FROM market_bars").fetchone()[0])
        quotes = int(conn.execute("SELECT COUNT(*) FROM quote_snapshots").fetchone()[0])
    return {"SQLite quick_check": quick,
            "Foreign-key check": "PASS" if not foreign else f"FAIL ({len(foreign)} violations)",
            "OHLCV rows": str(bars), "Quote snapshots": str(quotes)}

def fetch_history(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    import yfinance as yf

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
    tab_ingest, tab_view, tab_sync, tab_quality, tab_query = st.tabs(["INGEST DATA", "WAREHOUSE INVENTORY", "CROSS-ASSET ANALYTICS", "QUALITY & INTEGRITY", "QUERY & EXPORT"])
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
                alignment_label = st.radio(
                    "Calendar alignment",
                    ["Strict common timestamps (no fill)", "Forward-fill (diagnostic only)"],
                    horizontal=True,
                    help="Strict mode excludes timestamps not present for every selected instrument. Forward-fill can create zero returns on closed-market dates.",
                )
                alignment = "strict" if alignment_label.startswith("Strict") else "forward_fill"
                data = read_bars(selected, interval)
                if not data.empty:
                    try:
                        aligned, returns = build_synchronized_returns(data, alignment=alignment, min_observations=3)
                        st.metric("Synchronized return observations", len(returns))
                        st.subheader("Cross-asset return correlation")
                        st.dataframe(returns.corr(min_periods=3), use_container_width=True)
                        st.subheader("Normalized performance (base 100)")
                        normalized = aligned.divide(aligned.iloc[0]).multiply(100)
                        st.line_chart(normalized, use_container_width=True)
                        if alignment == "strict":
                            st.caption("Strict common timestamps only; no missing prices are filled. Different currencies are not FX-adjusted.")
                        else:
                            st.warning("Forward-fill is diagnostic only and may create artificial zero returns across non-overlapping market sessions.")
                    except ValueError as exc:
                        st.warning(str(exc))

    with tab_quality:
        st.subheader("Warehouse integrity checks")
        integrity = warehouse_integrity_check()
        cols = st.columns(4)
        for col, (label, value) in zip(cols, integrity.items()):
            col.metric(label.upper(), value)
        report = build_warehouse_quality_report(read_bars())
        st.subheader("OHLCV quality by instrument")
        if report.empty:
            st.info("No OHLCV records have been ingested.")
        else:
            st.dataframe(report, use_container_width=True, hide_index=True)
            st.metric("Flagged instrument/interval groups", int((report["Quality Status"] != "PASS").sum()))
            st.download_button("EXPORT WAREHOUSE QUALITY REPORT",
                               report.to_csv(index=False).encode("utf-8"),
                               "ulil_market_warehouse_quality.csv", "text/csv")
            st.caption("Estimated gaps use nominal elapsed-time intervals and may flag weekends, holidays or market closures. Large returns are review thresholds, not proof of bad data.")
    with tab_query:
        st.subheader("Bounded warehouse query")
        bars, quotes = store_inventory()
        bar_symbols = set(bars["symbol"].dropna().tolist()) if not bars.empty else set()
        quote_symbols = set(quotes["symbol"].dropna().tolist()) if not quotes.empty else set()
        symbols = sorted(bar_symbols | quote_symbols)
        chosen = st.multiselect("Query instruments", symbols, default=symbols[:min(10, len(symbols))])
        mode = st.radio("Dataset", ["OHLCV bars", "Quote snapshots"], horizontal=True)
        limit = st.number_input("Maximum rows", min_value=1, max_value=100000, value=10000, step=1000)
        if mode == "OHLCV bars":
            intervals = sorted(bars[bars["symbol"].isin(chosen)]["interval"].unique().tolist()) if chosen and not bars.empty else []
            interval = st.selectbox("Bar interval filter", ["All"] + intervals)
            start = st.text_input("Start date (UTC, optional YYYY-MM-DD)", "")
            end = st.text_input("End date (UTC, optional YYYY-MM-DD)", "")
            if st.button("RUN OHLCV QUERY", type="primary"):
                try:
                    frame = read_bars(chosen, None if interval == "All" else interval, start=start.strip() or None, end=end.strip() or None, limit=int(limit))
                    st.dataframe(frame, use_container_width=True, hide_index=True)
                    st.caption(str(len(frame)) + " rows returned. Query is parameterized and bounded.")
                    st.download_button("EXPORT QUERY RESULT CSV", frame.to_csv(index=False).encode("utf-8"), "ulil_warehouse_query.csv", "text/csv")
                except Exception as exc:
                    st.error("Query rejected: " + type(exc).__name__ + ": " + str(exc))
        elif st.button("RUN QUOTE QUERY", type="primary"):
            try:
                frame = read_quotes(chosen, limit=int(limit))
                st.dataframe(frame, use_container_width=True, hide_index=True)
                st.caption(str(len(frame)) + " quote snapshots returned.")
                st.download_button("EXPORT QUOTE QUERY CSV", frame.to_csv(index=False).encode("utf-8"), "ulil_quote_query.csv", "text/csv")
            except Exception as exc:
                st.error("Query rejected: " + type(exc).__name__ + ": " + str(exc))
