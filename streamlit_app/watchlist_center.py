from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


def _db_path() -> Path:
    return Path(os.environ.get("ULIL_WATCHLIST_DB", ".ulil_watchlist/watchlist.sqlite3"))


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS watchlist (
            symbol TEXT PRIMARY KEY,
            group_name TEXT NOT NULL DEFAULT 'Default',
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS price_alerts (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL CHECK(direction IN ('ABOVE','BELOW')),
            threshold REAL NOT NULL CHECK(threshold > 0),
            enabled INTEGER NOT NULL DEFAULT 1,
            last_price REAL,
            last_state INTEGER,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(symbol) REFERENCES watchlist(symbol) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS alert_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            alert_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL,
            threshold REAL NOT NULL,
            observed_price REAL NOT NULL,
            event_time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(alert_id) REFERENCES price_alerts(alert_id) ON DELETE CASCADE
        );
    """)
    return con


def add_symbol(symbol: str, group_name: str = "Default", notes: str = "",
               db_path: str | Path | None = None) -> bool:
    symbol = str(symbol).strip().upper()
    group_name = str(group_name).strip() or "Default"
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.^=_-]{0,39}", symbol):
        raise ValueError("Symbol must use 1-40 ticker-safe characters (letters, digits, dot, dash, caret, underscore or equals).")
    if len(group_name) > 60 or len(str(notes)) > 500:
        raise ValueError("Group name or notes exceed the allowed length.")
    with _connect(db_path) as con:
        cur = con.execute("INSERT OR IGNORE INTO watchlist(symbol,group_name,notes) VALUES(?,?,?)",
                          (symbol, group_name, str(notes).strip()))
        return cur.rowcount == 1


def remove_symbol(symbol: str, db_path: str | Path | None = None) -> bool:
    with _connect(db_path) as con:
        cur = con.execute("DELETE FROM watchlist WHERE symbol=?", (str(symbol).strip().upper(),))
        return cur.rowcount == 1


def update_symbol_metadata(
    symbol: str,
    group_name: str,
    notes: str = "",
    db_path: str | Path | None = None,
) -> bool:
    """Update a tracked symbol's group and notes without replacing its alert history."""
    symbol = str(symbol).strip().upper()
    group_name = str(group_name).strip() or "Default"
    notes = str(notes).strip()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.^=_-]{0,39}", symbol):
        raise ValueError("Symbol must use 1-40 ticker-safe characters.")
    if len(group_name) > 60 or len(notes) > 500:
        raise ValueError("Group name or notes exceed the allowed length.")
    with _connect(db_path) as con:
        cur = con.execute(
            "UPDATE watchlist SET group_name=?,notes=? WHERE symbol=?",
            (group_name, notes, symbol),
        )
        return cur.rowcount == 1


def get_watchlist(db_path: str | Path | None = None) -> pd.DataFrame:
    with _connect(db_path) as con:
        rows = con.execute('SELECT symbol AS Symbol, group_name AS "Group", notes AS Notes, created_at AS Added FROM watchlist ORDER BY group_name,symbol').fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=["Symbol", "Group", "Notes", "Added"])


def add_price_alert(symbol: str, direction: str, threshold: float,
                    db_path: str | Path | None = None) -> int:
    symbol = str(symbol).strip().upper()
    direction = str(direction).strip().upper()
    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError("Alert threshold must be a finite positive number.")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Alert threshold must be a finite positive number.") from exc
    if direction not in {"ABOVE", "BELOW"}:
        raise ValueError("Alert direction must be ABOVE or BELOW.")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Alert threshold must be finite and greater than zero.")
    with _connect(db_path) as con:
        if not con.execute("SELECT 1 FROM watchlist WHERE symbol=?", (symbol,)).fetchone():
            raise ValueError("Add the symbol to the watchlist before creating an alert.")
        cur = con.execute("INSERT INTO price_alerts(symbol,direction,threshold) VALUES(?,?,?)",
                          (symbol, direction, threshold))
        return int(cur.lastrowid)


def remove_price_alert(alert_id: int, db_path: str | Path | None = None) -> bool:
    with _connect(db_path) as con:
        cur = con.execute("DELETE FROM price_alerts WHERE alert_id=?", (int(alert_id),))
        return cur.rowcount == 1


def get_price_alerts(db_path: str | Path | None = None) -> pd.DataFrame:
    with _connect(db_path) as con:
        rows = con.execute("""SELECT alert_id AS 'Alert ID', symbol AS Symbol,
            direction AS Condition, threshold AS Threshold, enabled AS Enabled,
            last_price AS 'Last Observed Price' FROM price_alerts ORDER BY alert_id DESC""").fetchall()
    return pd.DataFrame([dict(r) for r in rows],
                        columns=["Alert ID", "Symbol", "Condition", "Threshold", "Enabled", "Last Observed Price"])


def evaluate_price_alerts(prices: dict[str, float], db_path: str | Path | None = None) -> pd.DataFrame:
    """Record threshold crossings once per transition; call only on an explicit quote refresh."""
    events = []
    with _connect(db_path) as con:
        con.execute("BEGIN IMMEDIATE")
        rows = con.execute("SELECT * FROM price_alerts WHERE enabled=1 ORDER BY alert_id").fetchall()
        for alert in rows:
            symbol = alert["symbol"]
            raw = prices.get(symbol)
            if isinstance(raw, (bool, np.bool_)):
                continue
            try:
                price = float(raw)
            except (TypeError, ValueError, OverflowError):
                continue
            if not np.isfinite(price) or price <= 0:
                continue
            state = price >= alert["threshold"] if alert["direction"] == "ABOVE" else price <= alert["threshold"]
            previous = alert["last_state"]
            # The first quote establishes a baseline; emit only on a later
            # transition from the non-triggered state into the triggered state.
            crossed = previous is not None and state and int(previous) == 0
            con.execute("UPDATE price_alerts SET last_price=?,last_state=? WHERE alert_id=?",
                        (price, int(state), alert["alert_id"]))
            if crossed:
                con.execute("""INSERT INTO alert_events(alert_id,symbol,direction,threshold,observed_price)
                               VALUES(?,?,?,?,?)""",
                            (alert["alert_id"], symbol, alert["direction"], alert["threshold"], price))
                events.append({"Alert ID": alert["alert_id"], "Symbol": symbol,
                               "Condition": alert["direction"], "Threshold": alert["threshold"],
                               "Observed Price": price})
    return pd.DataFrame(events, columns=["Alert ID", "Symbol", "Condition", "Threshold", "Observed Price"])


def get_alert_history(limit: int = 200, db_path: str | Path | None = None) -> pd.DataFrame:
    if isinstance(limit, (bool, np.bool_)):
        raise ValueError("History limit must be an integer from 1 to 1000.")
    try:
        limit = int(limit)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("History limit must be an integer from 1 to 1000.") from exc
    if limit < 1 or limit > 1000:
        raise ValueError("History limit must be an integer from 1 to 1000.")
    with _connect(db_path) as con:
        rows = con.execute("""SELECT event_id AS 'Event ID', symbol AS Symbol,
            direction AS Condition, threshold AS Threshold, observed_price AS 'Observed Price',
            event_time AS 'Event Time UTC' FROM alert_events ORDER BY event_id DESC LIMIT ?""",
                           (limit,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows],
                        columns=["Event ID", "Symbol", "Condition", "Threshold", "Observed Price", "Event Time UTC"])


@st.cache_data(ttl=180, show_spinner=False)
def _download_quote(symbol: str) -> dict:
    try:
        frame = yf.download(symbol, period="5d", interval="1d", auto_adjust=True,
                            progress=False, threads=False)
        if frame is None or frame.empty or "Close" not in frame:
            return {"Symbol": symbol, "Last": np.nan, "Change %": np.nan, "Quote date": None, "Status": "NO_DATA"}
        close = frame["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = pd.to_numeric(close, errors="coerce").dropna()
        if close.empty:
            return {"Symbol": symbol, "Last": np.nan, "Change %": np.nan, "Quote date": None, "Status": "NO_DATA"}
        last = float(close.iloc[-1])
        change = float((last / close.iloc[-2] - 1) * 100) if len(close) > 1 and close.iloc[-2] else np.nan
        return {"Symbol": symbol, "Last": last, "Change %": change,
                "Quote date": str(close.index[-1]), "Status": "REFERENCE"}
    except Exception:
        return {"Symbol": symbol, "Last": np.nan, "Change %": np.nan, "Quote date": None, "Status": "PROVIDER_ERROR"}



def build_watchlist_performance(
    price_histories: dict[str, pd.Series],
    benchmark_prices: pd.Series | None = None,
) -> pd.DataFrame:
    """Build comparable trailing performance and risk diagnostics from close-price histories."""
    if not isinstance(price_histories, dict) or not price_histories:
        raise ValueError("Provide at least one symbol price history.")
    benchmark = None
    if benchmark_prices is not None:
        if not isinstance(benchmark_prices, pd.Series):
            raise ValueError("Benchmark prices must be supplied as a pandas Series.")
        benchmark = pd.to_numeric(benchmark_prices, errors="coerce")
        benchmark = benchmark.replace([np.inf, -np.inf], np.nan).dropna()
        benchmark = benchmark[benchmark > 0].sort_index()
        benchmark = benchmark[~benchmark.index.duplicated(keep="last")]
        if len(benchmark) < 2:
            benchmark = None

    rows = []
    normalized_symbols = set()
    for raw_symbol, raw_prices in price_histories.items():
        symbol = str(raw_symbol).strip().upper()
        if symbol and symbol in normalized_symbols:
            raise ValueError(f"Duplicate symbol after normalization: {symbol}.")
        if symbol:
            normalized_symbols.add(symbol)
        if not symbol or not isinstance(raw_prices, pd.Series):
            continue
        close = pd.to_numeric(raw_prices, errors="coerce")
        close = close.replace([np.inf, -np.inf], np.nan).dropna()
        close = close[close > 0].sort_index()
        close = close[~close.index.duplicated(keep="last")]
        if len(close) < 2:
            continue
        returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if returns.empty:
            continue
        last = float(close.iloc[-1])
        first = float(close.iloc[0])
        drawdown = close / close.cummax() - 1.0
        delta = close.diff()
        gains = delta.clip(lower=0).rolling(14, min_periods=14).mean()
        losses = -delta.clip(upper=0).rolling(14, min_periods=14).mean()
        rs = gains / losses.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        if len(close) >= 15 and float(losses.iloc[-1]) == 0:
            rsi_value = 100.0 if float(gains.iloc[-1]) > 0 else 50.0
        else:
            rsi_value = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else np.nan

        def trailing_return(observations: int) -> float:
            if len(close) < observations:
                return np.nan
            base = float(close.iloc[-observations])
            return (last / base - 1.0) * 100.0 if base > 0 else np.nan

        relative_1m = np.nan
        beta = annualized_alpha = tracking_error = information_ratio = benchmark_corr = np.nan
        if benchmark is not None:
            aligned = pd.concat([close.rename("asset"), benchmark.rename("benchmark")], axis=1).dropna()
            # A 1M relative return requires 22 aligned daily closes (21 return intervals).
            # Shorter histories must remain unavailable rather than being mislabeled as 1M.
            if len(aligned) >= 22:
                relative_1m = ((aligned["asset"].iloc[-1] / aligned["asset"].iloc[-22] - 1)
                               - (aligned["benchmark"].iloc[-1] / aligned["benchmark"].iloc[-22] - 1)) * 100
            aligned_returns = aligned.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
            if len(aligned_returns) >= 2:
                asset_returns = aligned_returns["asset"]
                benchmark_returns = aligned_returns["benchmark"]
                benchmark_variance = float(benchmark_returns.var(ddof=1))
                if np.isfinite(benchmark_variance) and benchmark_variance > 0:
                    beta = float(asset_returns.cov(benchmark_returns) / benchmark_variance)
                    annualized_alpha = float((asset_returns.mean() - beta * benchmark_returns.mean()) * 252 * 100)
                active_returns = asset_returns - benchmark_returns
                active_volatility = float(active_returns.std(ddof=1) * np.sqrt(252))
                if np.isfinite(active_volatility) and active_volatility > 0:
                    tracking_error = active_volatility * 100
                    information_ratio = float(active_returns.mean() / active_returns.std(ddof=1) * np.sqrt(252))
                if asset_returns.std(ddof=1) > 0 and benchmark_returns.std(ddof=1) > 0:
                    benchmark_corr = float(asset_returns.corr(benchmark_returns))
        downside_returns = returns.clip(upper=0)
        downside_deviation = float(np.sqrt((downside_returns.pow(2)).mean()) * np.sqrt(252))
        sharpe = (float(returns.mean() / returns.std(ddof=1) * np.sqrt(252))
                  if len(returns) > 1 and returns.std(ddof=1) > 0 else np.nan)
        sortino = (float(returns.mean() * 252 / downside_deviation)
                   if downside_deviation > 0 else np.nan)
        annualized_volatility = float(returns.std(ddof=1) * np.sqrt(252) * 100) if len(returns) > 1 else np.nan
        calmar = (float((returns.mean() * 252) / abs(float(drawdown.min())))
                  if float(drawdown.min()) < 0 else np.nan)
        rows.append({
            "Symbol": symbol,
            "Last Close": last,
            "1M Return %": trailing_return(22),
            "3M Return %": trailing_return(66),
            "6M Return %": trailing_return(132),
            "1Y Return %": trailing_return(252),
            "Annualized Volatility %": annualized_volatility,
            "Sharpe Ratio (Rf=0)": sharpe,
            "Sortino Ratio (Rf=0)": sortino,
            "Calmar Ratio": calmar,
            "Maximum Drawdown %": float(drawdown.min() * 100),
            "Beta vs Benchmark": float(beta) if pd.notna(beta) else np.nan,
            "Annualized Alpha vs Benchmark %": float(annualized_alpha) if pd.notna(annualized_alpha) else np.nan,
            "Tracking Error %": float(tracking_error) if pd.notna(tracking_error) else np.nan,
            "Information Ratio": float(information_ratio) if pd.notna(information_ratio) else np.nan,
            "Return Correlation vs Benchmark": float(benchmark_corr) if pd.notna(benchmark_corr) else np.nan,
            "RSI 14": rsi_value,
            "Above MA20": bool(last > close.tail(20).mean()) if len(close) >= 20 else None,
            "Above MA50": bool(last > close.tail(50).mean()) if len(close) >= 50 else None,
            "Distance to 1Y High %": float((last / close.tail(252).max() - 1) * 100) if len(close) >= 252 else np.nan,
            "Relative Return vs Benchmark %": float(relative_1m) if pd.notna(relative_1m) else np.nan,
            "Observations": int(len(close)),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No symbols contain at least two valid positive closing prices.")
    return result.sort_values(["1M Return %", "Symbol"], ascending=[False, True], na_position="last").reset_index(drop=True)


@st.cache_data(ttl=900, show_spinner=False)
def _download_watchlist_history(symbol: str) -> pd.Series:
    try:
        frame = yf.download(symbol, period="2y", interval="1d", auto_adjust=True,
                            progress=False, threads=False)
        if frame is None or frame.empty or "Close" not in frame:
            return pd.Series(dtype=float, name=symbol)
        close = frame["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = pd.to_numeric(close, errors="coerce").dropna()
        close.name = symbol
        return close
    except Exception:
        return pd.Series(dtype=float, name=symbol)


def import_watchlist_csv(frame: pd.DataFrame, db_path: str | Path | None = None) -> dict:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Watchlist import must be a pandas DataFrame.")
    if len(frame) > 10_000:
        raise ValueError("Watchlist import is limited to 10,000 rows per file.")
    columns = {}
    for column in frame.columns:
        key = str(column).strip().casefold()
        if key in columns:
            raise ValueError("CSV contains ambiguous duplicate column names.")
        columns[key] = column
    if "symbol" not in columns:
        raise ValueError("CSV must contain a Symbol column.")
    records = []
    skipped = 0
    for _, row in frame.iterrows():
        raw_symbol = row[columns["symbol"]]
        if pd.isna(raw_symbol) or not str(raw_symbol).strip():
            skipped += 1
            continue
        symbol = str(raw_symbol).strip().upper()
        group_value = row[columns["group"]] if "group" in columns else "Default"
        notes_value = row[columns["notes"]] if "notes" in columns else ""
        group = "Default" if pd.isna(group_value) or not str(group_value).strip() else str(group_value).strip()
        notes = "" if pd.isna(notes_value) else str(notes_value).strip()
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.^=_-]{0,39}", symbol):
            raise ValueError(f"Invalid ticker symbol in import: {symbol[:60]!r}")
        if len(group) > 60 or len(notes) > 500:
            raise ValueError(f"Group or notes exceed the allowed length for {symbol}.")
        records.append((symbol, group, notes))
    # Validate the entire file before writing; one bad row cannot leave a partial import.
    added = 0
    with _connect(db_path) as con:
        con.execute("BEGIN IMMEDIATE")
        for symbol, group, notes in records:
            cur = con.execute(
                "INSERT OR IGNORE INTO watchlist(symbol,group_name,notes) VALUES(?,?,?)",
                (symbol, group, notes),
            )
            added += cur.rowcount
            if cur.rowcount == 0:
                skipped += 1
    return {"added": added, "skipped": skipped}

def set_price_alert_enabled(alert_id: int, enabled: bool, db_path: str | Path | None = None) -> bool:
    if isinstance(alert_id, (bool, np.bool_)) or not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("Alert ID must be an integer and enabled must be boolean.")
    try:
        alert_id = int(alert_id)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Alert ID must be an integer.") from exc
    with _connect(db_path) as con:
        cur=con.execute("UPDATE price_alerts SET enabled=?,last_state=NULL WHERE alert_id=?",
                        (1 if enabled else 0,int(alert_id)))
        return cur.rowcount==1



def watchlist_page() -> None:
    st.title("WATCHLIST & PRICE ALERT CENTER")
    st.caption("Persistent symbol lists, grouped instruments, reference quotes, bulk import and threshold-crossing alert controls.")
    st.info("Quotes are fetched on manual refresh from Yahoo Finance and may be delayed or unavailable. Alerts are evaluated only when you refresh quotes; this is not a streaming or push-alert service.")
    with st.expander("Bulk import watchlist CSV",expanded=False):
        st.caption("Required column: Symbol. Optional columns: Group, Notes.")
        bulk=st.file_uploader("Watchlist CSV",type=["csv"],key="ulil_watchlist_bulk_csv")
        if bulk is not None and st.button("IMPORT SYMBOLS",key="ulil_watchlist_bulk_import",type="primary"):
            try:
                result=import_watchlist_csv(pd.read_csv(bulk))
                st.success(f"Imported {result['added']} symbols; skipped {result['skipped']} existing/blank symbols.")
                st.rerun()
            except (ValueError,pd.errors.ParserError) as exc:
                st.error(str(exc))
    with st.expander("Add single symbol",expanded=False):
        with st.form("ulil_watchlist_add_form"):
            a,b,c=st.columns([1,1,2])
            symbol=a.text_input("Symbol",placeholder="BBCA.JK")
            group=b.text_input("Group",value="Default")
            notes=c.text_input("Notes")
            submitted=st.form_submit_button("ADD SYMBOL",type="primary")
        if submitted:
            try:
                added=add_symbol(symbol,group,notes)
                st.success("Symbol added." if added else "Symbol already exists.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    items=get_watchlist()
    if items.empty:
        st.warning("Watchlist is empty. Add or import symbols to begin.")
        return
    export_col,filter_col=st.columns([1,2])
    with export_col:
        st.download_button("EXPORT WATCHLIST CSV",items.to_csv(index=False).encode(),
                           "ulil_watchlist.csv","text/csv",use_container_width=True)
    groups=["All groups"]+sorted(items["Group"].dropna().astype(str).unique().tolist())
    chosen_group=filter_col.selectbox("Filter group",groups,key="ulil_watchlist_group_filter")
    shown=items if chosen_group=="All groups" else items[items["Group"]==chosen_group]
    st.subheader(f"Tracked instruments · {len(shown)} shown / {len(items)} total")
    st.dataframe(shown,use_container_width=True,hide_index=True)
    with st.expander("Edit symbol group and notes", expanded=False):
        with st.form("ulil_watchlist_metadata_form"):
            edit_symbol = st.selectbox("Symbol to edit", items["Symbol"].tolist(), key="ulil_watchlist_edit_symbol")
            current_row = items.loc[items["Symbol"] == edit_symbol].iloc[0]
            edit_group = st.text_input("Group name", value=str(current_row["Group"]), max_chars=60)
            edit_notes = st.text_area("Notes", value=str(current_row["Notes"]), max_chars=500)
            save_metadata = st.form_submit_button("SAVE SYMBOL DETAILS")
        if save_metadata:
            try:
                if update_symbol_metadata(edit_symbol, edit_group, edit_notes):
                    st.success(f"{edit_symbol} details updated. Existing price alerts and event history are preserved.")
                    st.rerun()
                else:
                    st.warning("Symbol was not found in the watchlist.")
            except ValueError as exc:
                st.error(str(exc))
    with st.form("ulil_watchlist_remove_form"):
        a,b=st.columns([2,1])
        selected_remove=a.selectbox("Remove symbol",items["Symbol"].tolist())
        remove=b.form_submit_button("REMOVE")
    if remove:
        remove_symbol(selected_remove)
        st.rerun()
    symbols=shown["Symbol"].tolist() or items["Symbol"].tolist()
    with st.form("ulil_price_alert_add_form"):
        a,b,c=st.columns([1,1,1])
        alert_symbol=a.selectbox("Alert symbol",items["Symbol"].tolist())
        direction=b.selectbox("Trigger when price is",["ABOVE","BELOW"])
        threshold=c.number_input("Threshold price",min_value=0.000001,value=100.0,step=1.0,format="%.6f")
        create=st.form_submit_button("CREATE PRICE ALERT",type="primary")
    if create:
        try:
            add_price_alert(alert_symbol,direction,threshold)
            st.success("Price alert created.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    st.subheader("Reference quotes")
    if st.button("REFRESH QUOTES & EVALUATE ALERTS",type="primary",use_container_width=True):
        quotes=pd.DataFrame([_download_quote(sym) for sym in symbols])
        prices=dict(zip(quotes["Symbol"],quotes["Last"]))
        events=evaluate_price_alerts(prices)
        st.session_state["ulil_watchlist_quotes"]=quotes
        st.session_state["ulil_watchlist_events"]=events
    quotes=st.session_state.get("ulil_watchlist_quotes")
    if isinstance(quotes,pd.DataFrame) and not quotes.empty:
        st.dataframe(quotes,use_container_width=True,hide_index=True)
        valid=quotes.dropna(subset=["Last"])
        if not valid.empty:
            st.plotly_chart(px.bar(valid,x="Symbol",y="Change %",title="Latest available daily change (%)"),
                            use_container_width=True)
        events=st.session_state.get("ulil_watchlist_events")
        if isinstance(events,pd.DataFrame) and not events.empty:
            st.success(f"{len(events)} price alert(s) crossed on this refresh.")
            st.dataframe(events,use_container_width=True,hide_index=True)
        else:
            st.caption("No new threshold crossings on this refresh.")
    st.subheader("Watchlist performance & technical diagnostics")
    benchmark_symbol = st.text_input("Relative-strength benchmark (optional)", value="^JKSE", key="ulil_watchlist_benchmark")
    if st.button("ANALYZE 2Y PERFORMANCE", key="ulil_watchlist_performance", use_container_width=True):
        performance_symbols = items["Symbol"].tolist()[:40]
        if len(items) > 40:
            st.warning("Performance analysis is limited to the first 40 symbols to control provider requests.")
        with st.spinner("Downloading up to two years of daily reference prices..."):
            histories = {symbol: _download_watchlist_history(symbol) for symbol in performance_symbols}
        benchmark_history = _download_watchlist_history(benchmark_symbol.strip()) if benchmark_symbol.strip() else None
        try:
            performance = build_watchlist_performance(histories, benchmark_history)
            st.session_state["ulil_watchlist_performance_result"] = performance
        except ValueError as exc:
            st.warning(str(exc))
    performance = st.session_state.get("ulil_watchlist_performance_result")
    if isinstance(performance, pd.DataFrame) and not performance.empty:
        st.markdown("#### Risk-adjusted performance overview")
        numeric = performance.copy()
        for column in ("Sharpe Ratio (Rf=0)", "Sortino Ratio (Rf=0)", "Annualized Volatility %",
                       "Maximum Drawdown %", "Relative Return vs Benchmark %"):
            if column in numeric:
                numeric[column] = pd.to_numeric(numeric[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        sharpe_values = numeric["Sharpe Ratio (Rf=0)"].dropna() if "Sharpe Ratio (Rf=0)" in numeric else pd.Series(dtype=float)
        volatility_values = numeric["Annualized Volatility %"].dropna() if "Annualized Volatility %" in numeric else pd.Series(dtype=float)
        drawdown_values = numeric["Maximum Drawdown %"].dropna() if "Maximum Drawdown %" in numeric else pd.Series(dtype=float)
        active_values = numeric["Relative Return vs Benchmark %"].dropna() if "Relative Return vs Benchmark %" in numeric else pd.Series(dtype=float)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Instruments analyzed", f"{len(performance):,}")
        k2.metric("Median Sharpe (Rf=0)", f"{sharpe_values.median():.2f}" if not sharpe_values.empty else "N/A")
        k3.metric("Median annualized volatility", f"{volatility_values.median():.1f}%" if not volatility_values.empty else "N/A")
        k4.metric("Best active return", f"{active_values.max():+.2f} pp" if not active_values.empty else "N/A")
        chart_left, chart_right = st.columns(2)
        with chart_left:
            if not sharpe_values.empty:
                chart_data = numeric.loc[sharpe_values.index].nlargest(12, "Sharpe Ratio (Rf=0)")
                st.plotly_chart(px.bar(chart_data, x="Symbol", y="Sharpe Ratio (Rf=0)",
                                       title="Top risk-adjusted performers (Sharpe, Rf=0)"),
                                use_container_width=True)
        with chart_right:
            if not active_values.empty:
                chart_data = numeric.loc[active_values.index].nlargest(12, "Relative Return vs Benchmark %")
                st.plotly_chart(px.bar(chart_data, x="Symbol", y="Relative Return vs Benchmark %",
                                       title="Top benchmark-relative returns"),
                                use_container_width=True)
        if not drawdown_values.empty:
            st.caption(f"Median maximum drawdown: {drawdown_values.median():.2f}%. Risk ratios assume a zero risk-free rate; benchmark-relative statistics require aligned price observations and are descriptive, not forecasts.")
        st.subheader("Full instrument diagnostics")
        st.dataframe(performance, use_container_width=True, hide_index=True)
        st.download_button("EXPORT PERFORMANCE CSV", performance.to_csv(index=False).encode(),
                           "ulil_watchlist_performance.csv", "text/csv", key="ulil_watchlist_performance_export")

    alerts=get_price_alerts()
    st.subheader("Price alert management")
    if alerts.empty:
        st.caption("No price alerts configured.")
    else:
        st.dataframe(alerts,use_container_width=True,hide_index=True)
        with st.form("ulil_price_alert_toggle_form"):
            alert_ids=alerts["Alert ID"].tolist()
            selected_alert=st.selectbox("Alert ID",alert_ids)
            selected_row=alerts.loc[alerts["Alert ID"]==selected_alert].iloc[0]
            enabled=st.checkbox("Alert enabled",value=bool(selected_row["Enabled"]))
            save=st.form_submit_button("SAVE ALERT STATE")
        if save:
            set_price_alert_enabled(int(selected_alert),enabled)
            st.success("Alert state updated.")
            st.rerun()
        with st.form("ulil_price_alert_remove_form"):
            alert_id=st.selectbox("Delete alert ID",alerts["Alert ID"].tolist())
            delete=st.form_submit_button("DELETE ALERT")
        if delete:
            remove_price_alert(int(alert_id))
            st.rerun()
    history=get_alert_history()
    st.subheader("Alert event history")
    if history.empty:
        st.caption("No alert events recorded yet.")
    else:
        st.dataframe(history,use_container_width=True,hide_index=True)
        st.download_button("EXPORT ALERT HISTORY CSV",history.to_csv(index=False).encode(),
                           "ulil_watchlist_alert_history.csv","text/csv")
    st.caption("SQLite persistence uses ULIL_WATCHLIST_DB or the local .ulil_watchlist folder. Streamlit Cloud filesystems may be ephemeral unless a persistent disk is configured. No broker routing, exchange-native alerts, websocket stream, or order execution.")
