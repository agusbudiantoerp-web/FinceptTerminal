from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from trade_visualization import build_trade_blotter_analytics


def calendars_page():
    st.title("EVENT & CORPORATE ACTION CALENDAR")
    st.caption("Provider-supplied earnings dates and corporate actions. Coverage varies by ticker; no events are fabricated.")
    tickers = st.text_input("Tickers (comma-separated)", "BBCA.JK, BBRI.JK, AAPL, MSFT", key="calendar_tickers")
    rows, errors = [], []
    for symbol in [x.strip().upper() for x in tickers.split(",") if x.strip()][:20]:
        try:
            ticker = yf.Ticker(symbol)
            try:
                earnings = ticker.get_earnings_dates(limit=12)
                if earnings is not None and not earnings.empty:
                    for date, row in earnings.iterrows():
                        rows.append({"Date": pd.Timestamp(date), "Ticker": symbol, "Event": "Earnings date", "Detail": str(row.get("EPS Estimate", ""))})
            except Exception:
                pass
            try:
                actions = ticker.actions
                if actions is not None and not actions.empty:
                    for date, row in actions.tail(24).iterrows():
                        if float(row.get("Dividends", 0) or 0):
                            rows.append({"Date": pd.Timestamp(date), "Ticker": symbol, "Event": "Dividend", "Detail": str(row.get("Dividends"))})
                        if float(row.get("Stock Splits", 0) or 0):
                            rows.append({"Date": pd.Timestamp(date), "Ticker": symbol, "Event": "Stock split", "Detail": str(row.get("Stock Splits"))})
            except Exception:
                pass
        except Exception as exc:
            errors.append(f"{symbol}: {type(exc).__name__}")
    frame = pd.DataFrame(rows)
    if frame.empty:
        st.info("Belum ada tanggal earnings atau corporate action yang dikembalikan provider untuk ticker tersebut.")
    else:
        frame["Date"] = pd.to_datetime(frame["Date"], utc=True, errors="coerce")
        frame = frame.dropna(subset=["Date"]).sort_values("Date", ascending=False)
        st.metric("EVENTS RETURNED", len(frame))
        st.dataframe(frame, use_container_width=True, hide_index=True)
        st.download_button("EXPORT EVENTS CSV", frame.to_csv(index=False).encode("utf-8"), "terminal_events.csv", "text/csv")
    if errors:
        st.caption("Provider errors: " + ", ".join(errors))
    st.subheader("Economic event calendar")
    st.info("Kalender makro resmi memerlukan feed terstruktur dari provider (mis. FRED release calendar dengan API key). Modul ini tidak menampilkan tanggal ekonomi perkiraan atau data sintetis. Tambahkan file CSV kalender Anda untuk melihat agenda.")
    upload = st.file_uploader("Import economic calendar CSV", type=["csv"], key="economic_calendar_csv")
    if upload:
        try:
            imported = pd.read_csv(upload)
            st.dataframe(imported, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"CSV tidak dapat dibaca: {exc}")


def algo_paper_page(history_fn):
    st.title("ALGO STRATEGY LAB & TRADE VISUALIZER")
    st.caption("Signal research and historical paper simulation only. This module never routes orders to a broker.")
    a, b, c = st.columns(3)
    with a:
        symbol = st.text_input("Ticker", "BBCA.JK", key="algo_symbol").strip().upper()
    with b:
        fast = int(st.number_input("Fast moving average", min_value=2, max_value=100, value=20))
    with c:
        slow = int(st.number_input("Slow moving average", min_value=3, max_value=300, value=50))
    d, e, f = st.columns(3)
    with d:
        capital = float(st.number_input("Initial capital", min_value=1000.0, value=100000000.0, step=1000000.0))
    with e:
        fee_bps = float(st.number_input("One-way transaction cost (bps)", min_value=0.0, max_value=500.0, value=15.0))
    with f:
        exposure = float(st.number_input("Target exposure (%)", min_value=1.0, max_value=100.0, value=100.0)) / 100
    if slow <= fast:
        st.warning("Slow moving average harus lebih besar dari fast moving average.")
        return
    data = history_fn(symbol, "5y")
    if data is None or data.empty or "Close" not in data:
        st.warning("Historical price data unavailable for this ticker.")
        return
    close = data["Close"].astype(float).dropna()
    if len(close) <= slow + 2:
        st.warning("Insufficient price history for selected moving averages.")
        return
    signals = pd.DataFrame(index=close.index)
    signals["Close"] = close
    signals["Fast MA"] = close.rolling(fast).mean()
    signals["Slow MA"] = close.rolling(slow).mean()
    signals["Target"] = (signals["Fast MA"] > signals["Slow MA"]).astype(float) * exposure
    signals["Position"] = signals["Target"].shift(1).fillna(0.0)
    signals["Asset Return"] = close.pct_change().fillna(0.0)
    signals["Turnover"] = signals["Position"].diff().abs().fillna(signals["Position"].abs())
    signals["Strategy Return"] = signals["Position"] * signals["Asset Return"] - signals["Turnover"] * fee_bps / 10000
    signals["Equity"] = capital * (1 + signals["Strategy Return"]).cumprod()
    benchmark = capital * close / close.iloc[0]
    total = (signals["Equity"].iloc[-1] / capital - 1) * 100
    bench = (benchmark.iloc[-1] / capital - 1) * 100
    vol = signals["Strategy Return"].std() * np.sqrt(252) * 100
    dd = (signals["Equity"] / signals["Equity"].cummax() - 1).min() * 100
    c1, c2, c3, c4 = st.columns(4)
    for col, (label, value) in zip([c1,c2,c3,c4], [
        ("STRATEGY RETURN", f"{total:+.2f}%"), ("BUY & HOLD", f"{bench:+.2f}%"),
        ("ANNUALIZED VOL.", f"{vol:.2f}%"), ("MAX DRAWDOWN", f"{dd:.2f}%")]):
        with col:
            st.metric(label, value)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=signals.index, y=signals["Equity"], name="Strategy equity"))
    fig.add_trace(go.Scatter(x=benchmark.index, y=benchmark, name="Buy & hold", line=dict(dash="dash")))
    fig.update_layout(template="plotly_dark", height=420, title=f"{symbol} · Strategy vs benchmark", yaxis_title="Portfolio value")
    st.plotly_chart(fig, use_container_width=True)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=close.index, y=close, name="Close"))
    fig2.add_trace(go.Scatter(x=signals.index, y=signals["Fast MA"], name=f"MA {fast}"))
    fig2.add_trace(go.Scatter(x=signals.index, y=signals["Slow MA"], name=f"MA {slow}"))
    buys = signals[(signals["Target"].diff() > 0) & (signals["Target"] > 0)]
    sells = signals[(signals["Target"].diff() < 0) & (signals["Target"] == 0)]
    fig2.add_trace(go.Scatter(x=buys.index, y=buys["Close"], mode="markers", name="Entry signal", marker=dict(symbol="triangle-up", size=10)))
    fig2.add_trace(go.Scatter(x=sells.index, y=sells["Close"], mode="markers", name="Exit signal", marker=dict(symbol="triangle-down", size=10)))
    fig2.update_layout(template="plotly_dark", height=480, title="Trade visualization · signals execute next bar")
    st.plotly_chart(fig2, use_container_width=True)
    trades = signals.loc[signals["Turnover"] > 0, ["Close","Target","Turnover","Strategy Return"]].copy()
    st.subheader("Signal and rebalance log")
    st.dataframe(trades.tail(250), use_container_width=True)
    st.download_button("EXPORT STRATEGY LOG CSV", trades.to_csv().encode("utf-8"), "algo_strategy_log.csv", "text/csv")
    st.subheader("External Trade Blotter · FIFO P&L Overlay")
    st.caption("Optional CSV analysis of executed BUY/SELL records. Long-only FIFO accounting; sell-before-buy and oversell records are rejected. No broker connection or order routing.")
    blotter_file = st.file_uploader("Upload trade blotter CSV (Date, Side, Quantity, Price)", type=["csv"], key="trade_viz_blotter")
    if blotter_file is not None:
        try:
            blotter = pd.read_csv(blotter_file)
            ledger, summary = build_trade_blotter_analytics(blotter, float(close.iloc[-1]), fee_bps)
            metric_cols = st.columns(4)
            metric_items = [("REALIZED P&L", summary["Realized P&L (gross)"]),
                            ("UNREALIZED P&L", summary["Unrealized P&L (gross)"]),
                            ("FEES", summary["Fees"]), ("NET P&L", summary["Net P&L after fees"])]
            for col, (label, value) in zip(metric_cols, metric_items):
                col.metric(label, f"{value:,.2f}")
            overlay = go.Figure()
            overlay.add_trace(go.Scatter(x=close.index, y=close, name="Close price"))
            dates = pd.to_datetime(ledger["Date"], utc=True).dt.tz_convert(None)
            buy_rows = ledger[ledger["Side"] == "BUY"]
            sell_rows = ledger[ledger["Side"] == "SELL"]
            if not buy_rows.empty:
                overlay.add_trace(go.Scatter(x=pd.to_datetime(buy_rows["Date"], utc=True).dt.tz_convert(None), y=buy_rows["Price"], mode="markers", name="Executed BUY", marker=dict(symbol="triangle-up", size=11)))
            if not sell_rows.empty:
                overlay.add_trace(go.Scatter(x=pd.to_datetime(sell_rows["Date"], utc=True).dt.tz_convert(None), y=sell_rows["Price"], mode="markers", name="Executed SELL", marker=dict(symbol="triangle-down", size=11)))
            overlay.update_layout(template="plotly_dark", height=460, title=f"{symbol} · Executed trade blotter overlay", yaxis_title="Price")
            st.plotly_chart(overlay, use_container_width=True)
            st.dataframe(ledger, use_container_width=True, hide_index=True)
            st.download_button("EXPORT FIFO TRADE LEDGER CSV", ledger.to_csv(index=False).encode("utf-8"), "ulil_fifo_trade_ledger.csv", "text/csv")
            st.json(summary)
        except Exception as exc:
            st.error(f"Trade blotter validation failed: {exc}")

    st.warning("Backtest is a simplified long/cash moving-average strategy. Signals are shifted one bar to reduce look-ahead bias. It excludes taxes, market impact, borrow costs, intraday execution, survivorship bias, and corporate-action validation. Historical results do not predict future returns.")


def build_notes_export(notes: str) -> bytes:
    if not isinstance(notes, str):
        raise ValueError("Research notes must be text.")
    if len(notes) > 500000:
        raise ValueError("Research notes exceed the 500 KB text limit.")
    return notes.encode("utf-8")


def notes_settings_page():
    st.title("TERMINAL NOTES & PREFERENCES")
    st.caption("Session-scoped workspace notes and display preferences.")
    if "terminal_notes" not in st.session_state:
        st.session_state.terminal_notes = ""
    st.session_state.terminal_notes = st.text_area("Research notes (Markdown)", value=st.session_state.terminal_notes, height=300, key="terminal_notes_editor")
    st.download_button("EXPORT NOTES MARKDOWN", build_notes_export(st.session_state.terminal_notes), "ulil_terminal_notes.md", "text/markdown")
    st.info("Notes are stored in the current Streamlit session only. Persistent cloud storage and account synchronization are not enabled.")
