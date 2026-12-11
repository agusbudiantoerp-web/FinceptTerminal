from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


def _normalize_bars(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.columns = [str(c).strip().title() for c in data.columns]
    aliases = {"Adj Close": "Close"}
    if "Close" not in data and "Adj Close" in data:
        data["Close"] = data["Adj Close"]
    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("Kolom OHLC wajib tidak ditemukan: " + ", ".join(missing))
    for col in required + ["Volume"]:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=required).sort_index()
    data = data[~data.index.duplicated(keep="last")]
    invalid = (data["High"] < data[["Open", "Low", "Close"]].max(axis=1)) | (data["Low"] > data[["Open", "High", "Close"]].min(axis=1))
    data = data.loc[~invalid].copy()
    if data.empty:
        raise ValueError("Tidak ada bar OHLC yang valid setelah validasi.")
    return data


def _indicators(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    close = out["Close"]
    out["SMA 20"] = close.rolling(20).mean()
    out["SMA 50"] = close.rolling(50).mean()
    out["EMA 20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA 50"] = close.ewm(span=50, adjust=False).mean()
    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    out["BB Upper"] = mid + 2 * std
    out["BB Lower"] = mid - 2 * std
    typical = (out["High"] + out["Low"] + close) / 3
    if "Volume" in out:
        volume = out["Volume"].fillna(0)
        denominator = volume.cumsum().replace(0, np.nan)
        out["VWAP"] = (typical * volume).cumsum() / denominator
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI 14"] = 100 - 100 / (1 + rs)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD Hist"] = out["MACD"] - out["MACD Signal"]
    tr = pd.concat([(out["High"] - out["Low"]), (out["High"] - close.shift()).abs(), (out["Low"] - close.shift()).abs()], axis=1).max(axis=1)
    out["ATR 14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return out


def advanced_charting_page(history_loader) -> None:
    st.title("ADVANCED CHARTING & TECHNICAL ANALYSIS")
    st.caption("Interactive OHLC candlesticks, configurable overlays, momentum/volatility panels and normalized comparison. Historical provider data; not an exchange-grade real-time terminal.")
    source = st.radio("Data source", ["Yahoo Finance history", "Upload OHLCV CSV"], horizontal=True, key="advchart_source")
    raw = pd.DataFrame()
    symbol = "Instrument"
    if source == "Yahoo Finance history":
        a, b, c = st.columns([2, 1, 1])
        with a:
            symbol = st.text_input("Ticker", "BBCA.JK", key="advchart_symbol").strip().upper()
        with b:
            period = st.selectbox("History", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3, key="advchart_period")
        with c:
            interval = st.selectbox("Interval", ["1d", "1wk", "1mo"], key="advchart_interval")
        if symbol:
            raw = history_loader(symbol, period, interval)
    else:
        uploaded = st.file_uploader("Upload CSV with Date, Open, High, Low, Close and optional Volume", type=["csv"], key="advchart_upload")
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                date_col = next((c for c in raw.columns if str(c).strip().lower() in ("date", "datetime", "timestamp")), None)
                if date_col is None:
                    raise ValueError("Kolom Date/Datetime tidak ditemukan.")
                raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
                raw = raw.dropna(subset=[date_col]).set_index(date_col)
                symbol = uploaded.name.rsplit(".", 1)[0]
            except Exception as exc:
                st.error(f"Gagal membaca CSV: {exc}")
                return
    if raw is None or raw.empty:
        st.info("Pilih ticker atau unggah data OHLCV untuk memulai chart.")
        return
    try:
        bars = _normalize_bars(raw)
        data = _indicators(bars)
    except Exception as exc:
        st.error(f"Validasi data gagal: {exc}")
        return

    left, right = st.columns([2, 1])
    with left:
        overlays = st.multiselect("Price overlays", ["SMA 20", "SMA 50", "EMA 20", "EMA 50", "Bollinger Bands", "VWAP"], default=["SMA 20", "SMA 50"])
    with right:
        chart_style = st.selectbox("Chart type", ["Candlestick", "OHLC", "Line"], key="advchart_style")
    pane_options = st.multiselect("Indicator panels", ["Volume", "RSI 14", "MACD", "ATR 14"], default=["Volume", "RSI 14", "MACD"])
    compare = st.text_input("Compare tickers (comma separated; Yahoo source only)", "", key="advchart_compare") if source == "Yahoo Finance history" else ""
    compare_symbols = list(dict.fromkeys(x.strip().upper() for x in compare.split(",") if x.strip()))[:8]
    start_date, end_date = st.date_input("Visible date range", value=(data.index.min().date(), data.index.max().date()), key="advchart_dates")
    view = data.loc[(data.index.date >= start_date) & (data.index.date <= end_date)].copy()
    if view.empty:
        st.warning("Rentang tanggal tidak memiliki data.")
        return
    row_names = ["Price"] + pane_options
    heights = [0.58] + [0.42 / max(1, len(pane_options))] * len(pane_options)
    fig = make_subplots(rows=len(row_names), cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=heights, subplot_titles=row_names)
    x = view.index
    if chart_style == "Candlestick":
        fig.add_trace(go.Candlestick(x=x, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"], name=symbol), row=1, col=1)
    elif chart_style == "OHLC":
        fig.add_trace(go.Ohlc(x=x, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"], name=symbol), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=x, y=view["Close"], name=f"{symbol} Close", mode="lines"), row=1, col=1)
    for item in overlays:
        if item == "Bollinger Bands":
            for col, label in [("BB Upper", "BB Upper"), ("BB Lower", "BB Lower")]:
                fig.add_trace(go.Scatter(x=x, y=view[col], name=label, mode="lines", line=dict(width=1, dash="dot")), row=1, col=1)
        elif item in view:
            fig.add_trace(go.Scatter(x=x, y=view[item], name=item, mode="lines", line=dict(width=1.2)), row=1, col=1)
    if "Volume" in pane_options and "Volume" in view:
        r = row_names.index("Volume") + 1
        fig.add_trace(go.Bar(x=x, y=view["Volume"], name="Volume", marker=dict(color="#607d98")), row=r, col=1)
    if "RSI 14" in pane_options:
        r = row_names.index("RSI 14") + 1
        fig.add_trace(go.Scatter(x=x, y=view["RSI 14"], name="RSI 14"), row=r, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="#c66", row=r, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#6a9", row=r, col=1)
        fig.update_yaxes(range=[0, 100], row=r, col=1)
    if "MACD" in pane_options:
        r = row_names.index("MACD") + 1
        fig.add_trace(go.Bar(x=x, y=view["MACD Hist"], name="MACD Histogram"), row=r, col=1)
        fig.add_trace(go.Scatter(x=x, y=view["MACD"], name="MACD"), row=r, col=1)
        fig.add_trace(go.Scatter(x=x, y=view["MACD Signal"], name="Signal"), row=r, col=1)
    if "ATR 14" in pane_options:
        r = row_names.index("ATR 14") + 1
        fig.add_trace(go.Scatter(x=x, y=view["ATR 14"], name="ATR 14"), row=r, col=1)
    fig.update_layout(template="plotly_dark", height=850 if len(row_names) > 2 else 620, margin=dict(l=10, r=10, t=45, b=10),
                      paper_bgcolor="#080d13", plot_bgcolor="#080d13", xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.02), hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#263545")
    st.plotly_chart(fig, use_container_width=True)
    close = view["Close"].dropna()
    if len(close) > 1:
        ret = close.pct_change().dropna()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("LAST CLOSE", f"{close.iloc[-1]:,.4f}")
        c2.metric("PERIOD RETURN", f"{(close.iloc[-1] / close.iloc[0] - 1) * 100:+.2f}%")
        c3.metric("ANN. VOLATILITY", f"{ret.std() * np.sqrt(252) * 100:.2f}%")
        c4.metric("MAX DRAWDOWN", f"{((1 + ret).cumprod() / (1 + ret).cumprod().cummax() - 1).min() * 100:.2f}%")
    if compare_symbols:
        frames = {symbol: close}
        for ticker in compare_symbols:
            if ticker == symbol:
                continue
            other = history_loader(ticker, period, interval)
            if other is not None and not other.empty and "Close" in other:
                series = pd.to_numeric(other["Close"], errors="coerce").dropna()
                if not series.empty:
                    frames[ticker] = series
        if len(frames) > 1:
            matrix = pd.concat(frames, axis=1).sort_index().ffill()
            normalized = matrix.divide(matrix.bfill().iloc[0]).multiply(100)
            comp_fig = go.Figure()
            for ticker in normalized.columns:
                comp_fig.add_trace(go.Scatter(x=normalized.index, y=normalized[ticker], name=ticker, mode="lines"))
            comp_fig.update_layout(template="plotly_dark", height=360, title="Relative performance · rebased to 100", yaxis_title="Index")
            st.plotly_chart(comp_fig, use_container_width=True)
    st.download_button("EXPORT TECHNICAL DATA CSV", data.to_csv(index=True).encode("utf-8"), "ulil_advanced_charting_data.csv", "text/csv")
    st.caption("Indicators: SMA/EMA, Bollinger Bands, cumulative VWAP, Wilder-style RSI/ATR and MACD. VWAP is cumulative over the fetched window. Drawing tools, tick-level replay, exchange-native feeds and broker execution are not included in this web adaptation.")
