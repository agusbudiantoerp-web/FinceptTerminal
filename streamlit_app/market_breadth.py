from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def trailing_period_return(close: pd.Series, observations: int = 64) -> float:
    """Return over the latest N observations; avoids comparing mismatched horizons."""
    values = pd.to_numeric(close, errors="coerce").dropna()
    if observations < 2 or len(values) < 2:
        return float("nan")
    start = values.iloc[-min(int(observations), len(values))]
    end = values.iloc[-1]
    if not np.isfinite(start) or not np.isfinite(end) or start <= 0:
        return float("nan")
    return float((end / start - 1.0) * 100.0)


def market_breadth_page(history_fn):
    st.title("MARKET BREADTH & RELATIVE STRENGTH")
    st.caption("Cross-sectional market internals from provider-supplied daily prices. Results depend on ticker coverage and are not official exchange breadth statistics.")

    presets = {
        "IDX liquid universe": "BBCA.JK, BBRI.JK, BMRI.JK, BBNI.JK, BRIS.JK, TLKM.JK, ASII.JK, UNVR.JK, ICBP.JK, INDF.JK, AMRT.JK, ADRO.JK, ITMG.JK, MEDC.JK, ANTM.JK, INCO.JK, MDKA.JK, TINS.JK, GOTO.JK, EMTK.JK",
        "US mega-cap universe": "AAPL, MSFT, NVDA, AMZN, GOOGL, META, BRK-B, AVGO, JPM, LLY, WMT, XOM, UNH, COST, ORCL, NFLX, AMD, QCOM, CAT, GE",
        "Custom": "",
    }
    left, mid, right = st.columns([1.1, 2.5, 1])
    with left:
        preset = st.selectbox("Universe preset", list(presets), key="breadth_preset")
    with mid:
        raw = st.text_area("Ticker universe (comma-separated)", presets[preset], height=100, key="breadth_universe")
    with right:
        benchmark = st.text_input("Benchmark", "^JKSE" if preset == "IDX liquid universe" else "SPY", key="breadth_benchmark").strip().upper()
        period = st.selectbox("Lookback", ["3mo", "6mo", "1y", "2y"], index=2, key="breadth_period")
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:60]
    if not symbols:
        st.info("Masukkan ticker untuk menghitung breadth.")
        return

    if st.button("CALCULATE MARKET BREADTH", type="primary", key="run_market_breadth"):
        rows = []
        progress = st.progress(0.0, text="Loading cross-sectional price history…")
        for i, symbol in enumerate(symbols):
            try:
                data = history_fn(symbol, period)
                if data is None or data.empty or "Close" not in data:
                    progress.progress((i + 1) / len(symbols), text=f"{symbol} · no data")
                    continue
                close = pd.to_numeric(data["Close"], errors="coerce").dropna()
                if len(close) < 2:
                    continue
                returns = close.pct_change().dropna()
                ma20 = close.rolling(20).mean()
                ma50 = close.rolling(50).mean()
                ma200 = close.rolling(200).mean()
                high52 = close.tail(252).max()
                low52 = close.tail(252).min()
                delta = close.diff()
                gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
                loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
                rs = gain / loss.replace(0, np.nan)
                rsi = 100 - 100 / (1 + rs)
                rows.append({
                    "Ticker": symbol,
                    "Last": float(close.iloc[-1]),
                    "Daily Return %": float(returns.iloc[-1] * 100),
                    "1M Return %": trailing_period_return(close, 22),
                    "3M Return %": trailing_period_return(close, 64),
                    "RSI 14": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else np.nan,
                    "Above MA20": bool(close.iloc[-1] > ma20.iloc[-1]) if pd.notna(ma20.iloc[-1]) else False,
                    "Above MA50": bool(close.iloc[-1] > ma50.iloc[-1]) if pd.notna(ma50.iloc[-1]) else False,
                    "Above MA200": bool(close.iloc[-1] > ma200.iloc[-1]) if pd.notna(ma200.iloc[-1]) else False,
                    "Distance to 52W High %": float((close.iloc[-1] / high52 - 1) * 100) if high52 else np.nan,
                    "Distance to 52W Low %": float((close.iloc[-1] / low52 - 1) * 100) if low52 else np.nan,
                    "Observations": len(close),
                })
            except Exception:
                pass
            progress.progress((i + 1) / len(symbols), text=f"Processed {symbol} · {i + 1}/{len(symbols)}")
        progress.empty()
        frame = pd.DataFrame(rows)
        st.session_state["market_breadth_results"] = frame
        try:
            bdata = history_fn(benchmark, period)
            bclose = pd.to_numeric(bdata["Close"], errors="coerce").dropna() if bdata is not None and not bdata.empty and "Close" in bdata else pd.Series(dtype=float)
            st.session_state["market_breadth_benchmark_return"] = trailing_period_return(bclose, 64)
        except Exception:
            st.session_state["market_breadth_benchmark_return"] = np.nan

    frame = st.session_state.get("market_breadth_results", pd.DataFrame())
    if frame.empty:
        st.info("Tekan CALCULATE MARKET BREADTH untuk memproses universe yang dipilih.")
        return

    valid = frame.dropna(subset=["Daily Return %"]).copy()
    advances = int((valid["Daily Return %"] > 0).sum())
    declines = int((valid["Daily Return %"] < 0).sum())
    unchanged = int((valid["Daily Return %"] == 0).sum())
    adv_dec = advances / declines if declines else (float("inf") if advances else np.nan)
    pct20 = float(valid["Above MA20"].mean() * 100)
    pct50 = float(valid["Above MA50"].mean() * 100)
    pct200 = float(valid["Above MA200"].mean() * 100)
    benchmark_return = st.session_state.get("market_breadth_benchmark_return", np.nan)

    metrics = st.columns(5)
    for col, (label, value, note) in zip(metrics, [
        ("COVERAGE", f"{len(valid)}/{len(symbols)}", "Tickers with price history"),
        ("ADVANCE / DECLINE", f"{advances} / {declines}", f"Ratio {adv_dec:.2f}" if np.isfinite(adv_dec) else "No declines / no advances"),
        ("% ABOVE MA50", f"{pct50:.1f}%", "Medium-term participation"),
        ("% ABOVE MA200", f"{pct200:.1f}%", "Long-term participation"),
        (f"{benchmark} RETURN", f"{benchmark_return:+.2f}%" if np.isfinite(benchmark_return) else "—", period),
    ]):
        with col:
            st.metric(label, value, note)

    st.subheader("Market participation")
    breadth = pd.DataFrame({
        "Indicator": ["Above MA20", "Above MA50", "Above MA200", "Advancers", "Decliners", "Unchanged"],
        "Share %": [pct20, pct50, pct200, advances / max(1, len(valid)) * 100, declines / max(1, len(valid)) * 100, unchanged / max(1, len(valid)) * 100],
    })
    fig = px.bar(breadth, x="Indicator", y="Share %", color="Share %", color_continuous_scale="RdYlGn", range_y=[0, 100])
    fig.update_layout(template="plotly_dark", height=330, paper_bgcolor="#080d13", plot_bgcolor="#080d13")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cross-sectional performance heatmap")
    heat = valid.set_index("Ticker")[["Daily Return %", "1M Return %", "3M Return %", "RSI 14"]]
    fig = px.imshow(heat, aspect="auto", color_continuous_scale="RdYlGn", color_continuous_midpoint=0, text_auto=".1f")
    fig.update_layout(template="plotly_dark", height=max(360, 28 * len(heat)), paper_bgcolor="#080d13")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Relative strength ranking")
    valid["Relative to Benchmark %"] = valid["3M Return %"] - benchmark_return if np.isfinite(benchmark_return) else np.nan
    valid = valid.sort_values("Relative to Benchmark %", ascending=False, na_position="last")
    st.dataframe(valid, use_container_width=True, hide_index=True, column_config={
        "Last": st.column_config.NumberColumn(format="%.2f"),
        "Daily Return %": st.column_config.NumberColumn(format="%+.2f%%"),
        "1M Return %": st.column_config.NumberColumn(format="%+.2f%%"),
        "3M Return %": st.column_config.NumberColumn(format="%+.2f%%"),
        "RSI 14": st.column_config.NumberColumn(format="%.1f"),
        "Distance to 52W High %": st.column_config.NumberColumn(format="%.2f%%"),
        "Distance to 52W Low %": st.column_config.NumberColumn(format="%.2f%%"),
        "Relative to Benchmark %": st.column_config.NumberColumn(format="%+.2f%%"),
    })
    st.download_button("EXPORT MARKET BREADTH CSV", valid.to_csv(index=False).encode("utf-8"), "ulil_market_breadth.csv", "text/csv")
    st.caption("Universe is user-defined and equally weighted for breadth counts; it is not an exchange-weighted index. Relative strength compares each ticker's 3-month price return with the selected benchmark's return. Provider history may be delayed, incomplete, adjusted, or unavailable.")
