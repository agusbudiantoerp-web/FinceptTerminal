from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def trailing_period_return(close: pd.Series, observations: int = 64) -> float:
    """Return over the latest N observations; avoids comparing mismatched horizons."""
    if not isinstance(close, pd.Series):
        return float("nan")
    values = pd.to_numeric(close, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    # Apply the same chronological and duplicate-timestamp policy as breadth rows.
    values = values[~values.index.duplicated(keep="last")].sort_index()
    if isinstance(observations, (bool, np.bool_)) or not isinstance(observations, (int, np.integer)):
        return float("nan")
    if observations < 2 or len(values) < 2:
        return float("nan")
    start = values.iloc[-min(int(observations), len(values))]
    end = values.iloc[-1]
    if not np.isfinite(start) or not np.isfinite(end) or start <= 0:
        return float("nan")
    return float((end / start - 1.0) * 100.0)


def calculate_breadth_row(close: pd.Series, symbol: str) -> dict | None:
    """Build one cross-sectional breadth row without treating unavailable history as bearish."""
    values = pd.to_numeric(close, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    # Normalize the time axis before returns and rolling indicators are calculated.
    # For duplicate timestamps, the last supplied observation is authoritative.
    values = values[~values.index.duplicated(keep="last")].sort_index()
    values = values[values > 0]
    if len(values) < 2:
        return None
    returns = values.pct_change().dropna()
    delta = values.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    # Handle one-sided and flat price paths explicitly rather than reporting NaN RSI.
    rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0.0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50.0)
    last = float(values.iloc[-1])
    result = {
        "Ticker": str(symbol).strip().upper(),
        "Last": last,
        "Daily Return %": float(returns.iloc[-1] * 100),
        "1M Return %": trailing_period_return(values, 22),
        "3M Return %": trailing_period_return(values, 64),
        "RSI 14": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else np.nan,
        "Above MA20": bool(last > values.rolling(20).mean().iloc[-1]) if len(values) >= 20 else np.nan,
        "Above MA50": bool(last > values.rolling(50).mean().iloc[-1]) if len(values) >= 50 else np.nan,
        "Above MA200": bool(last > values.rolling(200).mean().iloc[-1]) if len(values) >= 200 else np.nan,
        "Observations": int(len(values)),
    }
    trailing = values.tail(252)
    # A 52-week statistic requires a full trading-year observation window.
    # Short provider periods must not be relabelled as 52-week highs/lows.
    if len(trailing) >= 252:
        high52, low52 = float(trailing.max()), float(trailing.min())
        result["Distance to 52W High %"] = (last / high52 - 1) * 100 if high52 > 0 else np.nan
        result["Distance to 52W Low %"] = (last / low52 - 1) * 100 if low52 > 0 else np.nan
    else:
        result["Distance to 52W High %"] = np.nan
        result["Distance to 52W Low %"] = np.nan
    return result



def calculate_breadth_timeseries(price_histories: dict[str, pd.Series], min_coverage: int = 2) -> pd.DataFrame:
    """Calculate daily cross-sectional breadth and classic market-internals indicators."""
    if not isinstance(price_histories, dict) or not price_histories:
        raise ValueError("At least one ticker price series is required.")
    if isinstance(min_coverage, bool) or not isinstance(min_coverage, (int, np.integer)) or min_coverage < 1:
        raise ValueError("min_coverage must be a positive whole number.")
    normalized = {}
    seen_symbols = set()
    for symbol, series in price_histories.items():
        ticker = str(symbol).strip().upper()
        if not ticker:
            raise ValueError("Ticker symbols must not be blank.")
        if ticker in seen_symbols:
            raise ValueError(f"Duplicate ticker after normalization: {ticker}")
        seen_symbols.add(ticker)
        if not isinstance(series, pd.Series):
            continue
        values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
        values = values[values > 0]
        if values.empty:
            continue
        values = values[~values.index.duplicated(keep="last")].sort_index()
        normalized[ticker] = values
    if not normalized:
        raise ValueError("No valid positive price histories were supplied.")
    prices = pd.concat(normalized, axis=1).sort_index()
    returns = prices.pct_change(fill_method=None)
    coverage = prices.notna().sum(axis=1)
    return_coverage = returns.notna().sum(axis=1)
    advances = (returns > 0).sum(axis=1).where(return_coverage >= min_coverage)
    declines = (returns < 0).sum(axis=1).where(return_coverage >= min_coverage)
    unchanged = (returns == 0).sum(axis=1).where(return_coverage >= min_coverage)
    # Equal-weight daily return uses only instruments with an observed return that session.
    # It is a transparent proxy, not an exchange-weighted index or a tradable portfolio.
    equal_weight_return = returns.mean(axis=1, skipna=True).where(return_coverage >= min_coverage)
    median_cross_section_return = returns.median(axis=1, skipna=True).where(return_coverage >= min_coverage)
    equal_weight_index = (1.0 + equal_weight_return.fillna(0.0)).cumprod() * 100.0
    equal_weight_index = equal_weight_index.where(return_coverage >= min_coverage)
    pct_return_coverage = (return_coverage / max(1, len(normalized)) * 100.0).where(return_coverage >= min_coverage)
    net_advances = (advances - declines).astype(float)
    net_advances = net_advances.where(return_coverage >= min_coverage)
    advance_decline_ratio = (advances / declines.replace(0, np.nan)).where(return_coverage >= min_coverage)
    pct_advancers = (advances / return_coverage.replace(0, np.nan) * 100).where(return_coverage >= min_coverage)
    pct_decliners = (declines / return_coverage.replace(0, np.nan) * 100).where(return_coverage >= min_coverage)
    pct_unchanged = (unchanged / return_coverage.replace(0, np.nan) * 100).where(return_coverage >= min_coverage)
    ad_line = net_advances.fillna(0).cumsum()
    ema19 = net_advances.ewm(span=19, adjust=False, min_periods=1).mean()
    ema39 = net_advances.ewm(span=39, adjust=False, min_periods=1).mean()
    mcclellan_oscillator = ema19 - ema39
    # The Summation Index is the cumulative McClellan Oscillator; it is
    # anchored to this downloaded sample and is not a provider's official index.
    mcclellan_summation_index = mcclellan_oscillator.fillna(0.0).cumsum()
    directional_total = advances + declines
    advancers_10d = advances.rolling(10, min_periods=10).sum()
    directional_10d = directional_total.rolling(10, min_periods=10).sum()
    breadth_thrust_10d = (advancers_10d / directional_10d.replace(0, np.nan)) * 100.0
    breadth_thrust_10d = breadth_thrust_10d.where(return_coverage.rolling(10, min_periods=10).min() >= min_coverage)
    above50 = (prices > prices.rolling(50, min_periods=50).mean()).sum(axis=1)
    eligible50 = prices.rolling(50, min_periods=50).mean().notna().sum(axis=1)
    above200 = (prices > prices.rolling(200, min_periods=200).mean()).sum(axis=1)
    eligible200 = prices.rolling(200, min_periods=200).mean().notna().sum(axis=1)
    highs = pd.Series(0, index=prices.index, dtype=float)
    lows = pd.Series(0, index=prices.index, dtype=float)
    prior_prices = prices.shift(1)
    rolling_high = prior_prices.rolling(252, min_periods=252).max()
    rolling_low = prior_prices.rolling(252, min_periods=252).min()
    high_eligible = rolling_high.notna()
    lows_eligible = rolling_low.notna()
    high_count = high_eligible.sum(axis=1)
    low_count = lows_eligible.sum(axis=1)
    highs = (prices.gt(rolling_high) & high_eligible).sum(axis=1).where((coverage >= min_coverage) & (high_count > 0))
    lows = (prices.lt(rolling_low) & lows_eligible).sum(axis=1).where((coverage >= min_coverage) & (low_count > 0))
    high_low_differential = highs - lows
    high_low_index = (highs / (highs + lows).replace(0, np.nan)) * 100
    # A 10-session average smooths daily high/low noise; min_periods keeps
    # the early part of the series explicitly unavailable.
    high_low_differential_10d = high_low_differential.rolling(10, min_periods=10).mean()
    result = pd.DataFrame({
        "Coverage": coverage,
        "Return Coverage": return_coverage,
        "% Return Coverage": pct_return_coverage,
        "Equal-Weight Daily Return %": equal_weight_return * 100.0,
        "Median Cross-Section Return %": median_cross_section_return * 100.0,
        "Equal-Weight Index (100)": equal_weight_index,
        "Advancers": advances,
        "Decliners": declines,
        "Unchanged": unchanged,
        "Advance-Decline Ratio": advance_decline_ratio,
        "% Advancers": pct_advancers,
        "% Decliners": pct_decliners,
        "% Unchanged": pct_unchanged,
        "Net Advances": net_advances,
        "Advance-Decline Line": ad_line,
        "McClellan Oscillator": mcclellan_oscillator,
        "McClellan Summation Index": mcclellan_summation_index,
        "10D Breadth Thrust %": breadth_thrust_10d,
        "% Above MA50": (above50 / eligible50.replace(0, np.nan) * 100),
        "% Above MA200": (above200 / eligible200.replace(0, np.nan) * 100),
        "New 52W Highs": highs,
        "New 52W Lows": lows,
        "New High-Low Differential": high_low_differential,
        "10D Avg High-Low Differential": high_low_differential_10d,
        "New High-Low Index %": high_low_index,
    })
    return result.loc[coverage >= min_coverage].copy()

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

    coverage_percent = st.slider(
        "Minimum daily return coverage (%)", min_value=25, max_value=100, value=25, step=5,
        help="Minimum share of successfully loaded tickers that must have a valid daily return before a breadth observation is published.",
    )
    if st.button("CALCULATE MARKET BREADTH", type="primary", key="run_market_breadth"):
        rows = []
        diagnostics = []
        price_histories = {}
        progress = st.progress(0.0, text="Loading cross-sectional price history…")
        for i, symbol in enumerate(symbols):
            try:
                data = history_fn(symbol, period)
                if data is None or data.empty or "Close" not in data:
                    diagnostics.append({"Ticker": symbol, "Status": "NO DATA", "Observations": 0, "Message": "Provider returned no usable Close history"})
                else:
                    price_histories[symbol] = data["Close"].copy()
                    row = calculate_breadth_row(data["Close"], symbol)
                    if row is None:
                        diagnostics.append({"Ticker": symbol, "Status": "INSUFFICIENT", "Observations": 0, "Message": "Fewer than two valid positive closes"})
                    else:
                        rows.append(row)
                        diagnostics.append({"Ticker": symbol, "Status": "OK", "Observations": row["Observations"], "Message": "Price history normalized"})
            except Exception as exc:
                diagnostics.append({"Ticker": symbol, "Status": "ERROR", "Observations": 0, "Message": f"{type(exc).__name__}: {str(exc)[:180]}"})
            progress.progress((i + 1) / len(symbols), text=f"Processed {symbol} · {i + 1}/{len(symbols)}")
        progress.empty()
        frame = pd.DataFrame(rows)
        st.session_state["market_breadth_results"] = frame
        st.session_state["market_breadth_diagnostics"] = pd.DataFrame(diagnostics)
        try:
            st.session_state["market_breadth_timeseries"] = calculate_breadth_timeseries(
                price_histories, min_coverage=max(2, int(np.ceil(len(price_histories) * coverage_percent / 100)))
            )
        except ValueError:
            st.session_state["market_breadth_timeseries"] = pd.DataFrame()
        try:
            bdata = history_fn(benchmark, period)
            bclose = pd.to_numeric(bdata["Close"], errors="coerce").dropna() if bdata is not None and not bdata.empty and "Close" in bdata else pd.Series(dtype=float)
            st.session_state["market_breadth_benchmark_return"] = trailing_period_return(bclose, 64)
            st.session_state["market_breadth_benchmark_status"] = "OK" if np.isfinite(st.session_state["market_breadth_benchmark_return"]) else "INSUFFICIENT HISTORY"
        except Exception as exc:
            st.session_state["market_breadth_benchmark_return"] = np.nan
            st.session_state["market_breadth_benchmark_status"] = f"{type(exc).__name__}: {str(exc)[:180]}"

    frame = st.session_state.get("market_breadth_results", pd.DataFrame())
    diagnostics = st.session_state.get("market_breadth_diagnostics", pd.DataFrame())
    if not diagnostics.empty:
        failed = int((diagnostics["Status"] != "OK").sum())
        st.caption(f"Universe processing: {len(diagnostics) - failed} successful · {failed} unavailable/invalid · {len(diagnostics)} requested")
        with st.expander("Ticker-level data diagnostics", expanded=failed > 0):
            st.dataframe(diagnostics, use_container_width=True, hide_index=True)
    benchmark_status = st.session_state.get("market_breadth_benchmark_status", "UNKNOWN")
    st.caption(f"Benchmark data status · {benchmark}: {benchmark_status}")
    if frame.empty:
        st.error("Tidak ada ticker dengan data harga valid. Periksa diagnosa per ticker di atas.")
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

    breadth_history = st.session_state.get("market_breadth_timeseries", pd.DataFrame())
    if not breadth_history.empty:
        st.subheader("Historical market internals")
        st.caption(f"Daily cross-sectional indicators from the requested ticker universe. Minimum daily return coverage is {coverage_percent}% of successfully loaded tickers (at least two). Equal-weight index compounds only observed cross-sectional daily returns and is a research proxy, not an investable index.")
        st.line_chart(breadth_history[["% Advancers", "% Decliners", "% Unchanged"]], use_container_width=True)
        st.line_chart(breadth_history[["Equal-Weight Index (100)"]], use_container_width=True)
        st.line_chart(breadth_history[["Equal-Weight Daily Return %", "Median Cross-Section Return %"]], use_container_width=True)
        st.line_chart(breadth_history[["Advance-Decline Ratio"]], use_container_width=True)
        st.line_chart(breadth_history[["Advance-Decline Line"]], use_container_width=True)
        st.line_chart(breadth_history[["McClellan Oscillator"]], use_container_width=True)
        st.line_chart(breadth_history[["McClellan Summation Index"]], use_container_width=True)
        st.line_chart(breadth_history[["10D Breadth Thrust %"]], use_container_width=True)
        st.line_chart(breadth_history[["% Above MA50", "% Above MA200"]], use_container_width=True)
        st.line_chart(breadth_history[["New 52W Highs", "New 52W Lows"]], use_container_width=True)
        st.line_chart(breadth_history[["New High-Low Differential", "10D Avg High-Low Differential"]], use_container_width=True)
        st.line_chart(breadth_history[["New High-Low Index %"]], use_container_width=True)
        st.dataframe(breadth_history.tail(30), use_container_width=True)
        st.download_button(
            "EXPORT HISTORICAL MARKET INTERNALS CSV",
            breadth_history.to_csv(index=True).encode("utf-8"),
            "ulil_market_breadth_history.csv", "text/csv",
        )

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
