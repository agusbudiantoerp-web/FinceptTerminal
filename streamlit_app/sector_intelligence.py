from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


SECTOR_PROXIES = {
    "Communication Services": "XLC",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Technology": "XLK",
    "Utilities": "XLU",
}


@st.cache_data(ttl=600, show_spinner=False)
def fetch_sector_history(symbols: tuple[str, ...], period: str) -> pd.DataFrame:
    rows = {}
    for symbol in symbols:
        try:
            frame = yf.download(symbol, period=period, auto_adjust=True, progress=False, threads=False)
            if frame is None or frame.empty or "Close" not in frame:
                continue
            close = frame["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = pd.to_numeric(close, errors="coerce").dropna()
            close = close[close > 0]
            if len(close) >= 3:
                rows[symbol] = close
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, axis=1).sort_index()


def calculate_sector_metrics(prices: pd.DataFrame, benchmark: str = "SPY") -> pd.DataFrame:
    """Calculate comparable return, volatility and drawdown from aligned close prices."""
    if prices is None or prices.empty:
        return pd.DataFrame()
    output = []
    for symbol in prices.columns:
        series = pd.to_numeric(prices[symbol], errors="coerce").dropna()
        returns = series.pct_change().dropna()
        if len(returns) < 2:
            continue
        wealth = (1 + returns).cumprod()
        drawdown = wealth / wealth.cummax() - 1
        benchmark_return = np.nan
        if benchmark in prices.columns:
            aligned = pd.concat([series.pct_change(), prices[benchmark].pct_change()], axis=1).dropna()
            if len(aligned) >= 2:
                benchmark_return = float((1 + aligned.iloc[:, 1]).prod() - 1)
                sector_return = float((1 + aligned.iloc[:, 0]).prod() - 1)
                relative_return = sector_return - benchmark_return
            else:
                relative_return = np.nan
        else:
            relative_return = np.nan
        output.append({
            "Symbol": symbol,
            "Period return %": float((series.iloc[-1] / series.iloc[0] - 1) * 100),
            "Annualized volatility %": float(returns.std() * np.sqrt(252) * 100),
            "Maximum drawdown %": float(drawdown.min() * 100),
            "Best day %": float(returns.max() * 100),
            "Worst day %": float(returns.min() * 100),
            "Relative return vs benchmark (pp)": float(relative_return * 100) if pd.notna(relative_return) else np.nan,
            "Observations": int(len(series)),
        })
    return pd.DataFrame(output).sort_values("Period return %", ascending=False).reset_index(drop=True)


def sector_intelligence_page() -> None:
    st.title("GLOBAL SECTOR INTELLIGENCE")
    st.caption("Sector ETF proxies and user-defined securities from Yahoo Finance. Performance is historical and provider-dependent; ETF proxies are not a complete classification of every market.")
    labels = list(SECTOR_PROXIES)
    selected = st.multiselect("Sectors", labels, default=labels, key="sector_intel_selected")
    custom = st.text_input("Additional ticker symbols", "SPY, QQQ, DIA, ^JKSE", key="sector_intel_custom")
    period = st.selectbox("Analysis window", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3, key="sector_intel_period")
    benchmark = st.text_input("Relative-performance benchmark", "SPY", key="sector_intel_benchmark").strip().upper()
    symbols = list(dict.fromkeys([SECTOR_PROXIES[name] for name in selected] +
                                 [x.strip().upper() for x in custom.split(",") if x.strip()]))
    if benchmark and benchmark not in symbols:
        symbols.append(benchmark)
    if not symbols:
        st.info("Select at least one sector or enter a ticker.")
        return
    if st.button("LOAD SECTOR PERFORMANCE", type="primary", key="load_sector_intelligence"):
        with st.spinner("Loading historical sector and benchmark prices…"):
            prices = fetch_sector_history(tuple(symbols[:35]), period)
        st.session_state["sector_intel_prices"] = prices
        st.session_state["sector_intel_symbols"] = symbols[:35]
        st.session_state["sector_intel_period"] = period
        st.session_state["sector_intel_benchmark"] = benchmark
    prices = st.session_state.get("sector_intel_prices", pd.DataFrame())
    if prices.empty:
        st.info("Load the selected sector universe to calculate the dashboard.")
        return
    metrics = calculate_sector_metrics(prices, benchmark)
    if metrics.empty:
        st.warning("Insufficient valid price history.")
        return
    sector_map = {symbol: name for name, symbol in SECTOR_PROXIES.items()}
    metrics.insert(1, "Sector", metrics["Symbol"].map(sector_map).fillna("Market / custom"))
    cols = st.columns(4)
    cols[0].metric("INSTRUMENTS", len(metrics))
    cols[1].metric("BEST PERIOD RETURN", f"{metrics.iloc[0]['Period return %']:.2f}%")
    cols[2].metric("WORST PERIOD RETURN", f"{metrics.iloc[-1]['Period return %']:.2f}%")
    cols[3].metric("BENCHMARK", benchmark or "Not set")
    st.subheader("Sector performance ranking")
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    st.download_button("EXPORT SECTOR ANALYTICS CSV", metrics.to_csv(index=False).encode("utf-8"),
                       "ulil_sector_intelligence.csv", "text/csv")
    chart = metrics[metrics["Sector"].ne("Market / custom")].copy()
    if not chart.empty:
        fig = px.bar(chart, x="Sector", y="Period return %", color="Period return %",
                     title="Sector proxy period returns", template="plotly_dark")
        fig.update_layout(height=430, xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
    returns = prices.pct_change().dropna(how="all")
    if len(returns.columns) > 1 and len(returns) >= 5:
        st.subheader("Cross-sector correlation")
        corr = returns.corr(min_periods=5)
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                        title="Daily return correlation", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("EXPORT CORRELATION CSV", corr.to_csv().encode("utf-8"),
                           "ulil_sector_correlation.csv", "text/csv")
    st.warning("Sector ETF proxies are US-listed funds, not direct industry indexes for IDX or every country. Yahoo data can be delayed, incomplete, adjusted, or unavailable. Relative return is arithmetic difference in cumulative returns, not a factor-model alpha estimate.")
