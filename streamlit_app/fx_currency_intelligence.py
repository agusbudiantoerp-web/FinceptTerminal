from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


FX_PAIRS = {
    "USD/IDR": "IDR=X", "USD/JPY": "JPY=X", "USD/CNY": "CNY=X",
    "USD/SGD": "SGD=X", "USD/MYR": "MYR=X", "USD/THB": "THB=X",
    "USD/INR": "INR=X", "USD/KRW": "KRW=X", "USD/PHP": "PHP=X",
    "EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "AUD/USD": "AUDUSD=X",
    "NZD/USD": "NZDUSD=X", "USD/CHF": "CHF=X", "USD/CAD": "CAD=X",
}
PAIR_DESCRIPTIONS = {
    "USD/IDR": "Indonesian rupiah", "USD/JPY": "Japanese yen", "USD/CNY": "Chinese yuan",
    "USD/SGD": "Singapore dollar", "USD/MYR": "Malaysian ringgit", "USD/THB": "Thai baht",
    "USD/INR": "Indian rupee", "USD/KRW": "South Korean won", "USD/PHP": "Philippine peso",
    "EUR/USD": "Euro", "GBP/USD": "British pound", "AUD/USD": "Australian dollar",
    "NZD/USD": "New Zealand dollar", "USD/CHF": "Swiss franc", "USD/CAD": "Canadian dollar",
}


@st.cache_data(ttl=900, show_spinner=False)
def _download_fx(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    try:
        raw = yf.download(list(tickers), period=period, interval="1d",
                          auto_adjust=True, progress=False, group_by="column", threads=True)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" in raw.columns.get_level_values(0):
                frame = raw["Close"].copy()
            elif "Close" in raw.columns.get_level_values(-1):
                frame = raw.xs("Close", axis=1, level=-1).copy()
            else:
                return pd.DataFrame()
        else:
            frame = raw[["Close"]].rename(columns={"Close": tickers[0]})
        if isinstance(frame, pd.Series):
            frame = frame.to_frame(name=tickers[0])
        frame.columns = [str(x) for x in frame.columns]
        if frame.columns.duplicated().any():
            return pd.DataFrame()
        frame.index = pd.to_datetime(frame.index, errors="coerce")
        frame = frame.loc[~frame.index.isna()].sort_index()
        if frame.index.has_duplicates:
            return pd.DataFrame()
        if frame.apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
            return pd.DataFrame()
        frame = frame.apply(pd.to_numeric, errors="coerce")
        frame = frame.where(np.isfinite(frame) & (frame > 0))
        return frame.dropna(how="all")
    except Exception:
        return pd.DataFrame()


def _metrics(prices: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("FX prices must be supplied as a pandas DataFrame.")
    if prices.columns.duplicated().any():
        raise ValueError("FX prices contain duplicate pair columns.")
    if isinstance(prices.index, pd.DatetimeIndex) and prices.index.has_duplicates:
        raise ValueError("FX prices contain duplicate observation dates.")
    rows = []
    for ticker in prices.columns:
        raw = prices[ticker]
        if raw.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"FX price series {ticker!r} contains boolean observations.")
        series = pd.to_numeric(raw, errors="coerce")
        series = series.where(np.isfinite(series) & (series > 0)).dropna()
        if len(series) < 2:
            continue
        returns = series.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if returns.empty:
            continue
        last = float(series.iloc[-1])
        first = float(series.iloc[0])
        if not np.isfinite(last / first):
            continue
        period_return = (last / first - 1) * 100
        volatility = float(returns.std() * np.sqrt(252) * 100) if len(returns) > 1 else np.nan
        drawdown = float((series / series.cummax() - 1).min() * 100)
        if (not np.isfinite([period_return, drawdown]).all()
                or (len(returns) > 1 and not np.isfinite(volatility))):
            continue
        rows.append({"Ticker": ticker, "Last": last,
                     "Period return (%)": period_return,
                     "1D change (%)": float(returns.iloc[-1] * 100),
                     "Annualized volatility (%)": volatility,
                     "Max drawdown (%)": drawdown,
                     "Observations": len(series)})
    return pd.DataFrame(rows)


def fx_currency_page():
    st.title("GLOBAL FX & CURRENCY INTELLIGENCE")
    st.caption("Major and Asia-Pacific currency pairs · Daily reference prices · Relative performance · Volatility and correlation")
    a, b, c = st.columns([2, 1, 1])
    with a:
        selected = st.multiselect("Currency pairs", list(FX_PAIRS), default=[
            "USD/IDR", "USD/JPY", "USD/CNY", "USD/SGD", "USD/MYR", "EUR/USD", "GBP/USD", "AUD/USD"
        ], key="fx_selected")
    with b:
        period_label = st.selectbox("History", ["1 month", "3 months", "6 months", "1 year", "2 years", "5 years"],
                                    index=3, key="fx_period")
    with c:
        base = st.selectbox("Performance base", ["Selected period", "Last 30 sessions", "Last 90 sessions"],
                            key="fx_base")
    periods = {"1 month": "1mo", "3 months": "3mo", "6 months": "6mo",
               "1 year": "1y", "2 years": "2y", "5 years": "5y"}
    tickers = tuple(FX_PAIRS[x] for x in selected)
    if not tickers:
        st.info("Pilih minimal satu currency pair.")
        return
    with st.spinner("Loading FX reference history…"):
        prices = _download_fx(tickers, periods[period_label])
    if prices.empty:
        st.error("Provider tidak mengembalikan data FX. Coba lagi nanti; tidak ada harga yang direkayasa.")
        return
    prices = prices.dropna(axis=1, how="all")
    reverse = {v: k for k, v in FX_PAIRS.items()}
    prices = prices.rename(columns={x: reverse.get(x, x) for x in prices.columns})
    metrics = _metrics(prices)
    latest = metrics.sort_values("Ticker")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("PAIRS LOADED", len(metrics))
    k2.metric("OBSERVATIONS", int(metrics["Observations"].max()) if not metrics.empty else 0)
    k3.metric("BEST PERIOD", latest.loc[latest["Period return (%)"].idxmax(), "Ticker"] if not latest.empty else "N/A",
              f"{latest['Period return (%)'].max():.2f}%" if not latest.empty else "")
    k4.metric("WORST PERIOD", latest.loc[latest["Period return (%)"].idxmin(), "Ticker"] if not latest.empty else "N/A",
              f"{latest['Period return (%)'].min():.2f}%" if not latest.empty else "")
    st.subheader("FX market monitor")
    st.dataframe(metrics.sort_values("Period return (%)", ascending=False), use_container_width=True, hide_index=True,
                 column_config={"Last": st.column_config.NumberColumn(format="%.5f"),
                                "Period return (%)": st.column_config.NumberColumn(format="%.2f"),
                                "1D change (%)": st.column_config.NumberColumn(format="%.2f"),
                                "Annualized volatility (%)": st.column_config.NumberColumn(format="%.2f"),
                                "Max drawdown (%)": st.column_config.NumberColumn(format="%.2f")})
    st.subheader("Normalized currency performance")
    normalized = prices.copy()
    if base == "Last 30 sessions":
        normalized = normalized.tail(30)
    elif base == "Last 90 sessions":
        normalized = normalized.tail(90)
    normalized = normalized.apply(lambda col: col / col.dropna().iloc[0] * 100 if col.notna().any() else col)
    fig = px.line(normalized, x=normalized.index, y=normalized.columns,
                  title="Indexed price performance (first available observation = 100)", template="plotly_dark")
    fig.update_layout(height=440, hovermode="x unified", yaxis_title="Index")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Daily return correlation")
    returns = prices.pct_change().dropna(how="all")
    if len(returns) >= 3 and len(returns.columns) >= 2:
        corr = returns.corr()
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu",
                        title="Pairwise correlation · daily percentage returns", template="plotly_dark")
        fig.update_layout(height=max(420, 45 * len(corr)))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Diperlukan setidaknya dua pair dan tiga observasi return untuk menghitung korelasi.")
    st.subheader("Currency volatility and drawdown")
    if not metrics.empty:
        risk = metrics.melt(id_vars="Ticker", value_vars=["Annualized volatility (%)", "Max drawdown (%)"],
                            var_name="Risk metric", value_name="Percent")
        fig = px.bar(risk, x="Ticker", y="Percent", color="Risk metric", barmode="group",
                     template="plotly_dark", title="Historical risk profile")
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("EXPORT FX HISTORY CSV", prices.to_csv(index_label="Date").encode("utf-8"),
                       "ulil_fx_history.csv", "text/csv")
    st.download_button("EXPORT FX METRICS CSV", metrics.to_csv(index=False).encode("utf-8"),
                       "ulil_fx_metrics.csv", "text/csv")
    st.caption("Data: Yahoo Finance reference series; may be delayed, revised, unavailable or differently quoted by pair. USD-quoted and USD-base pairs have opposite quote conventions; returns are calculated on each displayed pair without converting all pairs into a common currency. No interbank executable prices, forward points, NDF curves, swaps, central-bank fixing guarantees or FX execution.")
