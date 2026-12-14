from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


ASIA_MARKETS = [
    ("Indonesia", "IDX Composite", "^JKSE", "Southeast Asia"),
    ("Singapore", "Straits Times", "^STI", "Southeast Asia"),
    ("Malaysia", "FTSE Bursa Malaysia KLCI", "^KLSE", "Southeast Asia"),
    ("Thailand", "SET Index", "^SET.BK", "Southeast Asia"),
    ("Philippines", "PSEi", "PSEI.PS", "Southeast Asia"),
    ("Vietnam", "VN Index", "^VNINDEX", "Southeast Asia"),
    ("Japan", "Nikkei 225", "^N225", "East Asia"),
    ("Hong Kong", "Hang Seng", "^HSI", "East Asia"),
    ("China", "Shanghai Composite", "000001.SS", "East Asia"),
    ("China", "CSI 300", "000300.SS", "East Asia"),
    ("South Korea", "KOSPI", "^KS11", "East Asia"),
    ("Taiwan", "TAIEX", "^TWII", "East Asia"),
    ("India", "Nifty 50", "^NSEI", "South Asia"),
    ("India", "BSE Sensex", "^BSESN", "South Asia"),
    ("Australia", "S&P/ASX 200", "^AXJO", "Oceania"),
    ("New Zealand", "NZX 50", "^NZ50", "Oceania"),
]


@st.cache_data(ttl=300, show_spinner=False)
def _load_market_data(period: str) -> pd.DataFrame:
    rows = []
    for country, name, ticker, region in ASIA_MARKETS:
        try:
            frame = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
            if frame is None or frame.empty or "Close" not in frame:
                continue
            close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
            if close.empty:
                continue
            previous = float(close.iloc[-2]) if len(close) > 1 else np.nan
            last = float(close.iloc[-1])
            diagnostics = summarize_market_history(close)
            rows.append({
                "Country": country, "Market": name, "Ticker": ticker, "Region": region,
                "Last": last, "Change %": (last / previous - 1) * 100 if previous else np.nan,
                "Period Return %": diagnostics["period_return_pct"],
                "Annualized Volatility %": diagnostics["annualized_volatility_pct"],
                "Max Drawdown %": diagnostics["max_drawdown_pct"],
                "Positive Day Rate %": diagnostics["positive_day_rate_pct"],
                "Observations": diagnostics["observations"],
                "As of": close.index[-1].strftime("%Y-%m-%d"),
                "History": close,
            })
        except Exception:
            continue
    return pd.DataFrame(rows)



def summarize_market_history(history: pd.Series) -> dict:
    """Calculate comparable lookback return and daily risk diagnostics from valid closes."""
    if not isinstance(history, pd.Series):
        raise TypeError("Market history must be a pandas Series.")
    close = pd.to_numeric(history, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    close = close[close > 0]
    if close.empty:
        return {"observations": 0, "period_return_pct": np.nan, "annualized_volatility_pct": np.nan,
                "max_drawdown_pct": np.nan, "positive_day_rate_pct": np.nan}
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    period_return = (float(close.iloc[-1] / close.iloc[0]) - 1) * 100 if len(close) > 1 else np.nan
    volatility = float(returns.std(ddof=1) * np.sqrt(252) * 100) if len(returns) > 1 else np.nan
    drawdown = close / close.cummax() - 1
    return {
        "observations": int(len(close)),
        "period_return_pct": period_return,
        "annualized_volatility_pct": volatility,
        "max_drawdown_pct": float(drawdown.min() * 100),
        "positive_day_rate_pct": float((returns > 0).mean() * 100) if not returns.empty else np.nan,
    }

def asia_markets_page() -> None:
    st.title("ASIA-PACIFIC MARKETS")
    st.caption("Regional equity index monitor · Provider-reported daily closes · Not an exchange-grade real-time feed.")
    a, b = st.columns([1, 3])
    with a:
        period = st.selectbox("Lookback", ["5d", "1mo", "3mo", "6mo", "1y"], index=1, key="asia_period")
    with b:
        regions = st.multiselect("Regions", ["Southeast Asia", "East Asia", "South Asia", "Oceania"],
                                 default=["Southeast Asia", "East Asia", "South Asia", "Oceania"], key="asia_regions")
    if st.button("REFRESH ASIA MARKETS", key="asia_refresh"):
        _load_market_data.clear()
    with st.spinner("Loading regional market data…"):
        data = _load_market_data(period)
    if data.empty:
        st.warning("Provider tidak mengembalikan data indeks Asia saat ini. Coba refresh atau periode lain.")
        return
    view = data[data["Region"].isin(regions)].copy()
    if view.empty:
        st.info("Pilih minimal satu wilayah.")
        return
    valid = view["Change %"].dropna()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MARKETS COVERED", len(view))
    c2.metric("ADVANCERS", int((valid > 0).sum()))
    c3.metric("DECLINERS", int((valid < 0).sum()))
    c4.metric("MEDIAN CHANGE", f"{valid.median():+.2f}%" if not valid.empty else "—")
    st.caption(f"Retrieved {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · latest available session dates are shown per market.")
    st.subheader("Regional market board")
    board = view.drop(columns=["History"]).sort_values(["Region", "Country", "Market"])
    r1, r2, r3 = st.columns(3)
    r1.metric("MEDIAN LOOKBACK RETURN", f"{view['Period Return %'].median():+.2f}%" if view["Period Return %"].notna().any() else "—")
    r2.metric("MEDIAN ANNUALIZED VOLATILITY", f"{view['Annualized Volatility %'].median():.2f}%" if view["Annualized Volatility %"].notna().any() else "—")
    r3.metric("MEDIAN MAX DRAWDOWN", f"{view['Max Drawdown %'].median():.2f}%" if view["Max Drawdown %"].notna().any() else "—")
    st.dataframe(board, use_container_width=True, hide_index=True, column_config={
        "Last": st.column_config.NumberColumn(format="%.2f"),
        "Change %": st.column_config.NumberColumn(format="%+.2f%%"),
        "Period Return %": st.column_config.NumberColumn(format="%+.2f%%"),
        "Annualized Volatility %": st.column_config.NumberColumn(format="%.2f%%"),
        "Max Drawdown %": st.column_config.NumberColumn(format="%.2f%%"),
        "Positive Day Rate %": st.column_config.NumberColumn(format="%.1f%%"),
    })
    chart_data = view.dropna(subset=["Change %"]).sort_values("Change %")
    if not chart_data.empty:
        fig = px.bar(chart_data, x="Change %", y="Market", color="Change %",
                     hover_data=["Country", "Ticker", "As of"], orientation="h",
                     color_continuous_scale="RdYlGn", title="Latest available daily performance")
        fig.update_layout(template="plotly_dark", height=max(420, 28 * len(chart_data)))
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Regional performance comparison")
    selected = st.multiselect("Markets for normalized comparison",
                              view["Market"].tolist(), default=view["Market"].tolist()[:6],
                              key="asia_compare")
    curves = {}
    for _, row in view[view["Market"].isin(selected)].iterrows():
        series = row["History"]
        if len(series) > 1:
            curves[f'{row["Country"]} · {row["Market"]}'] = series / series.iloc[0] * 100
    if curves:
        st.line_chart(pd.DataFrame(curves), use_container_width=True)
        st.caption("Series are rebased to 100 at the first available observation in the selected lookback; differing holidays and session calendars are not synchronized.")
    st.download_button("EXPORT ASIA MARKET BOARD (CSV)", board.to_csv(index=False).encode("utf-8"),
                       file_name="ulil_asia_market_board.csv", mime="text/csv", use_container_width=True)
    st.info("Coverage depends on Yahoo Finance symbol availability. This module does not provide exchange-level order books, live ticks, or guaranteed synchronized closing times.")
