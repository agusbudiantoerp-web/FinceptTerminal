from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


FACTOR_COLUMNS = {
    "Momentum": "12M Momentum %",
    "Value": "Earnings Yield %",
    "Quality": "ROE %",
    "Low Volatility": "Annualized Volatility %",
}


def calculate_factor_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile ranks; unavailable fields remain missing and are not imputed."""
    if frame is None or frame.empty:
        return pd.DataFrame() if frame is None else frame.copy()
    data = frame.copy()
    specifications = {
        "Momentum": ("12M Momentum %", True),
        "Value": ("Earnings Yield %", True),
        "Quality": ("ROE %", True),
        "Low Volatility": ("Annualized Volatility %", False),
    }
    score_cols = []
    for label, (column, higher_is_better) in specifications.items():
        if column not in data:
            data[column] = np.nan
        values = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if values.notna().sum() >= 2:
            score = values.rank(pct=True, ascending=higher_is_better) * 100
            data[label + " Score"] = score
        else:
            data[label + " Score"] = np.nan
        score_cols.append(label + " Score")
    data["Composite Factor Score"] = data[score_cols].mean(axis=1, skipna=True)
    data["Available Factors"] = data[score_cols].notna().sum(axis=1)
    data.loc[data["Available Factors"] < 2, "Composite Factor Score"] = np.nan
    data = data.sort_values(["Composite Factor Score", "Ticker"], ascending=[False, True], na_position="last")
    data["Factor Rank"] = pd.Series(
        np.where(data["Composite Factor Score"].notna(),
                 data["Composite Factor Score"].rank(method="min", ascending=False), np.nan),
        index=data.index
    )
    return data.reset_index(drop=True)


def build_factor_snapshot(symbol: str, history: pd.DataFrame, info: dict | None = None) -> dict:
    info = info or {}
    if history is None or history.empty or "Close" not in history:
        raise ValueError(f"{symbol}: no closing-price history.")
    close = history["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = pd.to_numeric(close, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    close = close[close > 0].sort_index()
    if len(close) < 30:
        raise ValueError(f"{symbol}: fewer than 30 valid daily closes.")
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    wealth = (1 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    def momentum(days):
        if len(close) <= days:
            return np.nan
        return float((close.iloc[-1] / close.iloc[-days - 1] - 1) * 100)
    pe = pd.to_numeric(pd.Series([info.get("trailingPE")]), errors="coerce").iloc[0]
    pb = pd.to_numeric(pd.Series([info.get("priceToBook")]), errors="coerce").iloc[0]
    roe = pd.to_numeric(pd.Series([info.get("returnOnEquity")]), errors="coerce").iloc[0]
    margin = pd.to_numeric(pd.Series([info.get("profitMargins")]), errors="coerce").iloc[0]
    dividend = pd.to_numeric(pd.Series([info.get("dividendYield")]), errors="coerce").iloc[0]
    volume = history["Volume"] if "Volume" in history else pd.Series(dtype=float)
    volume = pd.to_numeric(volume, errors="coerce").dropna()
    avg_volume = float(volume.tail(20).mean()) if not volume.empty else np.nan
    earnings_yield = 100 / float(pe) if pd.notna(pe) and pe > 0 else np.nan
    return {
        "Ticker": symbol.upper(), "Company": info.get("shortName") or info.get("longName") or symbol.upper(),
        "Sector": info.get("sector"), "Industry": info.get("industry"),
        "Last": float(close.iloc[-1]), "1M Momentum %": momentum(21),
        "3M Momentum %": momentum(63), "6M Momentum %": momentum(126),
        "12M Momentum %": momentum(252),
        "Annualized Volatility %": float(returns.std(ddof=1) * np.sqrt(252) * 100),
        "Maximum Drawdown %": float(drawdown.min() * 100),
        "RSI 14": float(_rsi(close).iloc[-1]),
        "P/E": float(pe) if pd.notna(pe) else np.nan,
        "P/B": float(pb) if pd.notna(pb) else np.nan,
        "Earnings Yield %": earnings_yield,
        "ROE %": float(roe) * 100 if pd.notna(roe) else np.nan,
        "Profit Margin %": float(margin) * 100 if pd.notna(margin) else np.nan,
        "Dividend Yield %": float(dividend) * 100 if pd.notna(dividend) else np.nan,
        "Avg Volume 20D": avg_volume, "Observations": len(close),
    }


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_factor_universe(symbols: tuple[str, ...], period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, failures = [], []
    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period, interval="1d", auto_adjust=True, actions=False)
            rows.append(build_factor_snapshot(symbol, hist, ticker.info))
        except Exception as exc:
            failures.append({"Ticker": symbol, "Error": f"{type(exc).__name__}: {str(exc)[:180]}"})
    raw = pd.DataFrame(rows)
    scored = calculate_factor_scores(raw)
    return scored, pd.DataFrame(failures)


def advanced_factor_screener_page() -> None:
    st.title("GLOBAL ADVANCED FACTOR SCREENER")
    st.caption("Cross-sectional momentum, value, quality and low-volatility ranking for user-selected IDX / US / global tickers. Provider coverage and accounting definitions vary.")
    defaults = "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AMRT.JK, ANTM.JK, ADRO.JK, AAPL, MSFT, NVDA, GOOGL, AMZN, META, JPM, XOM"
    raw = st.text_area("Universe · Yahoo Finance tickers", defaults, height=90, key="factor_screener_universe")
    period = st.selectbox("History window", ["1y", "2y", "5y"], index=1, key="factor_screener_period")
    minimum_factors = st.selectbox("Minimum available factor scores", [2, 3, 4], index=0, key="factor_screener_min_factors")
    symbols = tuple(dict.fromkeys(x.strip().upper() for x in raw.replace("\n", ",").split(",") if x.strip()))[:80]
    if st.button("RUN GLOBAL FACTOR SCAN", type="primary", key="run_global_factor_scan"):
        if not symbols:
            st.error("Enter at least one ticker.")
        else:
            with st.spinner(f"Scanning {len(symbols)} instruments…"):
                result, failures = fetch_factor_universe(symbols, period)
            st.session_state["ulil_factor_results"] = result
            st.session_state["ulil_factor_failures"] = failures
    data = st.session_state.get("ulil_factor_results", pd.DataFrame())
    failures = st.session_state.get("ulil_factor_failures", pd.DataFrame())
    if data.empty:
        st.info("Run the scan to calculate factor ranks. At least two comparable observations are needed for each cross-sectional factor.")
        if not failures.empty:
            st.dataframe(failures, use_container_width=True, hide_index=True)
        return
    sectors = sorted(data["Sector"].dropna().astype(str).unique())
    selected_sectors = st.multiselect("Sector filter", sectors, default=sectors, key="factor_screener_sectors")
    score_floor = st.slider("Minimum composite score", 0, 100, 0, key="factor_score_floor")
    view = data[(data["Sector"].isna() | data["Sector"].astype(str).isin(selected_sectors)) &
                (data["Available Factors"] >= minimum_factors) &
                (data["Composite Factor Score"] >= score_floor)].copy()
    view = view.sort_values("Composite Factor Score", ascending=False)
    a, b, c, d = st.columns(4)
    a.metric("UNIVERSE SCANNED", len(data))
    b.metric("RANKED", int(data["Composite Factor Score"].notna().sum()))
    c.metric("QUALIFIED", len(view))
    d.metric("TOP FACTOR SCORE", f"{view['Composite Factor Score'].max():.1f}" if not view.empty else "—")
    st.subheader("Composite factor ranking")
    display_cols = ["Factor Rank", "Ticker", "Company", "Sector", "Last", "Composite Factor Score",
                    "Available Factors", "Momentum Score", "Value Score", "Quality Score", "Low Volatility Score"]
    st.dataframe(view[[c for c in display_cols if c in view.columns]], use_container_width=True, hide_index=True)
    st.subheader("Fundamental and risk diagnostics")
    detail_cols = ["Ticker", "1M Momentum %", "3M Momentum %", "6M Momentum %", "12M Momentum %",
                   "Annualized Volatility %", "Maximum Drawdown %", "RSI 14", "P/E", "P/B",
                   "Earnings Yield %", "ROE %", "Profit Margin %", "Dividend Yield %", "Avg Volume 20D"]
    st.dataframe(view[[c for c in detail_cols if c in view.columns]], use_container_width=True, hide_index=True)
    if not view.empty:
        fig = px.bar(view.head(25).sort_values("Composite Factor Score"),
                     x="Composite Factor Score", y="Ticker", color="Composite Factor Score",
                     orientation="h", title="Top 25 composite factor scores", template="plotly_dark")
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("EXPORT FACTOR RANKING CSV", view.to_csv(index=False).encode("utf-8"),
                       "ulil_global_factor_screener.csv", "text/csv")
    if not failures.empty:
        with st.expander(f"Unavailable instruments ({len(failures)})"):
            st.dataframe(failures, use_container_width=True, hide_index=True)
    st.warning("Composite score is an equal-weight average of available cross-sectional percentile ranks, with at least two factors. It is not a forecast, alpha model or investment recommendation. P/E is inverted through earnings yield; negative or missing P/E is excluded. Provider financials can be stale, missing or inconsistent across markets. The 12M factor requires sufficient history.")
