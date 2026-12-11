from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


def _signals(prices: pd.Series) -> dict[str, pd.Series]:
    ret = prices.pct_change().fillna(0.0)
    fast = prices.rolling(20, min_periods=10).mean()
    slow = prices.rolling(60, min_periods=30).mean()
    momentum = prices.pct_change(60)
    mean = prices.rolling(20, min_periods=10).mean()
    std = prices.rolling(20, min_periods=10).std().replace(0, np.nan)
    zscore = (prices - mean) / std
    return {
        "Buy & Hold": pd.Series(1.0, index=prices.index),
        "Trend Following": (fast > slow).astype(float),
        "Momentum": (momentum > 0).astype(float),
        "Mean Reversion": (zscore < -1.0).astype(float),
    }


def run_arena(prices: pd.DataFrame, transaction_cost_bps: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    if prices.empty or prices.shape[1] == 0:
        raise ValueError("Price matrix is empty.")
    prices = prices.apply(pd.to_numeric, errors="coerce").dropna(how="all").ffill().dropna()
    if len(prices) < 40:
        raise ValueError("At least 40 observations are required.")
    rows, curves = [], {}
    for symbol in prices.columns:
        series = prices[symbol].dropna()
        if len(series) < 40:
            continue
        daily = series.pct_change().fillna(0.0)
        for strategy, raw_signal in _signals(series).items():
            signal = raw_signal.reindex(series.index).fillna(0.0).shift(1).fillna(0.0)
            turnover = signal.diff().abs().fillna(signal.abs())
            net = signal * daily - turnover * (transaction_cost_bps / 10000.0)
            wealth = (1.0 + net).cumprod()
            years = len(net) / 252
            total = (wealth.iloc[-1] - 1.0) * 100
            cagr = (wealth.iloc[-1] ** (1.0 / years) - 1.0) * 100 if years and wealth.iloc[-1] > 0 else np.nan
            volatility = net.std() * np.sqrt(252) * 100
            sharpe = (net.mean() * 252) / (net.std() * np.sqrt(252)) if net.std() > 0 else np.nan
            drawdown = wealth / wealth.cummax() - 1.0
            rows.append({"Symbol": symbol, "Strategy": strategy, "Total Return %": total,
                         "CAGR %": cagr, "Volatility %": volatility, "Sharpe": sharpe,
                         "Max Drawdown %": drawdown.min() * 100,
                         "Win Rate %": (net[signal > 0] > 0).mean() * 100 if (signal > 0).any() else 0.0,
                         "Turnover": float(turnover.sum())})
            curves[f"{symbol} · {strategy}"] = wealth.rename(f"{symbol} · {strategy}")
    leaderboard = pd.DataFrame(rows)
    if leaderboard.empty:
        raise ValueError("No symbol has enough valid observations.")
    leaderboard = leaderboard.sort_values(["Sharpe", "CAGR %"], ascending=False, na_position="last").reset_index(drop=True)
    return leaderboard, pd.concat(curves.values(), axis=1).sort_index().ffill()


@st.cache_data(ttl=900, show_spinner=False)
def _download_prices(symbols: tuple[str, ...], period: str) -> pd.DataFrame:
    result = {}
    for symbol in symbols:
        try:
            frame = yf.download(symbol, period=period, auto_adjust=True, progress=False, threads=False)
            if frame is not None and not frame.empty:
                if isinstance(frame.columns, pd.MultiIndex):
                    frame.columns = frame.columns.get_level_values(0)
                result[symbol] = frame["Close"].dropna()
        except Exception:
            continue
    return pd.DataFrame(result).sort_index().ffill().dropna(how="all")


def alpha_arena_page() -> None:
    st.title("ALPHA ARENA · STRATEGY TOURNAMENT")
    st.caption("Compete transparent rule-based strategies on historical market data. Signals are lagged one bar to reduce look-ahead bias; this is a research simulation, not live trading or reinforcement-learning execution.")
    symbols_text = st.text_input("Symbols (comma-separated)", "BBCA.JK, BBRI.JK, BMRI.JK, AAPL, MSFT, NVDA")
    period = st.selectbox("Historical window", ["6mo", "1y", "2y", "5y"], index=2)
    cost = st.slider("Transaction cost (bps per unit turnover)", 0.0, 50.0, 5.0, 1.0)
    symbols = tuple(dict.fromkeys(s.strip().upper() for s in symbols_text.split(",") if s.strip()))[:12]
    if st.button("RUN STRATEGY TOURNAMENT", type="primary"):
        with st.spinner("Downloading prices and running strategy contestants..."):
            prices = _download_prices(symbols, period)
            try:
                board, curves = run_arena(prices, cost)
                st.session_state["ulil_alpha_board"] = board
                st.session_state["ulil_alpha_curves"] = curves
            except Exception as exc:
                st.error(f"Tournament could not run: {type(exc).__name__}: {exc}")
    board = st.session_state.get("ulil_alpha_board")
    curves = st.session_state.get("ulil_alpha_curves")
    if board is None:
        st.info("Run a tournament to populate the leaderboard.")
        return
    st.subheader("Leaderboard")
    st.dataframe(board, use_container_width=True, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                 ["Total Return %", "CAGR %", "Volatility %", "Sharpe", "Max Drawdown %", "Win Rate %", "Turnover"]})
    st.subheader("Equity curves")
    selected = st.multiselect("Strategies to compare", list(curves.columns),
                              default=list(curves.columns[:min(8, len(curves.columns))]))
    if selected:
        chart = curves[selected].reset_index(names="Date").melt(id_vars="Date", var_name="Contestant", value_name="Growth of $1")
        st.plotly_chart(px.line(chart, x="Date", y="Growth of $1", color="Contestant",
                                title="Net equity curves after modeled transaction costs"),
                        use_container_width=True)
    st.download_button("EXPORT LEADERBOARD CSV", board.to_csv(index=False).encode("utf-8"),
                       "ulil_alpha_arena_leaderboard.csv", "text/csv")
    st.download_button("EXPORT EQUITY CURVES CSV", curves.to_csv(index=True).encode("utf-8"),
                       "ulil_alpha_arena_curves.csv", "text/csv")
    st.caption("Yahoo Finance historical prices may be delayed, incomplete or adjusted. No order routing, wallet connection, or live competition is enabled.")
