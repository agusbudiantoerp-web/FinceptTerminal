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


def run_arena(prices: pd.DataFrame, transaction_cost_bps: float = 5.0,
              train_fraction: float = 0.70) -> tuple[pd.DataFrame, pd.DataFrame]:
    if prices.empty or prices.shape[1] == 0:
        raise ValueError("Price matrix is empty.")
    if not np.isfinite(transaction_cost_bps) or not 0 <= transaction_cost_bps <= 500:
        raise ValueError("Transaction cost must be between 0 and 500 bps.")
    if not np.isfinite(train_fraction) or not 0.50 <= train_fraction <= 0.90:
        raise ValueError("Training fraction must be between 50% and 90%.")
    prices = prices.apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan).dropna(how="all").ffill().dropna()
    if len(prices) < 40:
        raise ValueError("At least 40 observations are required.")
    rows, curves = [], {}
    for symbol in prices.columns:
        series = prices[symbol].dropna()
        if len(series) < 40:
            continue
        daily = series.pct_change().fillna(0.0)
        split = int(len(series) * train_fraction)
        if split < 20 or len(series) - split < 20:
            continue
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
            train_net = net.iloc[:split]
            oos_net = net.iloc[split:]
            oos_wealth = (1.0 + oos_net).cumprod()
            oos_vol = float(oos_net.std(ddof=1) * np.sqrt(252)) if len(oos_net) > 1 else 0.0
            oos_sharpe = float(oos_net.mean() * 252 / oos_vol) if oos_vol > 1e-12 else np.nan
            oos_dd = oos_wealth / oos_wealth.cummax() - 1.0
            oos_years = len(oos_net) / 252
            oos_cagr = (float(oos_wealth.iloc[-1]) ** (1.0 / oos_years) - 1.0) * 100 if oos_years and oos_wealth.iloc[-1] > 0 else np.nan
            benchmark_net = net.iloc[split:] if strategy == "Buy & Hold" else None
            # Same-symbol buy-and-hold is calculated independently as the OOS benchmark.
            bh_signal = _signals(series)["Buy & Hold"].reindex(series.index).fillna(0.0).shift(1).fillna(0.0)
            bh_turnover = bh_signal.diff().abs().fillna(bh_signal.abs())
            bh_net = (bh_signal * daily - bh_turnover * (transaction_cost_bps / 10000.0)).iloc[split:]
            active = oos_net - bh_net
            tracking_error = float(active.std(ddof=1) * np.sqrt(252)) if len(active) > 1 else 0.0
            info_ratio = float(active.mean() * 252 / tracking_error) if tracking_error > 1e-12 else np.nan
            rows.append({"Symbol": symbol, "Strategy": strategy, "Total Return %": total,
                         "CAGR %": cagr, "Volatility %": volatility, "Sharpe": sharpe,
                         "Max Drawdown %": drawdown.min() * 100,
                         "Win Rate %": (net[signal > 0] > 0).mean() * 100 if (signal > 0).any() else 0.0,
                         "Turnover": float(turnover.sum()), "Training Sharpe": float(train_net.mean() * 252 / (train_net.std(ddof=1) * np.sqrt(252))) if len(train_net)>1 and train_net.std(ddof=1)>1e-12 else np.nan,
                         "OOS Return %": (float(oos_wealth.iloc[-1]) - 1.0) * 100,
                         "OOS CAGR %": oos_cagr, "OOS Sharpe": oos_sharpe,
                         "OOS Max Drawdown %": float(oos_dd.min()) * 100,
                         "OOS Active Return %": float((oos_wealth.iloc[-1] - (1.0 + bh_net).prod()) * 100),
                         "OOS Tracking Error %": tracking_error * 100, "OOS Information Ratio": info_ratio})
            curves[f"{symbol} · {strategy}"] = wealth.rename(f"{symbol} · {strategy}")
    leaderboard = pd.DataFrame(rows)
    if leaderboard.empty:
        raise ValueError("No symbol has enough valid observations.")
    leaderboard = leaderboard.sort_values(["OOS Sharpe", "OOS CAGR %"], ascending=False, na_position="last").reset_index(drop=True)
    leaderboard.insert(0, "OOS Rank", np.arange(1, len(leaderboard) + 1))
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
    train_fraction_pct = st.slider("Training sample (%) · remainder is out-of-sample", 50, 90, 70, 5)
    symbols = tuple(dict.fromkeys(s.strip().upper() for s in symbols_text.split(",") if s.strip()))[:12]
    if st.button("RUN STRATEGY TOURNAMENT", type="primary"):
        with st.spinner("Downloading prices and running strategy contestants..."):
            prices = _download_prices(symbols, period)
            try:
                board, curves = run_arena(prices, cost, train_fraction_pct / 100.0)
                st.session_state["ulil_alpha_board"] = board
                st.session_state["ulil_alpha_curves"] = curves
            except Exception as exc:
                st.error(f"Tournament could not run: {type(exc).__name__}: {exc}")
    board = st.session_state.get("ulil_alpha_board")
    curves = st.session_state.get("ulil_alpha_curves")
    if board is None:
        st.info("Run a tournament to populate the leaderboard.")
        return
    st.subheader("Out-of-sample leaderboard")
    st.caption("Ranking uses OOS Sharpe then OOS CAGR. Training metrics are shown separately; all strategies use lagged signals and modeled costs.")
    st.dataframe(board, use_container_width=True, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                 ["Total Return %", "CAGR %", "Volatility %", "Sharpe", "Max Drawdown %", "Win Rate %", "Turnover"]})
    st.subheader("Cross-symbol consistency")
    st.caption("Aggregates held-out results across symbols. Each symbol is one observation; medians and positive-return coverage reduce dependence on a single standout instrument. This is descriptive, not a statistical significance test.")
    try:
        consistency = summarize_arena_consistency(board)
        st.dataframe(consistency, use_container_width=True, hide_index=True)
        st.download_button("EXPORT CROSS-SYMBOL CONSISTENCY CSV",
                           consistency.to_csv(index=False).encode("utf-8"),
                           "ulil_alpha_arena_consistency.csv", "text/csv")
    except ValueError as exc:
        st.warning(f"Consistency summary unavailable: {exc}")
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
    st.caption("OOS Active Return compares each contestant with same-symbol Buy & Hold over the held-out period; OOS information ratio uses daily active returns. Yahoo Finance historical prices may be delayed, incomplete or adjusted. No order routing, wallet connection, or live competition is enabled.")



def summarize_arena_consistency(leaderboard: pd.DataFrame) -> pd.DataFrame:
    """Aggregate OOS strategy results across symbols without inventing missing observations."""
    required = {"Symbol", "Strategy", "OOS Return %", "OOS CAGR %",
                "OOS Sharpe", "OOS Max Drawdown %"}
    if not isinstance(leaderboard, pd.DataFrame):
        raise ValueError("Leaderboard must be a pandas DataFrame.")
    if leaderboard.columns.has_duplicates:
        raise ValueError("Leaderboard columns must be unique.")
    missing = required - set(leaderboard.columns)
    if missing:
        raise ValueError(f"Leaderboard is missing columns: {', '.join(sorted(missing))}.")
    if leaderboard.empty:
        raise ValueError("Leaderboard is empty.")
    frame = leaderboard[list(required)].copy()
    for column in ("Symbol", "Strategy"):
        frame[column] = frame[column].astype("string").str.strip()
        if frame[column].isna().any() or frame[column].eq("").any():
            raise ValueError(f"{column} values must be populated.")
    if frame.duplicated(["Symbol", "Strategy"]).any():
        raise ValueError("Each symbol/strategy pair must be unique.")
    metrics = ["OOS Return %", "OOS CAGR %", "OOS Sharpe", "OOS Max Drawdown %"]
    for column in metrics:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        observed = frame[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(observed).all():
            raise ValueError(f"{column} must contain only finite values or missing values.")
    rows = []
    for strategy, group in frame.groupby("Strategy", sort=True):
        returns = group["OOS Return %"].dropna()
        cagrs = group["OOS CAGR %"].dropna()
        sharpes = group["OOS Sharpe"].dropna()
        drawdowns = group["OOS Max Drawdown %"].dropna()
        rows.append({
            "Strategy": str(strategy),
            "Symbol Coverage": int(group["Symbol"].nunique()),
            "Return Coverage": int(len(returns)),
            "Positive OOS Symbols": int((returns > 0).sum()),
            "Negative OOS Symbols": int((returns < 0).sum()),
            "Flat OOS Symbols": int((returns == 0).sum()),
            "Positive OOS Rate %": float((returns > 0).mean() * 100) if len(returns) else np.nan,
            "Median OOS Return %": float(returns.median()) if len(returns) else np.nan,
            "Worst OOS Return %": float(returns.min()) if len(returns) else np.nan,
            "Median OOS CAGR %": float(cagrs.median()) if len(cagrs) else np.nan,
            "Median OOS Sharpe": float(sharpes.median()) if len(sharpes) else np.nan,
            "Median OOS Max Drawdown %": float(drawdowns.median()) if len(drawdowns) else np.nan,
        })
    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["Positive OOS Rate %", "Median OOS Return %", "Median OOS Sharpe"],
        ascending=False, na_position="last"
    ).reset_index(drop=True)
    result.insert(0, "Consistency Rank", np.arange(1, len(result) + 1))
    return result
