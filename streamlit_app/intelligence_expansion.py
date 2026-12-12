from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

from portfolio_optimization_engine import optimize_long_only


@st.cache_data(ttl=300, show_spinner=False)
def _crypto_history(symbol: str, period: str) -> pd.DataFrame:
    try:
        frame = yf.download(symbol, period=period, auto_adjust=True, progress=False, threads=False)
        if frame is None or frame.empty:
            return pd.DataFrame()
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        return frame.dropna(how="all")
    except Exception:
        return pd.DataFrame()


def crypto_center_page():
    st.title("CRYPTO & DIGITAL ASSET INTELLIGENCE")
    st.caption("Market analytics from Yahoo Finance symbols. This is not an exchange terminal, wallet, custody service, or order-routing connection.")
    defaults = "BTC-USD, ETH-USD, SOL-USD, BNB-USD, XRP-USD, ADA-USD, DOGE-USD, AVAX-USD"
    raw = st.text_input("Digital asset symbols", defaults, key="crypto_universe")
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:30]
    period = st.selectbox("History", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3, key="crypto_period")
    if not symbols:
        st.info("Enter at least one Yahoo Finance crypto symbol.")
        return
    rows, closes = [], {}
    for symbol in symbols:
        data = _crypto_history(symbol, period)
        if data.empty or "Close" not in data:
            rows.append({"Asset": symbol, "Last": np.nan, "24h Change %": np.nan, "Period Return %": np.nan, "Annualized Vol %": np.nan})
            continue
        close = data["Close"].astype(float).dropna()
        closes[symbol] = close
        rows.append({
            "Asset": symbol,
            "Last": float(close.iloc[-1]),
            "24h Change %": float((close.iloc[-1] / close.iloc[-2] - 1) * 100) if len(close) > 1 else np.nan,
            "Period Return %": float((close.iloc[-1] / close.iloc[0] - 1) * 100) if len(close) > 1 else np.nan,
            "Annualized Vol %": float(close.pct_change().std() * np.sqrt(365) * 100) if len(close) > 2 else np.nan,
        })
    table = pd.DataFrame(rows)
    st.subheader("Digital asset market monitor")
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("EXPORT CRYPTO MONITOR CSV", table.to_csv(index=False).encode(), "crypto_market_monitor.csv", "text/csv")
    if closes:
        aligned = pd.concat(closes, axis=1).dropna(how="all")
        selected = st.selectbox("Primary asset chart", list(closes), key="crypto_selected")
        price = closes[selected]
        fig = go.Figure(go.Candlestick(
            x=_crypto_history(selected, period).index,
            open=_crypto_history(selected, period)["Open"],
            high=_crypto_history(selected, period)["High"],
            low=_crypto_history(selected, period)["Low"],
            close=_crypto_history(selected, period)["Close"],
            name=selected,
        ))
        fig.update_layout(template="plotly_dark", height=430, title=f"{selected} · price history", xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Cross-asset correlation")
        returns = aligned.pct_change().dropna(how="all")
        if len(returns.columns) > 1 and len(returns) > 2:
            corr = returns.corr()
            fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdYlGn", aspect="auto")
            fig.update_layout(template="plotly_dark", height=420, title="Historical daily-return correlation")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Need at least two assets with overlapping observations for correlation.")
        st.subheader("Asset return diagnostics")
        selected_returns = price.pct_change().dropna()
        if not selected_returns.empty:
            wealth = (1 + selected_returns).cumprod()
            dd = wealth / wealth.cummax() - 1
            c1, c2, c3 = st.columns(3)
            c1.metric("Max drawdown", f"{dd.min()*100:.2f}%")
            c2.metric("Historical VaR 95% (daily)", f"{selected_returns.quantile(.05)*100:.2f}%")
            tail = selected_returns[selected_returns <= selected_returns.quantile(.05)]
            c3.metric("Historical CVaR 95% (daily)", f"{tail.mean()*100:.2f}%" if not tail.empty else "—")
    st.warning("Crypto markets trade continuously and may have fragmented liquidity. Yahoo Finance coverage, timestamps, and quote freshness vary. No exchange order book, funding-rate feed, on-chain data, wallet signing, or live trading is connected.")


@st.cache_data(ttl=900, show_spinner=False)
def gdelt_search(query: str, mode: str, max_records: int) -> pd.DataFrame:
    endpoint = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": mode,
        "format": "json",
        "maxrecords": max_records,
        "sort": "HybridRel",
    }
    try:
        response = requests.get(endpoint, params=params, timeout=25, headers={"User-Agent": "UlilTerminal/1.0"})
        response.raise_for_status()
        payload = response.json()
        articles = payload.get("articles", []) if isinstance(payload, dict) else []
        rows = []
        for item in articles:
            rows.append({
                "Title": item.get("title"),
                "Source": item.get("domain"),
                "Published": item.get("seendate"),
                "Language": item.get("language"),
                "Country": item.get("sourcecountry"),
                "URL": item.get("url"),
            })
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame(columns=["Title", "Source", "Published", "Language", "Country", "URL"])


def geopolitics_maritime_page():
    st.title("GEOPOLITICS & MARITIME INTELLIGENCE")
    st.caption("Open-source news discovery through GDELT DOC API. Headlines are indicators for analyst review, not verified events or operational maritime tracking.")
    presets = {
        "Red Sea / Suez": '("Red Sea" OR Suez OR Bab el-Mandeb) (shipping OR vessel OR port OR security)',
        "South China Sea": '"South China Sea" (shipping OR maritime OR coast guard OR port)',
        "Strait of Malacca": '("Strait of Malacca" OR Malacca Strait) (shipping OR vessel OR piracy)',
        "Taiwan Strait": '("Taiwan Strait" OR Taiwan) (shipping OR naval OR trade)',
        "Energy supply routes": '(oil OR LNG OR energy) (tanker OR shipping OR chokepoint)',
        "Custom query": "",
    }
    a, b = st.columns([2, 1])
    with a:
        topic = st.selectbox("Monitoring theme", list(presets), key="geo_topic")
        query = st.text_input("GDELT query", presets[topic], key="geo_query")
    with b:
        count = st.selectbox("Maximum headlines", [10, 25, 50, 75], index=1, key="geo_count")
        mode = st.selectbox("Sort mode", ["HybridRel", "DateDesc", "DateAsc"], index=0, key="geo_sort")
    if st.button("SEARCH OPEN-SOURCE REPORTING", type="primary", key="geo_search"):
        if not query.strip():
            st.error("Enter a search query.")
        else:
            with st.spinner("Querying GDELT…"):
                result = gdelt_search(query.strip(), mode, int(count))
            st.session_state["geo_last_result"] = result
            st.session_state["geo_last_query"] = query.strip()
    result = st.session_state.get("geo_last_result", pd.DataFrame())
    if isinstance(result, pd.DataFrame) and not result.empty:
        st.metric("HEADLINES RETURNED", len(result))
        st.dataframe(result, use_container_width=True, hide_index=True, column_config={"URL": st.column_config.LinkColumn("Open source", display_text="Open")})
        st.download_button("EXPORT INTELLIGENCE RESULTS CSV", result.to_csv(index=False).encode(), "geopolitics_maritime_open_sources.csv", "text/csv")
        st.caption("Query: " + str(st.session_state.get("geo_last_query", "")))
    else:
        st.info("Run a search to retrieve public reporting. If no results appear, broaden the query or check provider availability.")
    st.warning("GDELT is a media-monitoring source, not a vessel AIS provider, military intelligence feed, or event verification service. No live ship positions, routes, identities, threat scores, or conflict forecasts are fabricated.")


def portfolio_optimizer_page(history_fn):
    st.title("PORTFOLIO OPTIMIZATION & RISK LAB")
    st.caption("Long-only mean-variance analytics using historical daily returns from the connected market data provider.")
    raw = st.text_input("Universe (comma-separated)", "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK", key="optimizer_symbols")
    period = st.selectbox("Estimation window", ["6mo", "1y", "2y", "5y"], index=2, key="optimizer_period")
    capital = float(st.number_input("Portfolio capital", min_value=1000.0, value=100000000.0, step=1000000.0, key="optimizer_capital"))
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:20]
    if len(symbols) < 2:
        st.info("At least two instruments are required.")
        return
    closes = {}
    for symbol in symbols:
        data = history_fn(symbol, period)
        if data is not None and not data.empty and "Close" in data:
            closes[symbol] = data["Close"].astype(float)
    prices = pd.concat(closes, axis=1).dropna() if len(closes) >= 2 else pd.DataFrame()
    if prices.empty or len(prices) < 30:
        st.warning("Insufficient overlapping price history. Need at least two assets and 30 aligned observations.")
        return
    returns = prices.pct_change().dropna()
    if len(returns) < 20:
        st.warning("Insufficient aligned return history.")
        return
    n = len(returns.columns)
    mu = returns.mean().to_numpy() * 252
    cov = returns.cov().to_numpy() * 252
    cov = (cov + cov.T) / 2
    st.subheader("Estimation diagnostics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Assets", n)
    c2.metric("Aligned daily observations", len(returns))
    c3.metric("Annualized estimation window", f"{len(returns)/252:.2f} years")
    st.caption("Expected returns are historical arithmetic means annualized by 252. Covariance is sample covariance annualized by 252. These estimates are noisy and sensitive to the chosen window.")
    st.subheader("Current holdings & trading costs")
    default_holdings = pd.DataFrame({"Asset": returns.columns, "Current weight %": [100.0 / n] * n})
    current_holdings = st.data_editor(default_holdings, use_container_width=True, hide_index=True,
                                      key="opt_current_holdings", disabled=["Asset"])
    current_values = pd.to_numeric(current_holdings["Current weight %"], errors="coerce")
    if current_values.isna().any() or (current_values < 0).any() or current_values.sum() <= 0:
        st.error("Current holdings must be non-negative numeric weights with a positive total.")
        return
    current_weights = current_values.to_numpy(dtype=float) / current_values.sum()
    transaction_cost_bps = float(st.number_input("Estimated one-way transaction cost (bps)", min_value=0.0,
                                                  max_value=500.0, value=10.0, step=1.0,
                                                  key="opt_transaction_cost_bps"))
    st.caption("Cost-adjusted return subtracts estimated one-way turnover × transaction cost. Default current holdings are equal-weighted; replace them with actual portfolio weights.")
    st.subheader("Optimization constraints")
    min_weight = float(st.number_input("Minimum weight per asset (%)", 0.0, 100.0, 0.0, 1.0, key="opt_min_weight")) / 100
    max_weight = float(st.number_input("Maximum weight per asset (%)", 1.0, 100.0, 100.0, 1.0, key="opt_max_weight")) / 100
    rf = float(st.number_input("Risk-free rate (%)", value=0.0, step=0.25, key="opt_rf")) / 100
    sims = int(st.slider("Candidate portfolios", 1000, 30000, 8000, 1000, key="opt_sims"))
    target_vol_pct = float(st.number_input("Optional target annualized volatility (%)", min_value=0.0,
                                           max_value=200.0, value=0.0, step=0.5,
                                           key="opt_target_volatility"))
    if min_weight * n > 1 or max_weight * n < 1 or min_weight > max_weight:
        st.error("Infeasible weight bounds: check minimum/maximum weights against the number of assets.")
        return
    if st.button("OPTIMIZE PORTFOLIO", type="primary", key="run_optimizer"):
        try:
            optimized = optimize_long_only(
                mu, cov, risk_free_rate=rf, min_weight=min_weight,
                max_weight=max_weight, candidates=sims, seed=2026,
                target_volatility=(target_vol_pct / 100 if target_vol_pct > 0 else None),
                current_weights=current_weights, transaction_cost_bps=transaction_cost_bps
            )
        except (ValueError, RuntimeError) as exc:
            st.error(f"Portfolio optimizer: {exc}")
            return
        candidates = optimized["weights"]
        exp_ret = optimized["returns"]
        vol = optimized["volatility"]
        sharpe = optimized["sharpe"]
        selected = {
            "Minimum volatility": optimized["minimum_volatility_index"],
            "Maximum Sharpe": optimized["maximum_sharpe_index"],
        }
        if optimized["target_volatility_index"] is not None:
            selected["Target volatility"] = optimized["target_volatility_index"]
        st.caption(
            f"Constrained SLSQP solutions · {optimized['candidate_count']:,} feasible Monte Carlo frontier samples "
            "plus numerical optimizer solutions. Covariance is symmetrized and eigenvalue-floored for stability."
        )
        points = pd.DataFrame({"Volatility %": vol * 100, "Net expected return %": exp_ret * 100, "Sharpe (net)": sharpe})
        fig = px.scatter(points, x="Volatility %", y="Net expected return %", color="Sharpe (net)", color_continuous_scale="Viridis", title="Cost-adjusted long-only portfolio candidates")
        for label, idx in selected.items():
            fig.add_trace(go.Scatter(x=[vol[idx] * 100], y=[exp_ret[idx] * 100], mode="markers+text", text=[label], textposition="top center", marker=dict(size=14, symbol="star"), name=label))
        fig.update_layout(template="plotly_dark", height=480)
        st.plotly_chart(fig, use_container_width=True)
        for label, idx in selected.items():
            weights = candidates[idx]
            rows = pd.DataFrame({"Asset": returns.columns, "Weight %": weights * 100, "Allocation": weights * capital})
            st.subheader(label)
            a, b, c = st.columns(3)
            a.metric("Expected annual return", f"{exp_ret[idx]*100:.2f}%")
            b.metric("Annualized volatility", f"{vol[idx]*100:.2f}%")
            c.metric("Sharpe (net of estimated cost)", f"{sharpe[idx]:.3f}")
            d, e, f = st.columns(3)
            d.metric("Gross expected return", f"{optimized['gross_returns'][idx]*100:.2f}%")
            e.metric("Estimated one-way turnover", f"{optimized['turnover'][idx]*100:.2f}%")
            f.metric("Estimated cost drag", f"{optimized['transaction_cost'][idx]*100:.2f}%")
            st.dataframe(rows, use_container_width=True, hide_index=True)
            st.download_button(f"EXPORT {label.upper()} WEIGHTS", rows.to_csv(index=False).encode(), f"portfolio_{idx}_weights.csv", "text/csv", key=f"export_opt_{idx}")
        st.warning("The two selected portfolios are constrained numerical SLSQP solutions; the plotted cloud is a Monte Carlo candidate sample, not a complete efficient frontier or proof of a global optimum. Historical mean/covariance estimates are unstable; taxes, market impact, liquidity constraints, robust estimation and out-of-sample validation remain outside this model.")
