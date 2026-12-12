"""Streamlit UI for the institutional analytics suite."""
from __future__ import annotations

import pandas as pd
import streamlit as st
import plotly.express as px

from institutional_analytics_suite import market_regime, portfolio_risk, execution_cost


def institutional_analytics_suite_page(history):
    st.title("INSTITUTIONAL ANALYTICS SUITE")
    st.caption("Cross-asset regime, portfolio risk decomposition and implementation-shortfall analysis. Research tools only.")
    tabs = st.tabs(["Market Regime & Correlation", "Portfolio Risk Attribution", "Execution Cost / TCA"])
    with tabs[0]:
        raw = st.text_input("Cross-asset universe", "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, AAPL, MSFT, GC=F, CL=F", key="ias_universe")
        lookback = st.slider("Regime lookback (trading days)", 20, 252, 63, key="ias_lookback")
        symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:30]
        if st.button("ANALYZE MARKET REGIME", type="primary", key="ias_regime_run"):
            prices = {}
            for symbol in symbols:
                frame = history(symbol, "2y")
                if frame is not None and not frame.empty and "Close" in frame:
                    prices[symbol] = pd.to_numeric(frame["Close"], errors="coerce")
            try:
                result = market_regime(pd.DataFrame(prices), lookback)
                st.session_state["ias_regime_result"] = result
            except ValueError as exc:
                st.error(str(exc))
        result = st.session_state.get("ias_regime_result")
        if result:
            a, b, c = st.columns(3)
            a.metric("REGIME", result["regime"])
            b.metric("ADVANCING ASSETS", f'{result["breadth"]:.1%}' if pd.notna(result["breadth"]) else "—")
            c.metric("MEDIAN REALIZED VOL.", f'{result["median_annualized_volatility"]:.1%}' if pd.notna(result["median_annualized_volatility"]) else "—")
            st.dataframe(result["asset_metrics"], use_container_width=True)
            if result["correlation"].notna().any().any():
                fig = px.imshow(result["correlation"], text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdYlGn", aspect="auto")
                fig.update_layout(template="plotly_dark", height=430)
                st.plotly_chart(fig, use_container_width=True)
            st.caption("Regime classification is a transparent heuristic on historical momentum, breadth and realized volatility—not a forecast.")
    with tabs[1]:
        raw = st.text_input("Portfolio tickers", "BBCA.JK, BBRI.JK, BMRI.JK", key="ias_portfolio")
        weights_raw = st.text_input("Weights (%) in the same order", "40, 35, 25", key="ias_weights")
        confidence = st.selectbox("Historical VaR confidence", [0.90, 0.95, 0.99], index=1, format_func=lambda x: f"{x:.0%}", key="ias_conf")
        symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:20]
        if st.button("CALCULATE PORTFOLIO RISK", type="primary", key="ias_risk_run"):
            try:
                values = [float(x.strip()) for x in weights_raw.split(",")]
                if len(values) != len(symbols):
                    raise ValueError("Jumlah bobot harus sama dengan jumlah ticker.")
                prices = {}
                for symbol in symbols:
                    frame = history(symbol, "2y")
                    if frame is not None and not frame.empty and "Close" in frame:
                        prices[symbol] = pd.to_numeric(frame["Close"], errors="coerce")
                px_frame = pd.DataFrame(prices).sort_index().ffill()
                returns = px_frame.pct_change().dropna()
                result = portfolio_risk(returns, dict(zip(symbols, values)), confidence)
                st.session_state["ias_risk_result"] = result
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
        result = st.session_state.get("ias_risk_result")
        if result:
            a, b, c, d = st.columns(4)
            a.metric("ANNUALIZED VOL.", f'{result["annualized_volatility"]:.2%}')
            b.metric(f'HIST. VaR {confidence:.0%}', f'{result["historical_var"]:.2%}')
            c.metric(f'HIST. CVaR {confidence:.0%}', f'{result["historical_cvar"]:.2%}')
            d.metric("MAX DRAWDOWN", f'{result["max_drawdown"]:.2%}')
            st.dataframe(result["contributions"], use_container_width=True)
            st.line_chart((1 + result["portfolio_returns"]).cumprod(), use_container_width=True)
            st.caption(f'Risk estimate based on {result["observations"]} complete daily observations. Historical VaR/CVaR are not loss limits.')
    with tabs[2]:
        st.caption("Enter actual arrival benchmark and average execution price from your own broker/fill records.")
        a, b = st.columns(2)
        with a:
            side = st.selectbox("Side", ["BUY", "SELL"], key="ias_tca_side")
            arrival = st.number_input("Arrival price", min_value=0.000001, value=100.0, format="%.6f", key="ias_tca_arrival")
            execution = st.number_input("Average execution price", min_value=0.000001, value=100.1, format="%.6f", key="ias_tca_exec")
        with b:
            quantity = st.number_input("Executed quantity", min_value=0.000001, value=1000.0, key="ias_tca_qty")
            fees = st.number_input("Fees (bps of execution notional)", min_value=0.0, value=2.0, step=0.5, key="ias_tca_fees")
        if st.button("CALCULATE IMPLEMENTATION SHORTFALL", type="primary", key="ias_tca_run"):
            result = execution_cost(side, arrival, execution, quantity, fees)
            st.session_state["ias_tca_result"] = result
        result = st.session_state.get("ias_tca_result")
        if result:
            a, b, c, d = st.columns(4)
            a.metric("SIGNED SLIPPAGE", f'{result["slippage_bps"]:+.2f} bps')
            b.metric("SLIPPAGE COST", f'{result["slippage_cost"]:,.2f}')
            c.metric("FEES", f'{result["fees"]:,.2f}')
            d.metric("TOTAL COST", f'{result["total_cost"]:,.2f}', f'{result["total_cost_bps"]:.2f} bps')
            st.caption("Positive total cost indicates implementation shortfall. Negative slippage can represent price improvement; fees remain a cost.")
