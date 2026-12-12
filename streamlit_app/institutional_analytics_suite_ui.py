"""Streamlit UI for the institutional analytics suite."""
from __future__ import annotations

import pandas as pd
import streamlit as st
import plotly.express as px

from institutional_analytics_suite import market_regime, portfolio_risk, execution_cost, portfolio_liquidity_risk


def institutional_analytics_suite_page(history):
    st.title("INSTITUTIONAL ANALYTICS SUITE")
    st.caption("Cross-asset regime, portfolio risk decomposition and implementation-shortfall analysis. Research tools only.")
    tabs = st.tabs(["Market Regime & Correlation", "Portfolio Risk Attribution", "Execution Cost / TCA", "Portfolio Liquidity Risk"])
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
            e, f, g = st.columns(3)
            e.metric(f'GAUSSIAN VaR {confidence:.0%}', f'{result["parametric_var"]:.2%}')
            f.metric(f'GAUSSIAN CVaR {confidence:.0%}', f'{result["parametric_cvar"]:.2%}')
            g.metric("COMPLETE OBSERVATIONS", f'{result["observations"]:,}')
            st.dataframe(result["contributions"], use_container_width=True)
            st.line_chart((1 + result["portfolio_returns"]).cumprod(), use_container_width=True)
            st.caption(f'Risk estimates use {result["observations"]} complete daily observations. Gaussian VaR/CVaR assume normally distributed daily portfolio returns; these model outputs are not loss limits.')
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

    with tabs[3]:
        st.caption("Upload current holdings and observed average daily volume/spread. Outputs are scenario estimates, not guaranteed market impact.")
        template = pd.DataFrame(columns=["Symbol", "Quantity", "Price", "ADV Shares", "Spread bps"])
        st.download_button("DOWNLOAD LIQUIDITY TEMPLATE", template.to_csv(index=False).encode(), "ulil_liquidity_template.csv", "text/csv")
        upload = st.file_uploader("Holdings + liquidity inputs CSV", type=["csv"], key="ias_liquidity_upload")
        participation = st.slider("Maximum participation of ADV", 1, 50, 10, key="ias_liquidity_participation") / 100
        impact = st.number_input("Square-root impact coefficient (bps)", min_value=0.0, value=25.0, step=1.0, key="ias_liquidity_impact")
        stress_col1, stress_col2 = st.columns(2)
        with stress_col1:
            adv_haircut = st.slider("Stress: ADV reduction (%)", 0, 90, 30, 5, key="ias_liquidity_adv_haircut") / 100
        with stress_col2:
            spread_multiplier = st.slider("Stress: spread multiplier", 1.0, 5.0, 2.0, 0.25, key="ias_liquidity_spread_multiplier")
        if upload is not None and st.button("RUN LIQUIDITY STRESS", type="primary", key="ias_liquidity_run"):
            try:
                result = portfolio_liquidity_risk(pd.read_csv(upload), participation, impact, adv_haircut, spread_multiplier)
                st.session_state["ias_liquidity_result"] = result
            except (ValueError, TypeError, pd.errors.ParserError) as exc:
                st.error(str(exc))
        result = st.session_state.get("ias_liquidity_result")
        if result:
            a, b, c = st.columns(3)
            a.metric("PORTFOLIO MARKET VALUE", f'{result["portfolio_market_value"]:,.2f}')
            b.metric("EST. LIQUIDATION COST", f'{result["estimated_liquidation_cost"]:,.2f}', f'{result["weighted_liquidation_cost_bps"]:.2f} bps')
            c.metric("SLOWEST BASE LIQUIDATION", f'{result["max_days_to_liquidate"]:.1f} trading days')
            d, e, fcol = st.columns(3)
            d.metric("STRESSED LIQUIDATION COST", f'{result["stressed_estimated_liquidation_cost"]:,.2f}', f'{result["stressed_weighted_liquidation_cost_bps"]:.2f} bps')
            e.metric("STRESSED MAX DAYS", f'{result["max_stressed_days_to_liquidate"]:.1f} trading days')
            fcol.metric("INCREMENTAL STRESS COST", f'{result["liquidity_stress_cost_increase"]:,.2f}')
            st.dataframe(result["holdings"], use_container_width=True, hide_index=True)
            st.download_button("EXPORT LIQUIDITY RISK CSV", result["holdings"].to_csv(index=False).encode(), "ulil_portfolio_liquidity_risk.csv", "text/csv")
            st.caption(f'Stress assumptions: ADV reduced by {result["adv_haircut"]:.0%}; quoted spread multiplied by {result["spread_multiplier"]:.2f}x. Model: half quoted spread plus a square-root participation impact proxy; liquidation horizon assumes constant stressed ADV and selected participation. Excludes volatility regime shifts, market closures, price gaps, nonlinear crowding and actual venue depth.')
