from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from options_pricing_greeks import (black_scholes_greeks, implied_volatility,
                                    option_scenario_grid, aggregate_option_portfolio,
                                    build_implied_volatility_surface, diagnose_option_surface,
                                    aggregate_option_portfolio_stress, black_scholes_price)

SAMPLE_POSITIONS = pd.DataFrame([
    {"option_type":"CALL","side":"LONG","quantity":10,"multiplier":100,"spot":100,
     "strike":100,"maturity_years":0.5,"risk_free_rate":0.04,"dividend_yield":0.01,"implied_volatility":0.25},
    {"option_type":"PUT","side":"SHORT","quantity":5,"multiplier":100,"spot":100,
     "strike":95,"maturity_years":0.25,"risk_free_rate":0.04,"dividend_yield":0.01,"implied_volatility":0.28},
])


def options_pricing_greeks_page():
    st.title("INSTITUTIONAL OPTIONS PRICING & GREEKS INTELLIGENCE")
    st.caption("European Black–Scholes–Merton pricing, implied volatility, full first-order/second-order Greeks, scenario grid and multi-position exposure aggregation.")
    tabs = st.tabs(["OPTION PRICER","IMPLIED VOLATILITY","SCENARIO ANALYSIS","PORTFOLIO GREEKS","VOLATILITY SURFACE","PORTFOLIO STRESS"])
    with tabs[0]:
        c1,c2,c3 = st.columns(3)
        with c1:
            spot=st.number_input("Underlying spot",min_value=0.01,value=100.0,step=1.0,key="op_spot")
            strike=st.number_input("Strike",min_value=0.01,value=100.0,step=1.0,key="op_strike")
            maturity=st.number_input("Maturity (years)",min_value=0.001,value=0.5,step=0.05,key="op_t")
        with c2:
            rate=st.number_input("Risk-free rate (%)",value=4.0,step=0.25,key="op_r")/100
            dividend=st.number_input("Continuous dividend yield (%)",value=1.0,step=0.25,key="op_q")/100
            vol=st.number_input("Volatility (%)",min_value=0.1,value=25.0,step=1.0,key="op_vol")/100
        with c3:
            kind=st.selectbox("Option type",["CALL","PUT"],key="op_kind")
            st.caption("Rates, dividend yield and volatility are continuous annual decimals.")
        if st.button("CALCULATE PRICE & GREEKS",type="primary",key="op_price"):
            try:
                st.session_state["ulil_option_greeks"] = black_scholes_greeks(spot,strike,maturity,rate,dividend,vol,kind)
            except Exception as exc:
                st.error(f"Pricing failed: {exc}")
        if "ulil_option_greeks" in st.session_state:
            g=st.session_state["ulil_option_greeks"]
            cols=st.columns(4)
            for col,label,key,scale in [(cols[0],"Option price","price",1),(cols[1],"Delta","delta",1),(cols[2],"Gamma","gamma",1),(cols[3],"Vega / 1.00 vol","vega",1)]:
                col.metric(label,f"{g[key]:,.6f}")
            cols=st.columns(2)
            cols[0].metric("Theta / year",f"{g['theta_per_year']:,.6f}")
            cols[1].metric("Rho / 1.00 rate",f"{g['rho']:,.6f}")
            st.json(g)
    with tabs[1]:
        c1,c2,c3=st.columns(3)
        with c1:
            market=st.number_input("Observed option market price",min_value=0.0,value=8.0,step=0.1,key="op_market")
            iv_spot=st.number_input("Underlying spot",min_value=0.01,value=100.0,key="op_iv_s")
        with c2:
            iv_strike=st.number_input("Strike",min_value=0.01,value=100.0,key="op_iv_k")
            iv_t=st.number_input("Maturity (years)",min_value=0.001,value=0.5,key="op_iv_t")
        with c3:
            iv_r=st.number_input("Risk-free rate (%)",value=4.0,key="op_iv_r")/100
            iv_q=st.number_input("Dividend yield (%)",value=1.0,key="op_iv_q")/100
            iv_kind=st.selectbox("Option type",["CALL","PUT"],key="op_iv_kind")
        if st.button("SOLVE IMPLIED VOLATILITY",key="op_solve"):
            try:
                iv=implied_volatility(market,iv_spot,iv_strike,iv_t,iv_r,iv_q,iv_kind)
                st.success(f"Implied volatility: {iv*100:.4f}%")
            except Exception as exc:
                st.error(f"IV solver: {exc}")
    with tabs[2]:
        c1,c2=st.columns(2)
        with c1:
            sc_spot=st.number_input("Spot",min_value=0.01,value=100.0,key="op_sc_s")
            sc_strike=st.number_input("Strike",min_value=0.01,value=100.0,key="op_sc_k")
            sc_t=st.number_input("Maturity (years)",min_value=0.001,value=0.5,key="op_sc_t")
        with c2:
            sc_r=st.number_input("Risk-free rate (%)",value=4.0,key="op_sc_r")/100
            sc_q=st.number_input("Dividend yield (%)",value=1.0,key="op_sc_q")/100
            sc_vol=st.number_input("Volatility (%)",min_value=0.1,value=25.0,key="op_sc_v")/100
            sc_kind=st.selectbox("Option type",["CALL","PUT"],key="op_sc_kind")
        if st.button("BUILD SPOT / VOL / TIME GRID",key="op_scenario"):
            try:
                st.session_state["ulil_option_scenarios"]=option_scenario_grid(sc_spot,sc_strike,sc_t,sc_r,sc_q,sc_vol,sc_kind)
            except Exception as exc:
                st.error(f"Scenario error: {exc}")
        if "ulil_option_scenarios" in st.session_state:
            frame=st.session_state["ulil_option_scenarios"]
            st.dataframe(frame,use_container_width=True,hide_index=True)
            st.download_button("EXPORT SCENARIO CSV",frame.to_csv(index=False).encode(),"ulil_option_scenarios.csv","text/csv")
    with tabs[3]:
        st.download_button("DOWNLOAD POSITION TEMPLATE",SAMPLE_POSITIONS.to_csv(index=False).encode(),"ulil_option_positions_template.csv","text/csv")
        upload=st.file_uploader("Upload option positions CSV",type=["csv"],key="op_portfolio_csv")
        try:
            positions=pd.read_csv(upload) if upload is not None else SAMPLE_POSITIONS.copy()
            detail,total=aggregate_option_portfolio(positions)
            st.subheader("Position-level risk")
            st.dataframe(pd.concat([positions.reset_index(drop=True),detail],axis=1),use_container_width=True,hide_index=True)
            st.subheader("Aggregated portfolio exposures")
            st.json(total)
            st.download_button("EXPORT POSITION GREEKS",pd.concat([positions.reset_index(drop=True),detail],axis=1).to_csv(index=False).encode(),"ulil_option_portfolio_greeks.csv","text/csv")
        except Exception as exc:
            st.error(f"Portfolio validation: {exc}")
    with tabs[4]:
        st.subheader("Market-Calibrated Implied Volatility Surface")
        st.caption("Upload option quotes with one row per option. IV is solved from supplied market prices; no market feed is fabricated.")
        surface_template = pd.DataFrame([
            {"option_type":kind,"strike":strike,"maturity_years":tenor,"market_price":black_scholes_price(100,strike,tenor,0.04,0.01,vol,kind),"spot":100,"risk_free_rate":0.04,"dividend_yield":0.01}
            for tenor,vol in [(0.25,0.22),(0.5,0.24),(1.0,0.26)]
            for strike in [90.0,100.0,110.0]
            for kind in ["CALL","PUT"]
        ])
        st.download_button("DOWNLOAD OPTION CHAIN TEMPLATE",surface_template.to_csv(index=False).encode(),"ulil_option_surface_template.csv","text/csv")
        surface_upload=st.file_uploader("Upload option chain CSV for IV surface",type=["csv"],key="op_surface_csv")
        surface_data=pd.read_csv(surface_upload) if surface_upload is not None else surface_template.copy()
        with st.expander("Review option-chain input",expanded=surface_upload is not None):
            st.dataframe(surface_data,use_container_width=True,hide_index=True)
        if st.button("CALIBRATE IV SURFACE & RUN ARBITRAGE DIAGNOSTICS",type="primary",key="op_surface_run"):
            try:
                calibrated=build_implied_volatility_surface(surface_data)
                diagnostics=diagnose_option_surface(calibrated)
                st.session_state["ulil_option_surface"] = calibrated
                st.session_state["ulil_option_surface_diagnostics"] = diagnostics
            except Exception as exc:
                st.error(f"Surface calibration failed: {exc}")
        if "ulil_option_surface" in st.session_state:
            calibrated=st.session_state["ulil_option_surface"]
            diagnostics=st.session_state["ulil_option_surface_diagnostics"]
            st.dataframe(calibrated,use_container_width=True,hide_index=True)
            call_surface = calibrated[calibrated["option_type"] == "CALL"]
            if not call_surface.empty:
                iv_grid = call_surface.pivot(index="maturity_years", columns="strike", values="implied_volatility").sort_index()
                if len(iv_grid.index) >= 2 and len(iv_grid.columns) >= 2:
                    surface_figure = go.Figure(data=[go.Surface(
                        x=iv_grid.columns.to_numpy(), y=iv_grid.index.to_numpy(),
                        z=iv_grid.to_numpy() * 100, colorbar={"title": "IV (%)"},
                        hovertemplate="Strike: %{x}<br>Tenor: %{y:.3f}y<br>IV: %{z:.2f}%<extra></extra>"
                    )])
                    surface_figure.update_layout(
                        title="3D Implied Volatility Surface — Call Quotes",
                        scene={"xaxis_title": "Strike", "yaxis_title": "Maturity (years)", "zaxis_title": "Implied Volatility (%)"},
                        height=560, margin={"l": 0, "r": 0, "t": 50, "b": 0}
                    )
                    st.plotly_chart(surface_figure, use_container_width=True)
                else:
                    st.info("At least two distinct strikes and maturities are required for the 3D surface. The calibrated table remains available.")
            smile_figure = go.Figure()
            for tenor, group in call_surface.groupby("maturity_years"):
                smile_figure.add_trace(go.Scatter(
                    x=group["strike"], y=group["implied_volatility"] * 100,
                    mode="lines+markers", name=f"{tenor:g}y"
                ))
            if not smile_figure.data:
                put_surface = calibrated[calibrated["option_type"] == "PUT"]
                for tenor, group in put_surface.groupby("maturity_years"):
                    smile_figure.add_trace(go.Scatter(
                        x=group["strike"], y=group["implied_volatility"] * 100,
                        mode="lines+markers", name=f"{tenor:g}y PUT"
                    ))
            smile_figure.update_layout(
                title="Implied Volatility Smile by Expiry", xaxis_title="Strike",
                yaxis_title="Implied Volatility (%)", height=380
            )
            if smile_figure.data:
                st.plotly_chart(smile_figure, use_container_width=True)
            st.metric("Calibrated option contracts",len(calibrated))
            d1,d2=st.columns(2)
            d1.metric("Calendar total-variance check","PASS" if diagnostics["calendar_pass"] else "REVIEW",f"{len(diagnostics['calendar_violations'])} violations")
            d2.metric("Call butterfly convexity check","PASS" if diagnostics["butterfly_pass"] else "REVIEW",f"{len(diagnostics['butterfly_violations'])} violations")
            if not diagnostics["calendar_violations"].empty:
                st.warning("Calendar total-variance diagnostics")
                st.dataframe(diagnostics["calendar_violations"],use_container_width=True,hide_index=True)
            if not diagnostics["butterfly_violations"].empty:
                st.warning("Call butterfly convexity diagnostics")
                st.dataframe(diagnostics["butterfly_violations"],use_container_width=True,hide_index=True)
            st.caption(diagnostics["warning"])
            st.download_button("EXPORT CALIBRATED IV SURFACE",calibrated.to_csv(index=False).encode(),"ulil_calibrated_option_iv_surface.csv","text/csv")
    with tabs[5]:
        st.subheader("Full-Repricing Portfolio Stress")
        st.caption("Reprices each uploaded position under joint spot, volatility, interest-rate and elapsed-time shocks. Position signs and contract multipliers are applied.")
        stress_upload=st.file_uploader("Upload option positions CSV",type=["csv"],key="op_stress_csv")
        stress_positions=pd.read_csv(stress_upload) if stress_upload is not None else SAMPLE_POSITIONS.copy()
        with st.expander("Review stress positions",expanded=stress_upload is not None):
            st.dataframe(stress_positions,use_container_width=True,hide_index=True)
        sc1,sc2,sc3,sc4=st.columns(4)
        with sc1:
            stress_spot=st.text_input("Spot shocks (%)","-20,-10,0,10,20",key="op_stress_spot")
        with sc2:
            stress_vol=st.text_input("Volatility shocks (points)","-10,0,10",key="op_stress_vol")
        with sc3:
            stress_rate=st.text_input("Rate shocks (bps)","-100,0,100",key="op_stress_rate")
        with sc4:
            stress_days=st.text_input("Elapsed days","0,7,30",key="op_stress_days")
        if st.button("RUN PORTFOLIO FULL-REPRICING STRESS",type="primary",key="op_stress_run"):
            try:
                parse=lambda value:[float(x.strip()) for x in value.split(",") if x.strip()]
                detail,summary=aggregate_option_portfolio_stress(
                    stress_positions, [x/100 for x in parse(stress_spot)],
                    [x/100 for x in parse(stress_vol)], parse(stress_rate),
                    [int(x) for x in parse(stress_days)]
                )
                st.session_state["ulil_option_portfolio_stress_detail"]=detail
                st.session_state["ulil_option_portfolio_stress_summary"]=summary
            except Exception as exc:
                st.error(f"Portfolio stress failed: {exc}")
        if "ulil_option_portfolio_stress_summary" in st.session_state:
            summary=st.session_state["ulil_option_portfolio_stress_summary"]
            detail=st.session_state["ulil_option_portfolio_stress_detail"]
            st.dataframe(summary,use_container_width=True,hide_index=True)
            st.metric("Stress scenarios",len(summary))
            st.download_button("EXPORT PORTFOLIO STRESS SUMMARY",summary.to_csv(index=False).encode(),"ulil_option_portfolio_stress_summary.csv","text/csv")
            st.download_button("EXPORT POSITION-LEVEL STRESS",detail.to_csv(index=False).encode(),"ulil_option_portfolio_stress_detail.csv","text/csv")

    st.caption("Model scope: European options only, continuous dividend yield, flat continuously compounded risk-free rate and constant volatility. No American early exercise, discrete dividends, stochastic/local volatility, volatility-surface arbitrage checks, market-data calibration, exercise/assignment, clearing, margin, broker connectivity or trade execution. Greeks are analytic model sensitivities; vega and rho are per 1.00 decimal change, not per percentage point. Research and scenario analysis only.")
