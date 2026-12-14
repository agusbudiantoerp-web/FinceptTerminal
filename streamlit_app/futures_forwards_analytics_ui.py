from __future__ import annotations

import pandas as pd
import streamlit as st

from futures_forwards_analytics import (fair_futures_price,futures_basis_metrics,
    futures_position_pnl,margin_status,calendar_spread_metrics,
    futures_portfolio_risk,futures_scenario_grid,summarize_futures_term_structure)

SAMPLE_POSITIONS=pd.DataFrame([
 {"contract":"IDX_NEAR","side":"LONG","quantity":2,"multiplier":100000,"entry_price":7200,"mark_price":7250},
 {"contract":"GOLD_FUT","side":"SHORT","quantity":1,"multiplier":100,"entry_price":2350,"mark_price":2325},
])


def futures_forwards_analytics_page():
    st.title("INSTITUTIONAL FUTURES, FORWARDS & COMMODITY DERIVATIVES")
    st.caption("Cost-of-carry fair value, basis/contango diagnostics, calendar spreads, futures P&L, margin monitoring and portfolio scenario analysis.")
    tabs=st.tabs(["FAIR VALUE & BASIS","POSITION & MARGIN","CALENDAR SPREAD","TERM STRUCTURE","PORTFOLIO RISK"])
    with tabs[0]:
        c1,c2,c3=st.columns(3)
        with c1:
            spot=st.number_input("Spot price",min_value=0.01,value=100.0,key="ff_spot")
            market=st.number_input("Observed futures price",min_value=0.01,value=103.0,key="ff_market")
        with c2:
            rate=st.number_input("Risk-free rate (%)",value=4.0,key="ff_rate")/100
            maturity=st.number_input("Maturity (years)",min_value=0.0,value=0.5,key="ff_maturity")
        with c3:
            storage=st.number_input("Storage / carry cost (% p.a.)",min_value=0.0,value=0.0,key="ff_storage")/100
            convenience=st.number_input("Convenience yield (% p.a.)",value=0.0,key="ff_conv")/100
            income=st.number_input("Income / dividend yield (% p.a.)",value=0.0,key="ff_income")/100
        if st.button("CALCULATE FAIR VALUE & BASIS",type="primary",key="ff_basis"):
            try:
                fair=fair_futures_price(spot,rate,maturity,storage,convenience,income)
                metrics=futures_basis_metrics(spot,market,fair)
                st.session_state["ulil_futures_basis"]=(fair,metrics)
            except Exception as exc: st.error(f"Calculation failed: {exc}")
        if "ulil_futures_basis" in st.session_state:
            fair,metrics=st.session_state["ulil_futures_basis"]
            cols=st.columns(4)
            cols[0].metric("Fair futures value",f"{fair:,.4f}")
            cols[1].metric("Market basis",f"{metrics['basis']:,.4f}")
            cols[2].metric("Fair value premium / discount",f"{metrics['premium_discount_pct_fair']:+.3f}%")
            cols[3].metric("Market state",metrics["market_state"])
            st.json(metrics)
    with tabs[1]:
        c1,c2,c3=st.columns(3)
        with c1:
            entry=st.number_input("Entry price",min_value=0.01,value=100.0,key="ff_entry")
            mark=st.number_input("Current mark",min_value=0.0,value=102.0,key="ff_mark")
            side=st.selectbox("Position side",["LONG","SHORT"],key="ff_side")
        with c2:
            qty=st.number_input("Contracts",min_value=0.01,value=5.0,key="ff_qty")
            mult=st.number_input("Contract multiplier",min_value=0.01,value=100.0,key="ff_mult")
            collateral=st.number_input("Collateral balance",min_value=0.0,value=10000.0,key="ff_collateral")
        with c3:
            initial=st.number_input("Initial margin / contract",min_value=0.0,value=1500.0,key="ff_initial")
            maintenance=st.number_input("Maintenance margin / contract",min_value=0.0,value=1200.0,key="ff_maintenance")
        if st.button("RUN POSITION & MARGIN CHECK",key="ff_margin"):
            try:
                pnl=futures_position_pnl(entry,mark,qty,mult,side)
                margin=margin_status(entry,mark,qty,mult,side,initial,maintenance,collateral)
                st.session_state["ulil_futures_margin"]=(pnl,margin)
            except Exception as exc: st.error(f"Margin check failed: {exc}")
        if "ulil_futures_margin" in st.session_state:
            pnl,margin=st.session_state["ulil_futures_margin"]
            st.metric("Unrealized P&L",f"{pnl['unrealized_pnl']:,.2f}")
            st.metric("Margin status",margin["status"])
            st.json(margin)
            scenarios=futures_scenario_grid(entry,mark,qty,mult,side)
            st.dataframe(scenarios,use_container_width=True,hide_index=True)
            st.download_button("EXPORT SCENARIOS",scenarios.to_csv(index=False).encode(),"ulil_futures_scenarios.csv","text/csv")
    with tabs[2]:
        c1,c2=st.columns(2)
        with c1:
            near=st.number_input("Near contract price",min_value=0.01,value=100.0,key="ff_near")
            near_t=st.number_input("Near maturity (years)",min_value=0.0,value=0.25,key="ff_near_t")
        with c2:
            far=st.number_input("Far contract price",min_value=0.01,value=103.0,key="ff_far")
            far_t=st.number_input("Far maturity (years)",min_value=0.001,value=0.5,key="ff_far_t")
        if st.button("CALCULATE CALENDAR SPREAD",key="ff_calendar"):
            try: st.json(calendar_spread_metrics(near,far,near_t,far_t))
            except Exception as exc: st.error(f"Spread calculation failed: {exc}")

    with tabs[3]:
        st.caption("Observed futures curve diagnostics. Missing tenors are not interpolated; implied carry is a log-price slope between adjacent supplied contracts.")
        template = pd.DataFrame([
            {"contract": "NEAR", "maturity_years": 0.25, "futures_price": 101.0},
            {"contract": "MID", "maturity_years": 0.50, "futures_price": 103.0},
            {"contract": "FAR", "maturity_years": 1.00, "futures_price": 106.5},
        ])
        st.download_button("DOWNLOAD CURVE TEMPLATE", template.to_csv(index=False).encode(),
                           "ulil_futures_curve_template.csv", "text/csv")
        curve_upload = st.file_uploader("Upload observed futures curve CSV", type=["csv"], key="ff_curve")
        try:
            curve_input = pd.read_csv(curve_upload) if curve_upload is not None else template
            curve, curve_summary = summarize_futures_term_structure(curve_input)
            metric_cols = st.columns(4)
            metric_cols[0].metric("Curve state", curve_summary["curve_state"])
            metric_cols[1].metric("Front-to-back spread", f"{curve_summary['front_to_back_spread']:+,.4f}")
            metric_cols[2].metric("Front-to-back %", f"{curve_summary['front_to_back_spread_pct']:+.3f}%")
            metric_cols[3].metric("Average implied carry", f"{curve_summary['average_implied_annualized_carry_pct']:+.3f}%")
            st.line_chart(curve.set_index("maturity_years")[["futures_price"]])
            st.dataframe(curve, use_container_width=True, hide_index=True)
            st.download_button("EXPORT TERM STRUCTURE", curve.to_csv(index=False).encode(),
                               "ulil_futures_term_structure.csv", "text/csv")
        except Exception as exc:
            st.error(f"Futures curve validation: {exc}")

    with tabs[4]:
        st.download_button("DOWNLOAD POSITIONS TEMPLATE",SAMPLE_POSITIONS.to_csv(index=False).encode(),"ulil_futures_positions_template.csv","text/csv")
        upload=st.file_uploader("Upload futures positions CSV",type=["csv"],key="ff_positions")
        try:
            positions=pd.read_csv(upload) if upload is not None else SAMPLE_POSITIONS.copy()
            detail,summary=futures_portfolio_risk(positions)
            st.dataframe(pd.concat([positions.reset_index(drop=True),detail.drop(columns=["contract","side","quantity"])],axis=1),use_container_width=True,hide_index=True)
            st.subheader("Portfolio exposure summary")
            st.json(summary)
            st.download_button("EXPORT PORTFOLIO RISK",detail.to_csv(index=False).encode(),"ulil_futures_portfolio_risk.csv","text/csv")
        except Exception as exc: st.error(f"Portfolio validation: {exc}")
    st.caption("Model limitations: deterministic continuous cost-of-carry model with constant rates/yields; simplified margin ledger assumes supplied collateral balance and does not model daily settlement cash timing, exchange SPAN/portfolio offsets, variation-margin funding, delivery options, quality/location basis, calendar conventions, FX conversion, clearinghouse rules or broker execution. Not a live quote or execution system.")
