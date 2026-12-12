from __future__ import annotations

import pandas as pd
import streamlit as st

from interest_rate_swap_analytics import price_vanilla_swap, swap_curve_scenarios


CURVE_SAMPLE = pd.DataFrame({
    "tenor_years":[0.25,0.5,1,2,3,5,7,10,15,20,30],
    "zero_rate":[0.04,0.041,0.042,0.043,0.044,0.045,0.046,0.047,0.048,0.0485,0.049],
})


def interest_rate_swap_analytics_page():
    st.title("INSTITUTIONAL INTEREST RATE SWAP ANALYTICS")
    st.caption("Single-curve vanilla fixed-for-floating swap valuation, par swap rate, payer/receiver NPV, parallel-curve DV01 and rate-shock scenarios.")
    st.download_button("DOWNLOAD ZERO CURVE TEMPLATE", CURVE_SAMPLE.to_csv(index=False).encode(),
                       "ulil_swap_zero_curve_template.csv", "text/csv")
    curve_file = st.file_uploader("Discount curve CSV (tenor_years, zero_rate decimal, continuously compounded)",
                                  type=["csv"], key="ulil_swap_curve")
    try:
        curve = pd.read_csv(curve_file) if curve_file is not None else CURVE_SAMPLE.copy()
    except Exception as exc:
        st.error(f"Curve CSV read error: {exc}")
        return
    st.dataframe(curve, use_container_width=True, hide_index=True)
    c1,c2,c3 = st.columns(3)
    with c1:
        valuation = st.date_input("Valuation date", value=pd.Timestamp.today().date(), key="ulil_swap_valuation")
        effective = st.date_input("Effective date", value=pd.Timestamp.today().date(), key="ulil_swap_effective")
    with c2:
        maturity = st.date_input("Maturity date", value=(pd.Timestamp.today()+pd.DateOffset(years=5)).date(), key="ulil_swap_maturity")
        notional = st.number_input("Notional (base currency)", min_value=1.0, value=10000000.0, step=1000000.0)
    with c3:
        fixed_rate = st.number_input("Contract fixed rate (%)", min_value=0.0, max_value=100.0, value=4.5, step=0.05)/100
        frequency = st.selectbox("Payment frequency", [1,2,4,12], index=1)
        direction = st.selectbox("Position", ["PAY_FIXED","RECEIVE_FIXED"])
    if st.button("PRICE INTEREST RATE SWAP", type="primary", use_container_width=True):
        try:
            schedule, metrics = price_vanilla_swap(curve, valuation, effective, maturity,
                                                   notional, fixed_rate, frequency, direction)
            scenarios = swap_curve_scenarios(curve, valuation, effective, maturity, notional,
                                              fixed_rate, frequency, direction)
            st.session_state["ulil_swap_result"] = (schedule, metrics, scenarios)
            st.success("Vanilla interest rate swap valuation completed.")
        except Exception as exc:
            st.error(f"Valuation failed: {type(exc).__name__}: {exc}")
    if "ulil_swap_result" in st.session_state:
        schedule, metrics, scenarios = st.session_state["ulil_swap_result"]
        cols=st.columns(4)
        cols[0].metric("Par swap rate", f"{metrics['par_swap_rate']*100:.4f}%")
        cols[1].metric("Swap NPV", f"{metrics['npv']:,.2f}")
        cols[2].metric("Parallel DV01", f"{metrics['parallel_curve_dv01']:,.2f}")
        cols[3].metric("Annuity", f"{metrics['annuity']:,.4f}")
        st.write(metrics)
        st.subheader("Fixed-leg payment schedule")
        st.dataframe(schedule, use_container_width=True, hide_index=True)
        st.subheader("Parallel curve shock scenarios")
        st.dataframe(scenarios, use_container_width=True, hide_index=True)
        st.download_button("EXPORT SWAP PAYMENT SCHEDULE", schedule.to_csv(index=False).encode(),
                           "ulil_swap_payment_schedule.csv", "text/csv")
        st.download_button("EXPORT SWAP SCENARIOS", scenarios.to_csv(index=False).encode(),
                           "ulil_swap_curve_scenarios.csv", "text/csv")
    st.caption("Limitations: single discount/projection curve; floating leg valued using a simple telescoping approximation; no multi-curve collateral discounting, reset schedules, fixing history, payment lags, business-day calendars, day-count conventions, stubs, compounding, CSA, collateral, clearing, credit valuation adjustment, trade execution or market quotes. Not a production dealer valuation.")
