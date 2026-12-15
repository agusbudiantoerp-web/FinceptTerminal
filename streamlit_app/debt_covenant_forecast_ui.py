from __future__ import annotations

import pandas as pd
import streamlit as st

from debt_covenant_forecast import FACILITY_FIELDS, COVENANT_FIELDS, FORECAST_FIELDS, forecast_covenant_headroom


def debt_covenant_forecast_page():
    st.title("Debt Covenant Headroom & Forecast Stress")
    st.caption("Scenario-based covenant monitoring from user-supplied forecast metrics. Forecasts are analytical estimates, not lender-certified covenant calculations or legal interpretations.")
    with st.expander("Download CSV templates"):
        for label, fields, filename in [
            ("Facilities", FACILITY_FIELDS, "debt_facilities_template.csv"),
            ("Covenants", COVENANT_FIELDS, "debt_covenants_template.csv"),
            ("Forecast observations", FORECAST_FIELDS, "covenant_forecasts_template.csv"),
        ]:
            st.download_button(f"{label} template", pd.DataFrame(columns=fields).to_csv(index=False), filename, key=f"debt_cov_template_{filename}")
    a, b, c = st.columns(3)
    fu = a.file_uploader("Facility register", type="csv", key="debt_cov_facilities")
    cu = b.file_uploader("Covenant definitions", type="csv", key="debt_cov_covenants")
    pu = c.file_uploader("Scenario forecast observations", type="csv", key="debt_cov_forecasts")
    if not all([fu, cu, pu]):
        st.info("Upload all three CSV files to calculate forecast covenant headroom.")
        return
    try:
        result = forecast_covenant_headroom(pd.read_csv(fu), pd.read_csv(cu), pd.read_csv(pu))
    except Exception as exc:
        st.error(f"Validation failed: {exc}")
        return
    data = result["forecast"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Forecast observations", len(data))
    m2.metric("Scenarios", data["Scenario"].nunique())
    m3.metric("Covenant breaches", int(data["Breach"].sum()))
    m4.metric("Lowest headroom", f"{data['Headroom'].min():,.3f}")
    tabs = st.tabs(["Forecast monitor", "Scenario summary", "Worst-case headroom", "Exports"])
    with tabs[0]:
        st.dataframe(data, use_container_width=True, hide_index=True)
    with tabs[1]:
        st.dataframe(result["scenario_summary"], use_container_width=True, hide_index=True)
    with tabs[2]:
        st.dataframe(result["worst_case"], use_container_width=True, hide_index=True)
    with tabs[3]:
        for key, frame in result.items():
            st.download_button(f"Download {key}", frame.to_csv(index=False), f"debt_covenant_{key}.csv", key=f"debt_cov_export_{key}")
