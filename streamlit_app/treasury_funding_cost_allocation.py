from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

FACILITY_FIELDS = ["Facility ID", "Entity", "Lender", "Currency", "Principal", "Annual Rate (%)",
                   "Undrawn Commitment", "Commitment Fee Rate (%)", "Annual Recurring Fees",
                   "Upfront Fees", "Amortization Months", "Effective From", "Maturity Date", "Status"]
ALLOCATION_FIELDS = ["Allocation ID", "Facility ID", "Cost Center", "Allocation (%)"]


def calculate_funding_cost_allocation(facilities: pd.DataFrame, allocations: pd.DataFrame,
                                      as_of=None) -> dict:
    """Allocate annualized facility funding costs to cost centers without cross-currency netting."""
    for frame, fields, label in [(facilities, FACILITY_FIELDS, "Facilities"),
                                 (allocations, ALLOCATION_FIELDS, "Allocations")]:
        if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
            raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
        missing = [x for x in fields if x not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing required fields: " + ", ".join(missing))
    f, a = facilities[FACILITY_FIELDS].copy(), allocations[ALLOCATION_FIELDS].copy()
    for col in ["Facility ID", "Entity", "Lender", "Currency", "Status"]:
        f[col] = f[col].astype(str).str.strip()
        if f[col].eq("").any():
            raise ValueError(f"Facilities: {col} cannot be blank.")
    f["Facility ID"] = f["Facility ID"].str.upper()
    f["Entity"] = f["Entity"].str.upper()
    f["Currency"] = f["Currency"].str.upper()
    f["Status"] = f["Status"].str.upper()
    if f["Facility ID"].duplicated().any():
        raise ValueError("Facility IDs must be unique.")
    if not f["Status"].isin({"ACTIVE", "INACTIVE", "MATURED", "CLOSED"}).all():
        raise ValueError("Facility Status must be ACTIVE, INACTIVE, MATURED or CLOSED.")
    numeric = ["Principal", "Annual Rate (%)", "Undrawn Commitment", "Commitment Fee Rate (%)",
               "Annual Recurring Fees", "Upfront Fees", "Amortization Months"]
    for col in numeric:
        f[col] = pd.to_numeric(f[col], errors="coerce")
        if f[col].isna().any() or not np.isfinite(f[col].to_numpy(float)).all():
            raise ValueError(f"{col} must contain finite numeric values.")
    nonnegative = ["Principal", "Annual Rate (%)", "Undrawn Commitment", "Commitment Fee Rate (%)",
                   "Annual Recurring Fees", "Upfront Fees", "Amortization Months"]
    if (f[nonnegative] < 0).any().any():
        raise ValueError("Funding amounts, rates and amortization months cannot be negative.")
    if (f["Amortization Months"] % 1 != 0).any():
        raise ValueError("Amortization Months must be a whole number.")
    if (f["Upfront Fees"] > 0).any() and (f["Amortization Months"] <= 0).any():
        bad = f.loc[(f["Upfront Fees"] > 0) & (f["Amortization Months"] <= 0), "Facility ID"]
        if not bad.empty:
            raise ValueError("Facilities with upfront fees require positive amortization months.")
    f["Effective From"] = pd.to_datetime(f["Effective From"], errors="coerce")
    f["Maturity Date"] = pd.to_datetime(f["Maturity Date"], errors="coerce")
    if f[["Effective From", "Maturity Date"]].isna().any().any():
        raise ValueError("Facility effective and maturity dates must be valid.")
    if (f["Maturity Date"] < f["Effective From"]).any():
        raise ValueError("Maturity Date cannot precede Effective From.")
    if as_of is None:
        as_of = pd.Timestamp.now(tz="UTC").tz_localize(None)
    as_of = pd.Timestamp(as_of)
    if as_of.tzinfo is not None:
        as_of = as_of.tz_convert(None)
    if (f["Effective From"] > as_of).any():
        raise ValueError("Future-effective facilities cannot be included in current funding cost.")
    for col in ["Allocation ID", "Facility ID", "Cost Center"]:
        a[col] = a[col].astype(str).str.strip()
        if a[col].eq("").any():
            raise ValueError(f"Allocations: {col} cannot be blank.")
    a["Allocation ID"] = a["Allocation ID"].str.upper()
    a["Facility ID"] = a["Facility ID"].str.upper()
    if a["Allocation ID"].duplicated().any():
        raise ValueError("Allocation IDs must be unique.")
    if not a["Facility ID"].isin(f["Facility ID"]).all():
        raise ValueError("Allocation references an unknown facility.")
    a["Allocation (%)"] = pd.to_numeric(a["Allocation (%)"], errors="coerce")
    if a["Allocation (%)"].isna().any() or not np.isfinite(a["Allocation (%)"].to_numpy(float)).all():
        raise ValueError("Allocation percentages must be finite numeric values.")
    if ((a["Allocation (%)"] < 0) | (a["Allocation (%)"] > 100)).any():
        raise ValueError("Allocation percentages must be between 0 and 100.")
    pct = a.groupby("Facility ID")["Allocation (%)"].sum()
    if not f["Facility ID"].isin(pct.index).all():
        raise ValueError("Every facility must have at least one cost-center allocation.")
    if not np.allclose(pct.reindex(f["Facility ID"]).to_numpy(float), 100.0, atol=0.01):
        raise ValueError("Allocation percentages must total 100% for each facility.")
    f["Interest Cost / Year"] = f["Principal"] * f["Annual Rate (%)"] / 100.0
    f["Commitment Fee / Year"] = f["Undrawn Commitment"] * f["Commitment Fee Rate (%)"] / 100.0
    f["Upfront Fee Amortization / Year"] = np.where(
        f["Amortization Months"] > 0, f["Upfront Fees"] * 12.0 / f["Amortization Months"], 0.0)
    f["Annual Funding Cost"] = (f["Interest Cost / Year"] + f["Commitment Fee / Year"] +
                               f["Annual Recurring Fees"] + f["Upfront Fee Amortization / Year"])
    f["Annual Cost of Funds (bps)"] = np.where(
        f["Principal"] > 0, f["Annual Funding Cost"] / f["Principal"] * 10000.0, np.nan)
    f["Costing Status"] = np.where(f["Status"].eq("ACTIVE"), "INCLUDED", "NON-ACTIVE FACILITY")
    detail = a.merge(f, on="Facility ID", how="left", validate="many_to_one")
    detail["Allocated Principal"] = detail["Principal"] * detail["Allocation (%)"] / 100.0
    for col in ["Interest Cost / Year", "Commitment Fee / Year", "Upfront Fee Amortization / Year",
                "Annual Recurring Fees", "Annual Funding Cost"]:
        detail["Allocated " + col] = detail[col] * detail["Allocation (%)"] / 100.0
    detail["Allocated Cost of Funds (bps)"] = np.where(
        detail["Allocated Principal"] > 0,
        detail["Allocated Annual Funding Cost"] / detail["Allocated Principal"] * 10000.0, np.nan)
    detail.loc[detail["Costing Status"] != "INCLUDED", "Allocated Annual Funding Cost"] = 0.0
    detail.loc[detail["Costing Status"] != "INCLUDED", "Allocated Principal"] = 0.0
    summary = detail.groupby(["Entity", "Currency", "Cost Center"], as_index=False).agg(**{
        "Facilities": ("Facility ID", "nunique"),
        "Allocated Principal": ("Allocated Principal", "sum"),
        "Annual Funding Cost": ("Allocated Annual Funding Cost", "sum"),
        "Allocation Rows": ("Allocation ID", "count"),
    })
    summary["Cost of Funds (bps)"] = np.where(
        summary["Allocated Principal"] > 0,
        summary["Annual Funding Cost"] / summary["Allocated Principal"] * 10000.0, np.nan)
    exceptions = detail.loc[detail["Costing Status"] != "INCLUDED"].copy()
    return {"facilities": f, "allocations": detail, "summary": summary,
            "exceptions": exceptions, "as_of": as_of}


def funding_cost_allocation_page():
    st.title("Treasury Funding Cost Attribution & Liquidity Cost Allocation")
    st.caption("Annualized debt interest, commitment fees, recurring fees and amortized upfront fees allocated to cost centers. Currency silos are preserved; no FX translation or accounting posting.")
    with st.expander("Download CSV templates"):
        st.download_button("Facility template", pd.DataFrame(columns=FACILITY_FIELDS).to_csv(index=False),
                           "funding_facilities_template.csv")
        st.download_button("Cost-center allocation template", pd.DataFrame(columns=ALLOCATION_FIELDS).to_csv(index=False),
                           "funding_allocations_template.csv")
    left, right = st.columns(2)
    with left:
        ff = st.file_uploader("Funding facility register CSV", type="csv", key="fund_cost_facilities")
    with right:
        af = st.file_uploader("Cost-center allocation CSV", type="csv", key="fund_cost_allocations")
    if not ff or not af:
        st.info("Upload the facility register and allocation rules to calculate funding cost attribution.")
        return
    try:
        result = calculate_funding_cost_allocation(pd.read_csv(ff), pd.read_csv(af))
    except Exception as exc:
        st.error(str(exc))
        return
    s = result["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Facilities", len(result["facilities"]))
    c2.metric("Cost centers", s["Cost Center"].nunique())
    c3.metric("Annual funding cost", f"{s['Annual Funding Cost'].sum():,.2f}")
    c4.metric("Allocation exceptions", len(result["exceptions"]))
    st.subheader("Funding cost by entity, currency and cost center")
    st.dataframe(s, use_container_width=True, hide_index=True)
    st.subheader("Facility-level funding cost build-up")
    st.dataframe(result["facilities"], use_container_width=True, hide_index=True)
    st.subheader("Allocated cost detail")
    st.dataframe(result["allocations"], use_container_width=True, hide_index=True)
    if not result["exceptions"].empty:
        st.warning("Non-active facilities are excluded from allocated cost totals.")
        st.dataframe(result["exceptions"], use_container_width=True, hide_index=True)
    st.download_button("Export allocated funding cost CSV", result["allocations"].to_csv(index=False),
                       "funding_cost_allocations.csv")
    st.download_button("Export cost-center summary CSV", s.to_csv(index=False),
                       "funding_cost_center_summary.csv")
