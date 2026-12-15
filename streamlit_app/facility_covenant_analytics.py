from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

FACILITY_FIELDS = ["Facility ID", "Entity", "Currency", "Lender", "Facility Limit", "Drawn Amount", "Maturity Date", "Status"]
COVENANT_FIELDS = ["Covenant ID", "Facility ID", "Metric", "Operator", "Threshold", "Unit", "Effective From", "Effective To"]
OBSERVATION_FIELDS = ["Observation ID", "Facility ID", "Covenant ID", "Observation Date", "Metric Value", "Evidence Reference"]


def _require(frame: pd.DataFrame, fields: list[str], label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label} data is required.")
    if frame.columns.duplicated().any():
        raise ValueError(f"{label} contains duplicate column names.")
    missing = [x for x in fields if x not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {', '.join(missing)}")
    out = frame[fields].copy()
    for col in fields:
        if col != "Effective To" and out[col].isna().any():
            raise ValueError(f"{label}: {col} cannot be blank.")
        if col != "Effective To" and out[col].dtype == object and out[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"{label}: {col} cannot be blank.")
    return out


def analyze_facility_covenants(facilities: pd.DataFrame, covenants: pd.DataFrame,
                               observations: pd.DataFrame, as_of: date | None = None) -> dict[str, pd.DataFrame]:
    f = _require(facilities, FACILITY_FIELDS, "Facilities")
    c = _require(covenants, COVENANT_FIELDS, "Covenants")
    o = _require(observations, OBSERVATION_FIELDS, "Observations")
    for frame, key, label in [(f, "Facility ID", "facility"), (c, "Covenant ID", "covenant"), (o, "Observation ID", "observation")]:
        if frame[key].astype(str).duplicated().any():
            raise ValueError(f"Duplicate {label} ID.")
    if c["Facility ID"].astype(str).isin(f["Facility ID"].astype(str)).eq(False).any():
        raise ValueError("Covenant references an unknown facility.")
    if o["Facility ID"].astype(str).isin(f["Facility ID"].astype(str)).eq(False).any():
        raise ValueError("Observation references an unknown facility.")
    covenant_map = c.set_index(c["Covenant ID"].astype(str))["Facility ID"].astype(str).to_dict()
    if o.apply(lambda r: covenant_map.get(str(r["Covenant ID"])) != str(r["Facility ID"]), axis=1).any():
        raise ValueError("Observation facility and covenant references do not match.")
    for col in ["Facility Limit", "Drawn Amount"]:
        f[col] = pd.to_numeric(f[col], errors="raise")
        if (~np.isfinite(f[col])).any() or (f[col] < 0).any():
            raise ValueError(f"{col} must be finite and non-negative.")
    if (f["Facility Limit"] <= 0).any() or (f["Drawn Amount"] > f["Facility Limit"]).any():
        raise ValueError("Facility limit must be positive and drawn amount cannot exceed limit.")
    f["Maturity Date"] = pd.to_datetime(f["Maturity Date"], errors="raise").dt.date
    f["Utilization %"] = f["Drawn Amount"] / f["Facility Limit"] * 100
    f["Undrawn Amount"] = f["Facility Limit"] - f["Drawn Amount"]
    f["Maturity Status"] = np.where(f["Maturity Date"] < (as_of or date.today()), "MATURED", "NOT MATURED")
    if not f["Status"].astype(str).str.upper().isin(["ACTIVE", "INACTIVE", "CANCELLED", "EXPIRED"]).all():
        raise ValueError("Facility Status must be ACTIVE, INACTIVE, CANCELLED or EXPIRED.")
    c["Threshold"] = pd.to_numeric(c["Threshold"], errors="raise")
    if (~np.isfinite(c["Threshold"])).any():
        raise ValueError("Covenant thresholds must be finite.")
    if not c["Operator"].isin([">=", "<=", ">", "<"]).all():
        raise ValueError("Covenant Operator must be >=, <=, > or <.")
    c["Effective From"] = pd.to_datetime(c["Effective From"], errors="raise").dt.date
    c["Effective To"] = pd.to_datetime(c["Effective To"], errors="coerce").dt.date
    if (c["Effective To"].notna() & (c["Effective To"] < c["Effective From"])).any():
        raise ValueError("Covenant Effective To cannot precede Effective From.")
    o["Observation Date"] = pd.to_datetime(o["Observation Date"], errors="raise").dt.date
    o["Metric Value"] = pd.to_numeric(o["Metric Value"], errors="raise")
    if (~np.isfinite(o["Metric Value"])).any():
        raise ValueError("Observation values must be finite.")
    # Utilization is calculated from facility records; other metrics must be explicitly observed.
    utilization = f.set_index(f["Facility ID"].astype(str))["Utilization %"].to_dict()
    o.loc[o["Covenant ID"].astype(str).map(c.set_index(c["Covenant ID"].astype(str))["Metric"]).eq("UTILIZATION_PCT"), "Metric Value"] = o.loc[
        o["Covenant ID"].astype(str).map(c.set_index(c["Covenant ID"].astype(str))["Metric"]).eq("UTILIZATION_PCT"), "Facility ID"
    ].astype(str).map(utilization)
    merged = o.merge(c, on=["Covenant ID", "Facility ID"], how="left", validate="many_to_one")
    cutoff = as_of or date.today()
    merged["In Effect"] = (merged["Observation Date"] >= merged["Effective From"]) & (
        merged["Effective To"].isna() | (merged["Observation Date"] <= merged["Effective To"]))
    merged["Applicable"] = merged["In Effect"] & (merged["Observation Date"] <= cutoff)
    def breach(row):
        v, t, op = row["Metric Value"], row["Threshold"], row["Operator"]
        return {">=": v < t, "<=": v > t, ">": v <= t, "<": v >= t}[op]
    merged["Breach"] = merged.apply(lambda r: bool(breach(r)) if r["Applicable"] else False, axis=1)
    merged["Headroom"] = np.where(merged["Operator"].isin([">=", ">"]),
                                  merged["Metric Value"] - merged["Threshold"],
                                  merged["Threshold"] - merged["Metric Value"])
    merged["Result"] = np.select([~merged["Applicable"], merged["Breach"]], ["OUT OF SCOPE", "BREACH"], default="COMPLIANT")
    merged = merged.merge(f[["Facility ID", "Entity", "Currency", "Lender", "Utilization %", "Undrawn Amount", "Maturity Date", "Maturity Status"]],
                          on="Facility ID", how="left", validate="many_to_one")
    summary = f.groupby(["Entity", "Currency"], as_index=False).agg(**{
        "Facilities": ("Facility ID", "nunique"),
        "Total Limit": ("Facility Limit", "sum"),
        "Drawn": ("Drawn Amount", "sum"),
        "Undrawn": ("Undrawn Amount", "sum"),
    })
    summary["Utilization %"] = np.where(summary["Total Limit"] > 0, summary["Drawn"] / summary["Total Limit"] * 100, np.nan)
    return {"facilities": f, "covenants": c, "observations": merged, "summary": summary}


def facility_covenant_page():
    st.title("Facility Utilization & Covenant Compliance")
    st.caption("Upload-based facility register, utilization and dated covenant observations. Monitoring only; no lender connectivity or legal covenant interpretation.")
    with st.expander("Download CSV templates", expanded=False):
        st.download_button("Facilities template", pd.DataFrame(columns=FACILITY_FIELDS).to_csv(index=False), "facilities_template.csv")
        st.download_button("Covenants template", pd.DataFrame(columns=COVENANT_FIELDS).to_csv(index=False), "covenants_template.csv")
        st.download_button("Observations template", pd.DataFrame(columns=OBSERVATION_FIELDS).to_csv(index=False), "covenant_observations_template.csv")
    a, b, c = st.columns(3)
    fu = a.file_uploader("Facility register CSV", type="csv", key="facility_covenant_facilities")
    cu = b.file_uploader("Covenant register CSV", type="csv", key="facility_covenant_covenants")
    ou = c.file_uploader("Covenant observations CSV", type="csv", key="facility_covenant_observations")
    if not all([fu, cu, ou]):
        st.info("Upload all three CSV files to run facility and covenant monitoring.")
        return
    try:
        result = analyze_facility_covenants(pd.read_csv(fu), pd.read_csv(cu), pd.read_csv(ou))
    except Exception as exc:
        st.error(f"Validation failed: {exc}")
        return
    f, obs = result["facilities"], result["observations"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Facilities", len(f))
    m2.metric("Total Facility Limit", f"{f['Facility Limit'].sum():,.2f}")
    m3.metric("Total Undrawn", f"{f['Undrawn Amount'].sum():,.2f}")
    m4.metric("Covenant Breaches", int(obs["Breach"].sum()))
    t1, t2, t3, t4 = st.tabs(["Facility Register", "Covenant Monitoring", "Entity / Currency", "Exports"])
    with t1: st.dataframe(f, use_container_width=True, hide_index=True)
    with t2: st.dataframe(obs, use_container_width=True, hide_index=True)
    with t3: st.dataframe(result["summary"], use_container_width=True, hide_index=True)
    with t4:
        for key, frame in result.items():
            st.download_button(f"Download {key}", frame.to_csv(index=False), f"{key}.csv", key=f"facility_covenant_{key}")
