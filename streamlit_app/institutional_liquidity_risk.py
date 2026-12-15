from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

CASHFLOW_FIELDS = ["Entity", "Currency", "Cash Flow ID", "Due Date", "Direction", "Amount"]
FUNDING_FIELDS = ["Entity", "Currency", "Funding Source", "Funding Amount", "Runoff Rate (%)", "Available Liquidity (%)"]
BUCKETS = ["OVERDUE", "SAME DAY", "1-7D", "8-30D", "31-90D", "91-180D", "181-365D", ">365D"]


def _validate(frame: pd.DataFrame, required: list[str], label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
        raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} requires: {', '.join(missing)}")
    d = frame[required].copy()
    for c in [x for x in required if x not in {"Due Date", "Amount", "Funding Amount", "Runoff Rate (%)", "Available Liquidity (%)"}]:
        d[c] = d[c].astype(str).str.strip()
        if d[c].eq("").any():
            raise ValueError(f"{label}: {c} cannot be blank.")
    return d


def analyze_institutional_liquidity_risk(cashflows: pd.DataFrame, funding: pd.DataFrame,
                                         as_of: str | pd.Timestamp,
                                         stress_scenarios: dict[str, float] | None = None) -> dict:
    """Currency-separated contractual cash gap, funding concentration and runoff stress diagnostics."""
    cf = _validate(cashflows, CASHFLOW_FIELDS, "Cash flows")
    fd = _validate(funding, FUNDING_FIELDS, "Funding")
    date = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(date):
        raise ValueError("As-of date must be valid.")
    date = date.normalize()
    cf["Due Date"] = pd.to_datetime(cf["Due Date"], errors="coerce").dt.normalize()
    cf["Amount"] = pd.to_numeric(cf["Amount"], errors="coerce")
    if cf[["Due Date", "Amount"]].isna().any().any() or not np.isfinite(cf["Amount"].to_numpy(dtype=float)).all():
        raise ValueError("Cash flow dates and amounts must be valid and finite.")
    if (cf["Amount"] < 0).any():
        raise ValueError("Cash flow amounts must be non-negative.")
    if not cf["Direction"].str.upper().isin(["INFLOW", "OUTFLOW"]).all():
        raise ValueError("Direction must be INFLOW or OUTFLOW.")
    cf["Direction"] = cf["Direction"].str.upper()
    cf["Currency"] = cf["Currency"].str.upper()
    cf["Entity"] = cf["Entity"].str.upper()
    cf["Cash Flow ID"] = cf["Cash Flow ID"].str.upper()
    if cf["Cash Flow ID"].duplicated().any():
        raise ValueError("Cash Flow ID must be unique.")
    fd["Entity"] = fd["Entity"].str.upper()
    fd["Currency"] = fd["Currency"].str.upper()
    fd["Funding Source"] = fd["Funding Source"].str.upper()
    numeric = ["Funding Amount", "Runoff Rate (%)", "Available Liquidity (%)"]
    for c in numeric:
        fd[c] = pd.to_numeric(fd[c], errors="coerce")
    if fd[numeric].isna().any().any() or not np.isfinite(fd[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Funding inputs must be finite numeric values.")
    if (fd["Funding Amount"] < 0).any() or ((fd["Runoff Rate (%)"] < 0) | (fd["Runoff Rate (%)"] > 100)).any() or ((fd["Available Liquidity (%)"] < 0) | (fd["Available Liquidity (%)"] > 100)).any():
        raise ValueError("Funding amount must be non-negative and percentages must be within 0–100.")
    if fd.duplicated(["Entity", "Currency", "Funding Source"]).any():
        raise ValueError("Funding Source keys must be unique within Entity and Currency.")

    days = (cf["Due Date"] - date).dt.days
    cf["Days to Due"] = days
    cf["Maturity Bucket"] = np.select(
        [days.lt(0), days.eq(0), days.between(1, 7), days.between(8, 30),
         days.between(31, 90), days.between(91, 180), days.between(181, 365), days.gt(365)],
        BUCKETS, default="UNCLASSIFIED")
    cf["Inflow"] = np.where(cf["Direction"].eq("INFLOW"), cf["Amount"], 0.0)
    cf["Outflow"] = np.where(cf["Direction"].eq("OUTFLOW"), cf["Amount"], 0.0)
    keys = ["Entity", "Currency", "Maturity Bucket"]
    ladder = cf.groupby(keys, as_index=False, sort=False).agg(
        **{"Gross Inflow": ("Inflow", "sum"), "Gross Outflow": ("Outflow", "sum"),
           "Cash Flow Count": ("Cash Flow ID", "count")})
    ladder["Net Gap"] = ladder["Gross Inflow"] - ladder["Gross Outflow"]
    order = {b: i for i, b in enumerate(BUCKETS)}
    ladder["_order"] = ladder["Maturity Bucket"].map(order)
    ladder = ladder.sort_values(["Entity", "Currency", "_order"]).drop(columns="_order")
    ladder["Cumulative Net Gap"] = ladder.groupby(["Entity", "Currency"])["Net Gap"].cumsum()
    if not np.isfinite(ladder[["Gross Inflow", "Gross Outflow", "Net Gap", "Cumulative Net Gap"]].to_numpy(dtype=float)).all():
        raise ValueError("Cash flow aggregation overflowed.")

    fd["Eligible Liquid Funding"] = fd["Funding Amount"] * fd["Available Liquidity (%)"] / 100.0
    fd["Stressed Runoff"] = fd["Funding Amount"] * fd["Runoff Rate (%)"] / 100.0
    fkeys = ["Entity", "Currency"]
    funding_summary = fd.groupby(fkeys, as_index=False).agg(
        **{"Total Funding": ("Funding Amount", "sum"), "Eligible Liquid Funding": ("Eligible Liquid Funding", "sum"),
           "Stressed Runoff": ("Stressed Runoff", "sum"), "Funding Source Count": ("Funding Source", "count")})
    fd["Funding Share (%)"] = fd["Funding Amount"] / fd.groupby(fkeys)["Funding Amount"].transform("sum").replace(0, np.nan) * 100
    concentration = fd.groupby(fkeys, as_index=False).agg(
        **{"Funding HHI": ("Funding Share (%)", lambda s: float(np.square(s.fillna(0)).sum())),
           "Largest Funding Source Share (%)": ("Funding Share (%)", "max")})
    funding_summary = funding_summary.merge(concentration, on=fkeys, how="left")
    funding_summary["Runoff Coverage Proxy (%)"] = np.where(
        funding_summary["Stressed Runoff"] > 0,
        funding_summary["Eligible Liquid Funding"] / funding_summary["Stressed Runoff"] * 100, np.nan)
    gap_summary = ladder.groupby(fkeys, as_index=False).agg(
        **{"Total Contractual Inflow": ("Gross Inflow", "sum"), "Total Contractual Outflow": ("Gross Outflow", "sum"),
           "Worst Cumulative Gap": ("Cumulative Net Gap", "min")})
    summary = funding_summary.merge(gap_summary, on=fkeys, how="outer")
    summary["Liquidity After Runoff Proxy"] = summary["Eligible Liquid Funding"].fillna(0) - summary["Stressed Runoff"].fillna(0)
    summary["Coverage After Runoff & Contractual Outflow Proxy"] = (
        summary["Eligible Liquid Funding"].fillna(0) /
        (summary["Stressed Runoff"].fillna(0) + summary["Total Contractual Outflow"].fillna(0)).replace(0, np.nan) * 100)
    scenarios = stress_scenarios or {"BASE": 0.0, "MODERATE": 10.0, "SEVERE": 25.0}
    stress_rows = []
    for name, shock in scenarios.items():
        if isinstance(shock, (bool, np.bool_)) or not np.isfinite(float(shock)) or not 0 <= float(shock) <= 100:
            raise ValueError("Funding runoff stress shocks must be finite percentages between 0 and 100.")
        for _, r in funding_summary.iterrows():
            stressed = float(r["Stressed Runoff"]) + float(r["Total Funding"]) * float(shock) / 100
            liquid = float(r["Eligible Liquid Funding"])
            stress_rows.append({"Entity": r["Entity"], "Currency": r["Currency"], "Scenario": str(name),
                                "Additional Runoff Shock (%)": float(shock), "Total Runoff": stressed,
                                "Eligible Liquid Funding": liquid, "Liquidity Surplus / (Shortfall)": liquid-stressed,
                                "Runoff Coverage Proxy (%)": liquid/stressed*100 if stressed > 0 else np.nan})
    stress = pd.DataFrame(stress_rows)
    return {"cashflows": cf, "maturity_ladder": ladder, "funding_detail": fd,
            "funding_summary": funding_summary, "summary": summary, "stress": stress,
            "as_of": date, "currencies": sorted(set(cf["Currency"]) | set(fd["Currency"]))}


def institutional_liquidity_risk_page() -> None:
    st.title("Institutional Liquidity Risk & Funding Intelligence")
    st.caption("Contractual cash-flow ladder, funding concentration and user-defined runoff stress. Currency silos are preserved; no cross-currency netting.")
    as_of = st.date_input("As-of date", value=pd.Timestamp.today().date(), key="liq_asof")
    cash_template = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Cash Flow ID":"CF-001","Due Date":str(as_of),"Direction":"INFLOW","Amount":500000},
        {"Entity":"FUND-A","Currency":"USD","Cash Flow ID":"CF-002","Due Date":str(as_of),"Direction":"OUTFLOW","Amount":350000},
        {"Entity":"FUND-A","Currency":"USD","Cash Flow ID":"CF-003","Due Date":str(as_of+pd.Timedelta(days=30)),"Direction":"OUTFLOW","Amount":200000},
    ])
    funding_template = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Funding Source":"BANK-A","Funding Amount":1000000,"Runoff Rate (%)":10,"Available Liquidity (%)":80},
        {"Entity":"FUND-A","Currency":"USD","Funding Source":"BANK-B","Funding Amount":500000,"Runoff Rate (%)":20,"Available Liquidity (%)":60},
    ])
    st.subheader("Contractual cash flows")
    cf_file = st.file_uploader("Upload cash-flow schedule CSV", type=["csv"], key="institutional_liquidity_cf")
    st.download_button("Download cash-flow template", cash_template.to_csv(index=False).encode(), "institutional_liquidity_cashflows_template.csv", "text/csv")
    cf = pd.read_csv(cf_file) if cf_file else cash_template
    st.subheader("Funding and liquid resources")
    fd_file = st.file_uploader("Upload funding schedule CSV", type=["csv"], key="institutional_liquidity_funding")
    st.download_button("Download funding template", funding_template.to_csv(index=False).encode(), "institutional_liquidity_funding_template.csv", "text/csv")
    fd = pd.read_csv(fd_file) if fd_file else funding_template
    shock = st.slider("Additional funding runoff stress (%)", 0, 100, 10, key="institutional_liquidity_shock")
    if st.button("RUN LIQUIDITY & FUNDING ANALYSIS", type="primary", key="run_institutional_liquidity"):
        try:
            result = analyze_institutional_liquidity_risk(cf, fd, as_of, {"BASE":0.0,"USER SHOCK":float(shock),"SEVERE":25.0})
            st.subheader("Entity × currency liquidity dashboard")
            st.dataframe(result["summary"], use_container_width=True, hide_index=True)
            st.subheader("Contractual maturity ladder")
            st.dataframe(result["maturity_ladder"], use_container_width=True, hide_index=True)
            st.subheader("Funding concentration")
            st.dataframe(result["funding_summary"], use_container_width=True, hide_index=True)
            st.subheader("Funding runoff stress scenarios")
            st.dataframe(result["stress"], use_container_width=True, hide_index=True)
            st.download_button("Export liquidity dashboard CSV", result["summary"].to_csv(index=False).encode(), "institutional_liquidity_dashboard.csv", "text/csv")
            st.download_button("Export maturity ladder CSV", result["maturity_ladder"].to_csv(index=False).encode(), "institutional_liquidity_maturity_ladder.csv", "text/csv")
            st.download_button("Export runoff stress CSV", result["stress"].to_csv(index=False).encode(), "institutional_liquidity_stress.csv", "text/csv")
            st.info("Diagnostic proxy only: not Basel LCR/NSFR, regulatory liquidity coverage, calibrated survival horizon or a bank-confirmed funding facility. Contractual cash flows and funding eligibility/runoff assumptions must be supplied and validated by the user.")
        except (ValueError, TypeError, OverflowError) as exc:
            st.error(str(exc))
