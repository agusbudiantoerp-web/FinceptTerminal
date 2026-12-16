from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

ACCOUNT_FIELDS = ["Account ID", "Entity", "Bank", "Currency"]
SCHEDULE_FIELDS = ["Fee Schedule ID", "Account ID", "Service", "Currency", "Billing Period", "Unit Rate", "Expected Units"]
CHARGE_FIELDS = ["Charge ID", "Account ID", "Service", "Currency", "Billing Period", "Units", "Amount", "Bank Reference"]


def analyze_bank_fees(accounts: pd.DataFrame, schedules: pd.DataFrame, charges: pd.DataFrame,
                      tolerance: float = 0.01) -> dict:
    """Reconcile user-provided bank fee schedules to invoiced charges by account/service/currency/period."""
    for frame, fields, label in [(accounts, ACCOUNT_FIELDS, "Accounts"),
                                 (schedules, SCHEDULE_FIELDS, "Fee schedules"),
                                 (charges, CHARGE_FIELDS, "Charges")]:
        if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
            raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
        missing = [c for c in fields if c not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing required fields: " + ", ".join(missing))
    a, s, c = accounts[ACCOUNT_FIELDS].copy(), schedules[SCHEDULE_FIELDS].copy(), charges[CHARGE_FIELDS].copy()
    for frame, cols, label in [(a, ACCOUNT_FIELDS, "Accounts"),
                               (s, ["Fee Schedule ID", "Account ID", "Service", "Currency", "Billing Period"], "Fee schedules"),
                               (c, ["Charge ID", "Account ID", "Service", "Currency", "Billing Period", "Bank Reference"], "Charges")]:
        for col in cols:
            frame[col] = frame[col].astype(str).str.strip()
            if frame[col].eq("").any():
                raise ValueError(f"{label}: {col} cannot be blank.")
    for frame in (a, s, c):
        frame["Account ID"] = frame["Account ID"].str.upper()
        frame["Currency"] = frame["Currency"].str.upper()
    a["Entity"] = a["Entity"].str.upper()
    if a["Account ID"].duplicated().any() or s["Fee Schedule ID"].duplicated().any() or c["Charge ID"].duplicated().any():
        raise ValueError("Account, fee schedule and charge IDs must be unique.")
    if not s["Account ID"].isin(a["Account ID"]).all() or not c["Account ID"].isin(a["Account ID"]).all():
        raise ValueError("Fee schedule or charge references an unknown account.")
    account_currency = a.set_index("Account ID")["Currency"]
    account_map = a.set_index("Account ID")[["Entity", "Bank"]]
    for frame, label in [(s, "Fee schedules"), (c, "Charges")]:
        mapped = frame["Account ID"].map(account_currency)
        if not mapped.eq(frame["Currency"]).all():
            raise ValueError(f"{label}: currency must match the account register.")
        frame["Billing Period"] = pd.PeriodIndex(frame["Billing Period"], freq="M")
        if frame["Billing Period"].isna().any():
            raise ValueError(f"{label}: Billing Period must use YYYY-MM.")
    s["Unit Rate"] = pd.to_numeric(s["Unit Rate"], errors="coerce")
    s["Expected Units"] = pd.to_numeric(s["Expected Units"], errors="coerce")
    c["Units"] = pd.to_numeric(c["Units"], errors="coerce")
    c["Amount"] = pd.to_numeric(c["Amount"], errors="coerce")
    if s[["Unit Rate", "Expected Units"]].isna().any().any() or c[["Units", "Amount"]].isna().any().any():
        raise ValueError("Fee rates, units and charge amounts must be numeric.")
    for frame, cols in [(s, ["Unit Rate", "Expected Units"]), (c, ["Units", "Amount"])]:
        if not np.isfinite(frame[cols].to_numpy(float)).all() or (frame[cols] < 0).any().any():
            raise ValueError("Fee amounts and units must be finite and non-negative.")
    if not np.isfinite(float(tolerance)) or tolerance < 0:
        raise ValueError("Tolerance must be finite and non-negative.")
    s["Expected Amount"] = s["Unit Rate"] * s["Expected Units"]
    keys = ["Account ID", "Service", "Currency", "Billing Period"]
    if s.duplicated(keys).any():
        raise ValueError("Only one fee schedule per account/service/currency/period is allowed.")
    if c.duplicated(["Charge ID"]).any():
        raise ValueError("Charge IDs must be unique.")
    actual = c.groupby(keys, as_index=False).agg(**{
        "Actual Units": ("Units", "sum"), "Actual Amount": ("Amount", "sum"),
        "Charge Count": ("Charge ID", "nunique"), "Bank References": ("Bank Reference", lambda x: " | ".join(sorted(set(x)))),
    })
    result = s.merge(actual, on=keys, how="outer", indicator=True, validate="one_to_one")
    result = result.merge(account_map.reset_index(), on="Account ID", how="left", validate="many_to_one")
    result["Expected Amount"] = result["Expected Amount"].fillna(0.0)
    result["Actual Amount"] = result["Actual Amount"].fillna(0.0)
    result["Expected Units"] = result["Expected Units"].fillna(0.0)
    result["Actual Units"] = result["Actual Units"].fillna(0.0)
    result["Variance"] = result["Actual Amount"] - result["Expected Amount"]
    result["Variance %"] = np.where(result["Expected Amount"] > 0, result["Variance"] / result["Expected Amount"] * 100, np.nan)
    result["Control Status"] = np.select(
        [result["_merge"].eq("left_only"), result["_merge"].eq("right_only"), result["Variance"].abs().gt(float(tolerance))],
        ["MISSING BANK CHARGE", "UNSCHEDULED BANK CHARGE", "FEE VARIANCE"], default="MATCHED")
    summary = result.groupby(["Entity", "Currency"], as_index=False).agg(**{
        "Fee Lines": ("Account ID", "count"),
        "Expected Fees": ("Expected Amount", "sum"),
        "Actual Fees": ("Actual Amount", "sum"),
        "Net Variance": ("Variance", "sum"),
        "Exceptions": ("Control Status", lambda x: int(x.ne("MATCHED").sum())),
    })
    return {"reconciliation": result.drop(columns=["_merge"]).sort_values(["Entity", "Currency", "Account ID", "Billing Period"]),
            "summary": summary, "charges": c, "schedules": s}


def bank_fee_analytics_page():
    st.title("Bank Fee & Cash Account Cost Analytics")
    st.caption("Reconcile contractual fee schedules to bank charges by account, service, currency and billing period. Uses uploaded data; no bank feed or fee negotiation.")
    for label, fields, filename in [("Account register", ACCOUNT_FIELDS, "bank_fee_accounts_template.csv"),
                                    ("Fee schedule", SCHEDULE_FIELDS, "bank_fee_schedule_template.csv"),
                                    ("Bank charges", CHARGE_FIELDS, "bank_fee_charges_template.csv")]:
        st.download_button(f"Download {label.lower()} template", pd.DataFrame(columns=fields).to_csv(index=False), filename)
    cols = st.columns(3)
    uploads = [cols[0].file_uploader("Account register CSV", type="csv", key="bank_fee_accounts"),
               cols[1].file_uploader("Fee schedule CSV", type="csv", key="bank_fee_schedule"),
               cols[2].file_uploader("Bank charges CSV", type="csv", key="bank_fee_charges")]
    tolerance = st.number_input("Variance tolerance (currency units)", min_value=0.0, value=0.01, step=0.01)
    if not all(uploads):
        st.info("Upload all three files to reconcile bank charges.")
        return
    try:
        r = analyze_bank_fees(*(pd.read_csv(x) for x in uploads), tolerance=tolerance)
    except Exception as exc:
        st.error(str(exc))
        return
    k = st.columns(4)
    k[0].metric("Expected fees", f"{r['reconciliation']['Expected Amount'].sum():,.2f}")
    k[1].metric("Actual charges", f"{r['reconciliation']['Actual Amount'].sum():,.2f}")
    k[2].metric("Net variance", f"{r['reconciliation']['Variance'].sum():,.2f}")
    k[3].metric("Exceptions", int(r["reconciliation"]["Control Status"].ne("MATCHED").sum()))
    st.subheader("Entity / currency summary")
    st.dataframe(r["summary"], use_container_width=True, hide_index=True)
    st.subheader("Fee reconciliation")
    st.dataframe(r["reconciliation"], use_container_width=True, hide_index=True)
    st.download_button("Export fee reconciliation CSV", r["reconciliation"].to_csv(index=False), "bank_fee_reconciliation.csv")
    st.download_button("Export fee summary CSV", r["summary"].to_csv(index=False), "bank_fee_summary.csv")
