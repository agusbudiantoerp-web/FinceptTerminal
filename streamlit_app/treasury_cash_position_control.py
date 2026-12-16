from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

ACCOUNT_FIELDS = ["Account ID", "Entity", "Bank", "Currency", "Account Name", "Account Type", "Status", "Credit Limit"]
BALANCE_FIELDS = ["Account ID", "As Of", "Ledger Balance", "Available Balance", "Reserved Balance"]
FLOW_FIELDS = ["Flow ID", "Account ID", "Value Date", "Direction", "Amount", "Status", "Counterparty"]
POOL_FIELDS = ["Pool ID", "Entity", "Currency", "Member Account ID", "Legally Authorized", "Effective From", "Effective To"]


def build_treasury_cash_position(accounts: pd.DataFrame, balances: pd.DataFrame,
                                 flows: pd.DataFrame | None = None,
                                 pools: pd.DataFrame | None = None,
                                 as_of=None) -> dict:
    """Reconcile account-level cash positions and dated flows without implicit cross-entity pooling."""
    for frame, fields, label in [(accounts, ACCOUNT_FIELDS, "Accounts"), (balances, BALANCE_FIELDS, "Balances")]:
        if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
            raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
        missing = [x for x in fields if x not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing required fields: " + ", ".join(missing))
    a, b = accounts[ACCOUNT_FIELDS].copy(), balances[BALANCE_FIELDS].copy()
    for frame, cols, label in [(a, ["Account ID","Entity","Bank","Currency","Account Name","Account Type","Status"], "Accounts"),
                               (b, ["Account ID"], "Balances")]:
        for col in cols:
            frame[col] = frame[col].astype(str).str.strip()
            if frame[col].eq("").any():
                raise ValueError(f"{label}: {col} cannot be blank.")
    for col in ["Account ID","Entity","Currency","Status"]:
        if col in a: a[col] = a[col].str.upper()
    if a["Account ID"].duplicated().any():
        raise ValueError("Account IDs must be unique.")
    if b["Account ID"].str.upper().duplicated().any():
        raise ValueError("Only one current balance row per account is allowed.")
    if not b["Account ID"].str.upper().isin(a["Account ID"]).all():
        raise ValueError("Balance references an unknown account.")
    for col in ["Ledger Balance","Available Balance","Reserved Balance"]:
        b[col] = pd.to_numeric(b[col], errors="coerce")
        if b[col].isna().any() or not np.isfinite(b[col].to_numpy(float)).all():
            raise ValueError(f"{col} must contain finite numeric values.")
    b["As Of"] = pd.to_datetime(b["As Of"], errors="coerce")
    if b["As Of"].isna().any(): raise ValueError("Balance As Of timestamps must be valid.")
    if (b[["Available Balance","Reserved Balance"]] < 0).any().any():
        raise ValueError("Available and reserved balances cannot be negative.")
    b["Balance Check"] = np.where(
        np.isclose(b["Ledger Balance"], b["Available Balance"] + b["Reserved Balance"],
                   atol=0.01, rtol=0.0),
        "MATCHED", "BREAK"
    )
    a["Credit Limit"] = pd.to_numeric(a["Credit Limit"], errors="coerce").fillna(0.0)
    if not np.isfinite(a["Credit Limit"].to_numpy(float)).all() or (a["Credit Limit"] < 0).any():
        raise ValueError("Credit Limit must be finite and non-negative.")
    if not a["Status"].isin({"ACTIVE","INACTIVE","CLOSED","BLOCKED"}).all():
        raise ValueError("Account Status must be ACTIVE, INACTIVE, CLOSED or BLOCKED.")
    merged = b.merge(a, on="Account ID", how="left", validate="one_to_one")
    merged["Net Available"] = merged["Available Balance"] - merged["Credit Limit"]
    merged["Position Status"] = np.where(merged["Balance Check"].eq("BREAK"), "RECONCILIATION BREAK",
                                  np.where(merged["Status"].ne("ACTIVE"), "ACCOUNT NOT ACTIVE", "AVAILABLE"))
    if as_of is None: as_of = pd.Timestamp.now(tz="UTC").tz_localize(None)
    as_of = pd.Timestamp(as_of)
    if as_of.tzinfo is not None: as_of = as_of.tz_convert(None)
    f = pd.DataFrame(columns=FLOW_FIELDS)
    if flows is not None and not flows.empty:
        missing = [x for x in FLOW_FIELDS if x not in flows.columns]
        if missing: raise ValueError("Flows missing required fields: " + ", ".join(missing))
        f = flows[FLOW_FIELDS].copy()
        for col in ["Flow ID","Account ID","Direction","Status","Counterparty"]:
            f[col] = f[col].astype(str).str.strip()
            if f[col].eq("").any(): raise ValueError(f"Flows: {col} cannot be blank.")
        if f["Flow ID"].duplicated().any(): raise ValueError("Flow IDs must be unique.")
        f["Account ID"] = f["Account ID"].str.upper()
        if not f["Account ID"].isin(a["Account ID"]).all(): raise ValueError("Flow references an unknown account.")
        f["Direction"] = f["Direction"].str.upper()
        f["Status"] = f["Status"].str.upper()
        if not f["Direction"].isin({"INFLOW","OUTFLOW"}).all(): raise ValueError("Flow Direction must be INFLOW or OUTFLOW.")
        if not f["Status"].isin({"CONFIRMED","PENDING","FORECAST","CANCELLED","SETTLED"}).all():
            raise ValueError("Unsupported flow status.")
        f["Amount"] = pd.to_numeric(f["Amount"], errors="coerce")
        f["Value Date"] = pd.to_datetime(f["Value Date"], errors="coerce")
        if f[["Amount","Value Date"]].isna().any().any() or not np.isfinite(f["Amount"].to_numpy(float)).all():
            raise ValueError("Flow amounts and value dates must be valid.")
        if (f["Amount"] < 0).any(): raise ValueError("Flow amounts cannot be negative.")
        f = f.merge(a[["Account ID","Entity","Currency"]], on="Account ID", how="left", validate="many_to_one")
        f["Signed Amount"] = np.where(f["Direction"].eq("INFLOW"), f["Amount"], -f["Amount"])
        f["Forecast Eligible"] = f["Status"].isin({"CONFIRMED","SETTLED"})
    if not f.empty:
        f["Days From As Of"] = (f["Value Date"].dt.normalize() - as_of.normalize()).dt.days
        f["Forecast Bucket"] = pd.cut(f["Days From As Of"], [-999999,-1,0,1,7,30,90,999999],
            labels=["OVERDUE","TODAY","1D","2-7D","8-30D","31-90D",">90D"])
        f["Eligible Signed Amount"] = np.where(f["Forecast Eligible"], f["Signed Amount"], 0.0)
        forecast = f.groupby(["Entity","Currency","Forecast Bucket"], observed=False)["Eligible Signed Amount"].sum().reset_index()
    else:
        forecast = pd.DataFrame(columns=["Entity","Currency","Forecast Bucket","Eligible Signed Amount"])
    summary = merged.groupby(["Entity","Currency"], as_index=False).agg(**{
        "Accounts": ("Account ID","count"),
        "Ledger Cash": ("Ledger Balance","sum"),
        "Available Cash": ("Available Balance","sum"),
        "Reserved Cash": ("Reserved Balance","sum"),
        "Reconciliation Breaks": ("Balance Check", lambda x: int(x.eq("BREAK").sum())),
        "Inactive Accounts": ("Position Status", lambda x: int(x.ne("AVAILABLE").sum())),
    })
    return {"accounts": merged.sort_values(["Entity","Currency","Bank","Account ID"]),
            "summary": summary, "flows": f, "forecast": forecast,
            "as_of": as_of}


def treasury_cash_position_page():
    st.title("Treasury Operations & Cash Position Control")
    st.caption("Account-level cash visibility, balance integrity and confirmed dated cash-flow forecast. No live bank connectivity or payment execution.")
    with st.expander("Download CSV templates"):
        st.download_button("Account template", pd.DataFrame(columns=ACCOUNT_FIELDS).to_csv(index=False), "treasury_accounts_template.csv")
        st.download_button("Balance template", pd.DataFrame(columns=BALANCE_FIELDS).to_csv(index=False), "treasury_balances_template.csv")
        st.download_button("Cash-flow template", pd.DataFrame(columns=FLOW_FIELDS).to_csv(index=False), "treasury_cashflows_template.csv")
    left, right = st.columns(2)
    with left: af = st.file_uploader("Bank account register CSV", type="csv", key="treasury_accounts")
    with right: bf = st.file_uploader("Current account balances CSV", type="csv", key="treasury_balances")
    ff = st.file_uploader("Dated cash flows CSV (optional)", type="csv", key="treasury_flows")
    if not af or not bf:
        st.info("Upload the account register and current balances to build the treasury position.")
        return
    try:
        result = build_treasury_cash_position(pd.read_csv(af), pd.read_csv(bf),
            pd.read_csv(ff) if ff else None)
    except Exception as exc:
        st.error(str(exc)); return
    s = result["summary"]
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Entities / currencies", len(s))
    c2.metric("Ledger cash", f"{s['Ledger Cash'].sum():,.2f}")
    c3.metric("Available cash", f"{s['Available Cash'].sum():,.2f}")
    c4.metric("Balance breaks", int(s["Reconciliation Breaks"].sum()))
    st.subheader("Cash position by legal entity and currency")
    st.dataframe(s, use_container_width=True, hide_index=True)
    st.subheader("Account register and balance controls")
    st.dataframe(result["accounts"], use_container_width=True, hide_index=True)
    if not result["flows"].empty:
        st.subheader("Confirmed cash-flow forecast")
        st.dataframe(result["forecast"], use_container_width=True, hide_index=True)
        st.caption("Pending and forecast-only items are excluded from the confirmed forecast; no cross-entity or cross-currency netting is performed.")
    st.download_button("Export treasury position CSV", result["accounts"].to_csv(index=False), "treasury_cash_position.csv")
    st.download_button("Export entity/currency summary CSV", s.to_csv(index=False), "treasury_cash_summary.csv")
