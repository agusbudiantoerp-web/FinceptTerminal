from __future__ import annotations

import numpy as np
import pandas as pd

POOL_FIELDS = [
    "Pool ID", "Currency", "Pool Type", "Effective From", "Effective To",
    "Legally Authorized", "Agreement Reference", "Tax Approval",
    "Regulatory Approval", "Bank Setup Confirmed", "Status",
]
MEMBER_FIELDS = [
    "Account ID", "Pool ID", "Entity", "Currency", "Role", "Available Balance",
    "Minimum Reserve", "Maximum Sweep", "Priority", "Account Status",
]


def _bool_series(series: pd.Series, label: str) -> pd.Series:
    mapping = {True: True, False: False, "TRUE": True, "FALSE": False,
               "YES": True, "NO": False, "1": True, "0": False}
    values = series.map(lambda x: mapping.get(x if isinstance(x, (bool, np.bool_)) else str(x).strip().upper()))
    if values.isna().any():
        raise ValueError(f"{label} must contain explicit TRUE/FALSE or YES/NO values.")
    return values.astype(bool)


def simulate_cash_pool_sweeps(pools: pd.DataFrame, members: pd.DataFrame, as_of=None) -> dict:
    """Create controlled, non-executable cash sweep proposals from explicit legal and account data."""
    for frame, required, label in ((pools, POOL_FIELDS, "Pool register"),
                                   (members, MEMBER_FIELDS, "Pool member register")):
        if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
            raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing required fields: " + ", ".join(missing))
    p, m = pools[POOL_FIELDS].copy(), members[MEMBER_FIELDS].copy()
    for frame, cols, label in (
        (p, ["Pool ID", "Currency", "Pool Type", "Agreement Reference", "Status"], "Pool register"),
        (m, ["Account ID", "Pool ID", "Entity", "Currency", "Role", "Account Status"], "Member register"),
    ):
        for col in cols:
            frame[col] = frame[col].astype("string").str.strip()
            if frame[col].isna().any() or frame[col].eq("").any():
                raise ValueError(f"{label}: {col} cannot be blank.")
    for col in ["Pool ID", "Currency", "Pool Type", "Status"]:
        p[col] = p[col].str.upper()
    for col in ["Account ID", "Pool ID", "Entity", "Currency", "Role", "Account Status"]:
        m[col] = m[col].str.upper()
    if p["Pool ID"].duplicated().any() or m["Account ID"].duplicated().any():
        raise ValueError("Pool IDs and Account IDs must be unique.")
    p["Legally Authorized"] = _bool_series(p["Legally Authorized"], "Legally Authorized")
    p["Tax Approval"] = _bool_series(p["Tax Approval"], "Tax Approval")
    p["Regulatory Approval"] = _bool_series(p["Regulatory Approval"], "Regulatory Approval")
    p["Bank Setup Confirmed"] = _bool_series(p["Bank Setup Confirmed"], "Bank Setup Confirmed")
    m["Available Balance"] = pd.to_numeric(m["Available Balance"], errors="coerce")
    m["Minimum Reserve"] = pd.to_numeric(m["Minimum Reserve"], errors="coerce")
    m["Maximum Sweep"] = pd.to_numeric(m["Maximum Sweep"], errors="coerce")
    m["Priority"] = pd.to_numeric(m["Priority"], errors="coerce")
    numeric = ["Available Balance", "Minimum Reserve", "Maximum Sweep", "Priority"]
    if m[numeric].isna().any().any() or not np.isfinite(m[numeric].to_numpy(float)).all():
        raise ValueError("Balances, reserves, sweep caps and priorities must be finite numbers.")
    if (m[["Available Balance", "Minimum Reserve", "Maximum Sweep"]] < 0).any().any():
        raise ValueError("Balances, minimum reserves and maximum sweep cannot be negative.")
    if (m["Priority"] < 0).any() or not np.equal(m["Priority"], np.floor(m["Priority"])).all():
        raise ValueError("Priority must be a non-negative whole number.")
    if not m["Role"].isin({"HEADER", "PARTICIPANT"}).all():
        raise ValueError("Role must be HEADER or PARTICIPANT.")
    if not m["Account Status"].isin({"ACTIVE", "INACTIVE", "BLOCKED", "CLOSED"}).all():
        raise ValueError("Account Status must be ACTIVE, INACTIVE, BLOCKED or CLOSED.")
    if not m["Pool ID"].isin(p["Pool ID"]).all():
        raise ValueError("Member register references an unknown pool.")
    p["Effective From"] = pd.to_datetime(p["Effective From"], errors="coerce")
    p["Effective To"] = pd.to_datetime(p["Effective To"], errors="coerce")
    if p["Effective From"].isna().any():
        raise ValueError("Pool Effective From dates must be valid.")
    if (p["Effective To"].notna() & (p["Effective To"] < p["Effective From"])).any():
        raise ValueError("Pool Effective To cannot precede Effective From.")
    date = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.now().normalize()
    p["In Effective Period"] = (p["Effective From"] <= date) & (p["Effective To"].isna() | (p["Effective To"] >= date))
    p = p.set_index("Pool ID", drop=False)
    movements, account_rows, pool_rows = [], [], []
    for pool_id, group in m.groupby("Pool ID", sort=True):
        pool = p.loc[pool_id]
        currency = str(pool["Currency"])
        if not group["Currency"].eq(currency).all():
            raise ValueError(f"Pool {pool_id}: member currency must match pool currency.")
        if pool["Pool Type"] not in {"SINGLE_ENTITY", "MULTI_ENTITY"}:
            raise ValueError(f"Pool {pool_id}: Pool Type must be SINGLE_ENTITY or MULTI_ENTITY.")
        if pool["Pool Type"] == "SINGLE_ENTITY" and group["Entity"].nunique() != 1:
            raise ValueError(f"Pool {pool_id}: SINGLE_ENTITY pool cannot span legal entities.")
        if pool["Pool Type"] == "MULTI_ENTITY":
            approvals = [pool["Legally Authorized"], pool["Tax Approval"],
                         pool["Regulatory Approval"], pool["Bank Setup Confirmed"]]
            if not all(approvals):
                raise ValueError(f"Pool {pool_id}: multi-entity sweep blocked until legal, tax, regulatory and bank approvals are explicit.")
        if not pool["Legally Authorized"]:
            raise ValueError(f"Pool {pool_id}: legal authorization is required.")
        if pool["Status"] != "ACTIVE" or not pool["In Effective Period"]:
            raise ValueError(f"Pool {pool_id}: pool is not active within its effective dates.")
        headers = group[group["Role"].eq("HEADER")]
        if len(headers) != 1:
            raise ValueError(f"Pool {pool_id}: exactly one HEADER account is required.")
        if (group["Account Status"] != "ACTIVE").any():
            # Inactive members remain visible but cannot participate in sweeps.
            pass
        header = headers.iloc[0]
        if header["Account Status"] != "ACTIVE":
            raise ValueError(f"Pool {pool_id}: header account must be ACTIVE.")
        header_id = header["Account ID"]
        header_balance = float(header["Available Balance"])
        header_reserve = float(header["Minimum Reserve"])
        header_available = max(0.0, header_balance - header_reserve)
        eligible = group[(group["Role"] == "PARTICIPANT") & (group["Account Status"] == "ACTIVE")]
        eligible = eligible.sort_values(["Priority", "Account ID"], kind="stable")
        start_balance = {r["Account ID"]: float(r["Available Balance"]) for _, r in group.iterrows()}
        post_balance = dict(start_balance)
        # Participants first sweep only surplus above their own reserve.
        for _, row in eligible.iterrows():
            account = row["Account ID"]
            surplus = max(0.0, post_balance[account] - float(row["Minimum Reserve"]))
            cap = float(row["Maximum Sweep"])
            amount = min(surplus, cap)
            if amount > 0:
                post_balance[account] -= amount
                post_balance[header_id] += amount
                header_available += amount
                movements.append({"Pool ID": pool_id, "Currency": currency,
                                  "From Account": account, "From Entity": row["Entity"],
                                  "To Account": header_id, "To Entity": header["Entity"],
                                  "Amount": amount, "Movement Type": "PARTICIPANT_TO_HEADER",
                                  "Execution Status": "PROPOSAL_ONLY"})
        # Header redistributes only cash above its reserve, in participant priority order.
        for _, row in eligible.iterrows():
            account = row["Account ID"]
            deficit = max(0.0, float(row["Minimum Reserve"]) - post_balance[account])
            amount = min(deficit, header_available)
            if amount > 0:
                post_balance[header_id] -= amount
                post_balance[account] += amount
                header_available -= amount
                movements.append({"Pool ID": pool_id, "Currency": currency,
                                  "From Account": header_id, "From Entity": header["Entity"],
                                  "To Account": account, "To Entity": row["Entity"],
                                  "Amount": amount, "Movement Type": "HEADER_TO_PARTICIPANT",
                                  "Execution Status": "PROPOSAL_ONLY"})
        for _, row in group.iterrows():
            account = row["Account ID"]
            account_rows.append({
                "Pool ID": pool_id, "Account ID": account, "Entity": row["Entity"],
                "Currency": currency, "Role": row["Role"], "Opening Available": start_balance[account],
                "Minimum Reserve": float(row["Minimum Reserve"]),
                "Proposed Movement": post_balance[account] - start_balance[account],
                "Closing Available (Pro Forma)": post_balance[account],
                "Reserve Shortfall": max(0.0, float(row["Minimum Reserve"]) - post_balance[account]),
                "Sweep Eligible": row["Account Status"] == "ACTIVE",
            })
        pool_rows.append({
            "Pool ID": pool_id, "Currency": currency, "Pool Type": pool["Pool Type"],
            "Member Accounts": len(group), "Legal Entity Count": group["Entity"].nunique(),
            "Proposed Movement Count": sum(1 for x in movements if x["Pool ID"] == pool_id),
            "Total Proposed Sweep": sum(x["Amount"] for x in movements if x["Pool ID"] == pool_id),
            "Unfunded Reserve Deficit": sum(max(0.0, float(row["Minimum Reserve"]) - post_balance[row["Account ID"]])
                                              for _, row in eligible.iterrows()),
            "Control Status": "PROPOSAL_ONLY",
        })
    movement_df = pd.DataFrame(movements, columns=[
        "Pool ID", "Currency", "From Account", "From Entity", "To Account", "To Entity",
        "Amount", "Movement Type", "Execution Status"])
    account_df, pool_df = pd.DataFrame(account_rows), pd.DataFrame(pool_rows)
    if not movement_df.empty and (movement_df["Amount"] <= 0).any():
        raise ValueError("Proposed movements must be positive.")
    return {"movements": movement_df, "accounts": account_df, "pools": pool_df,
            "as_of": date, "total_sweep": float(movement_df["Amount"].sum()) if not movement_df.empty else 0.0}


def treasury_cash_pool_sweep_page():
    import streamlit as st
    pool_sample = pd.DataFrame([{
        "Pool ID":"POOL-001","Currency":"IDR","Pool Type":"SINGLE_ENTITY",
        "Effective From":"2026-01-01","Effective To":"","Legally Authorized":"YES",
        "Agreement Reference":"POOL-AGREEMENT-001","Tax Approval":"YES",
        "Regulatory Approval":"YES","Bank Setup Confirmed":"YES","Status":"ACTIVE"}])
    member_sample = pd.DataFrame([
        {"Account ID":"HEADER-001","Pool ID":"POOL-001","Entity":"HOLDCO","Currency":"IDR",
         "Role":"HEADER","Available Balance":2500000000,"Minimum Reserve":1000000000,
         "Maximum Sweep":0,"Priority":0,"Account Status":"ACTIVE"},
        {"Account ID":"OPCO-001","Pool ID":"POOL-001","Entity":"HOLDCO","Currency":"IDR",
         "Role":"PARTICIPANT","Available Balance":1800000000,"Minimum Reserve":500000000,
         "Maximum Sweep":1000000000,"Priority":1,"Account Status":"ACTIVE"},
        {"Account ID":"OPCO-002","Pool ID":"POOL-001","Entity":"HOLDCO","Currency":"IDR",
         "Role":"PARTICIPANT","Available Balance":250000000,"Minimum Reserve":400000000,
         "Maximum Sweep":500000000,"Priority":2,"Account Status":"ACTIVE"},
    ])
    st.title("TREASURY CASH POOLING & SWEEP CONTROL")
    st.caption("Legal-gated, currency-controlled sweep proposal simulator. Every movement is advisory and non-executable.")
    st.download_button("DOWNLOAD POOL REGISTER TEMPLATE", pool_sample.to_csv(index=False).encode(),
                       "ulil_cash_pool_register.csv", "text/csv")
    st.download_button("DOWNLOAD POOL MEMBER TEMPLATE", member_sample.to_csv(index=False).encode(),
                       "ulil_cash_pool_members.csv", "text/csv")
    pf = st.file_uploader("Pool register CSV", type=["csv"], key="ulil_pool_register")
    mf = st.file_uploader("Pool member / account CSV", type=["csv"], key="ulil_pool_members")
    pools = pd.read_csv(pf) if pf is not None else pool_sample
    members = pd.read_csv(mf) if mf is not None else member_sample
    st.subheader("Pool authorization register")
    st.dataframe(pools, use_container_width=True, hide_index=True)
    st.subheader("Member accounts and reserve policies")
    st.dataframe(members, use_container_width=True, hide_index=True)
    as_of = st.date_input("Simulation date", value=pd.Timestamp.now().date(), key="ulil_pool_asof")
    if st.button("SIMULATE CONTROLLED SWEEP PROPOSAL", type="primary", use_container_width=True):
        try:
            result = simulate_cash_pool_sweeps(pools, members, as_of=as_of)
            st.session_state["ulil_cash_pool_result"] = result
            st.success("Sweep proposal generated. No transfer has been executed.")
        except Exception as exc:
            st.error(f"Simulation failed: {type(exc).__name__}: {exc}")
    result = st.session_state.get("ulil_cash_pool_result")
    if result is not None:
        cols = st.columns(3)
        cols[0].metric("Proposed sweep", f"{result['total_sweep']:,.2f}")
        cols[1].metric("Proposed movements", len(result["movements"]))
        cols[2].metric("Pools analyzed", len(result["pools"]))
        st.subheader("Pool-level control summary")
        st.dataframe(result["pools"], use_container_width=True, hide_index=True)
        st.subheader("Account pro-forma balances")
        st.dataframe(result["accounts"], use_container_width=True, hide_index=True)
        st.subheader("Proposed sweep movements")
        st.dataframe(result["movements"], use_container_width=True, hide_index=True)
        for key, filename in (("pools","ulil_cash_pool_summary.csv"),
                              ("accounts","ulil_cash_pool_proforma.csv"),
                              ("movements","ulil_cash_pool_sweep_proposals.csv")):
            st.download_button(f"EXPORT {key.upper()} CSV", result[key].to_csv(index=False).encode(),
                               filename, "text/csv", key=f"export_cash_pool_{key}")
    st.caption("Controls: explicit pool ID, one header per pool, account-level reserves and sweep caps, effective dates, legal authorization, same-currency membership, and multi-entity tax/regulatory/bank approvals. Limitations: no live bank balances, legal/tax opinion, interest allocation, overdraft optimization, bank API, payment initiation or execution. Obtain independent legal and tax review before operational use.")
