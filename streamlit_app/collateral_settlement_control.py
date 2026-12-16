from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


EXPECTED_FIELDS = ["Allocation Ref", "Entity", "Currency", "Counterparty", "Asset ID", "Allocated Credit", "Value Date"]
ACTUAL_FIELDS = ["Allocation Ref", "Entity", "Currency", "Counterparty", "Asset ID", "Received Credit", "Value Date", "Settlement Status"]
DISPUTE_FIELDS = ["Dispute ID", "Margin Call ID", "Entity", "Counterparty", "Currency", "Disputed Amount", "Reason", "Opened At", "Response Due", "Owner", "Status", "Resolution"]
OBLIGATION_FIELDS = ["Obligation ID", "Entity", "Counterparty", "Currency", "Netting Set", "Value Date", "Direction", "Amount", "Legal Netting Confirmed", "Priority", "Payment Cutoff"]


def _required(frame: pd.DataFrame, fields: list[str], label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
        raise ValueError(f"{label} must be a DataFrame with unique columns.")
    missing = [x for x in fields if x not in frame.columns]
    if missing:
        raise ValueError(f"{label} requires: " + ", ".join(missing))
    if frame.empty:
        raise ValueError(f"{label} cannot be empty.")
    return frame[fields].copy()


def _ids(df: pd.DataFrame, cols: list[str], label: str) -> None:
    for col in cols:
        df[col] = df[col].astype(str).str.strip().str.upper()
        if df[col].eq("").any():
            raise ValueError(f"{label}: {col} cannot be blank.")


def reconcile_collateral_movements(expected: pd.DataFrame, actual: pd.DataFrame,
                                   credit_tolerance: float = 0.01) -> dict:
    e = _required(expected, EXPECTED_FIELDS, "Expected collateral allocations")
    a = _required(actual, ACTUAL_FIELDS, "Custodian collateral movements")
    keys = ["Allocation Ref"]
    for frame in (e, a):
        _ids(frame, ["Allocation Ref", "Entity", "Currency", "Counterparty", "Asset ID"], "Collateral reconciliation")
        frame["Value Date"] = pd.to_datetime(frame["Value Date"], errors="coerce")
        if frame["Value Date"].isna().any():
            raise ValueError("Collateral value dates must be valid.")
    if e["Allocation Ref"].duplicated().any() or a["Allocation Ref"].duplicated().any():
        raise ValueError("Allocation Ref must be unique in each file.")
    for col, frame in [("Allocated Credit", e), ("Received Credit", a)]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if not np.isfinite(frame[col].to_numpy(float)).all() or (frame[col] < 0).any():
            raise ValueError(f"{col} must be finite and non-negative.")
    if isinstance(credit_tolerance, (bool, np.bool_)) or not np.isfinite(float(credit_tolerance)) or float(credit_tolerance) < 0:
        raise ValueError("Credit tolerance must be finite and non-negative.")
    merged = e.merge(a, on=keys, how="outer", suffixes=("_Expected", "_Actual"), indicator=True)
    rows = []
    for _, r in merged.iterrows():
        if r["_merge"] == "left_only":
            status, reason, diff = "MISSING_AT_CUSTODIAN", "Expected movement not found in custodian file.", np.nan
        elif r["_merge"] == "right_only":
            status, reason, diff = "UNEXPECTED_CUSTODIAN_MOVEMENT", "Custodian movement has no matching allocation.", np.nan
        else:
            checks = [f for f in ["Entity", "Currency", "Counterparty", "Asset ID", "Value Date"]
                      if r[f"{f}_Expected"] != r[f"{f}_Actual"]]
            diff = float(r["Received Credit"] - r["Allocated Credit"])
            if abs(diff) > float(credit_tolerance):
                checks.append("Received Credit")
            settlement = str(r["Settlement Status"]).strip().upper()
            if settlement not in {"SETTLED", "COMPLETED", "RECEIVED"}:
                checks.append("Settlement Status")
            status = "BREAK" if checks else "MATCHED_SETTLED"
            reason = "Mismatch: " + ", ".join(checks) if checks else "Collateral movement reconciled."
        rows.append({
            "Allocation Ref": r["Allocation Ref"],
            "Entity": r.get("Entity_Expected", r.get("Entity_Actual")),
            "Currency": r.get("Currency_Expected", r.get("Currency_Actual")),
            "Counterparty": r.get("Counterparty_Expected", r.get("Counterparty_Actual")),
            "Asset ID": r.get("Asset ID_Expected", r.get("Asset ID_Actual")),
            "Expected Credit": r.get("Allocated Credit_Expected"),
            "Received Credit": r.get("Received Credit_Actual"),
            "Credit Difference": diff, "Reconciliation Status": status, "Exception": reason,
        })
    result = pd.DataFrame(rows)
    return {"detail": result, "matched": int(result["Reconciliation Status"].eq("MATCHED_SETTLED").sum()),
            "breaks": int(result["Reconciliation Status"].ne("MATCHED_SETTLED").sum()),
            "absolute_credit_difference": float(result["Credit Difference"].abs().sum(skipna=True))}


def analyze_margin_call_disputes(disputes: pd.DataFrame, as_of: str | pd.Timestamp) -> dict:
    df = _required(disputes, DISPUTE_FIELDS, "Margin call dispute register")
    _ids(df, ["Dispute ID", "Margin Call ID", "Entity", "Counterparty", "Currency", "Owner", "Status"], "Dispute register")
    if df["Dispute ID"].duplicated().any():
        raise ValueError("Dispute ID must be unique.")
    df["Disputed Amount"] = pd.to_numeric(df["Disputed Amount"], errors="coerce")
    if not np.isfinite(df["Disputed Amount"].to_numpy(float)).all() or (df["Disputed Amount"] < 0).any():
        raise ValueError("Disputed Amount must be finite and non-negative.")
    for col in ["Opened At", "Response Due"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"{col} must contain valid dates.")
    asof = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(asof):
        raise ValueError("As-of timestamp must be valid.")
    allowed = {"OPEN", "IN REVIEW", "AWAITING COUNTERPARTY", "RESOLVED", "CLOSED"}
    if not df["Status"].isin(allowed).all():
        raise ValueError("Status must be OPEN, IN REVIEW, AWAITING COUNTERPARTY, RESOLVED or CLOSED.")
    df["Open Flag"] = ~df["Status"].isin(["RESOLVED", "CLOSED"])
    df["Days Open"] = ((asof - df["Opened At"]).dt.total_seconds() / 86400).clip(lower=0)
    df["Overdue Response"] = df["Open Flag"] & (df["Response Due"] < asof)
    df["Aging Bucket"] = pd.cut(df["Days Open"], [-np.inf, 1, 3, 5, 10, np.inf],
                                labels=["0-1D", "2-3D", "4-5D", "6-10D", ">10D"])
    active = df[df["Open Flag"]]
    summary = active.groupby(["Currency", "Status"], as_index=False).agg(
        Dispute_Count=("Dispute ID", "count"), Disputed_Amount=("Disputed Amount", "sum"),
        Overdue_Count=("Overdue Response", "sum"))
    return {"detail": df.sort_values(["Overdue Response", "Response Due", "Dispute ID"], ascending=[False, True, True]),
            "summary": summary, "open_count": int(len(active)),
            "overdue_count": int(active["Overdue Response"].sum()),
            "open_disputed_amount": float(active["Disputed Amount"].sum())}


def optimize_settlement_queue(obligations: pd.DataFrame, available_cash: pd.DataFrame) -> dict:
    df = _required(obligations, OBLIGATION_FIELDS, "Settlement obligations")
    cash = _required(available_cash, ["Entity", "Currency", "Available Cash"], "Available cash")
    _ids(df, ["Obligation ID", "Entity", "Counterparty", "Currency", "Netting Set", "Direction"], "Settlement obligations")
    _ids(cash, ["Entity", "Currency"], "Available cash")
    if df["Obligation ID"].duplicated().any() or cash.duplicated(["Entity", "Currency"]).any():
        raise ValueError("Obligation IDs and entity/currency cash balances must be unique.")
    df["Value Date"] = pd.to_datetime(df["Value Date"], errors="coerce")
    df["Payment Cutoff"] = pd.to_datetime(df["Payment Cutoff"], errors="coerce")
    if df[["Value Date", "Payment Cutoff"]].isna().any().any():
        raise ValueError("Value dates and payment cutoffs must be valid.")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    cash["Available Cash"] = pd.to_numeric(cash["Available Cash"], errors="coerce")
    if not np.isfinite(df["Amount"].to_numpy(float)).all() or (df["Amount"] < 0).any():
        raise ValueError("Obligation amounts must be finite and non-negative.")
    if not np.isfinite(cash["Available Cash"].to_numpy(float)).all() or (cash["Available Cash"] < 0).any():
        raise ValueError("Available cash must be finite and non-negative.")
    df["Priority"] = pd.to_numeric(df["Priority"], errors="coerce")
    if not np.isfinite(df["Priority"].to_numpy(float)).all() or (df["Priority"] < 0).any():
        raise ValueError("Priority must be finite and non-negative.")
    flags = df["Legal Netting Confirmed"].astype(str).str.strip().str.lower()
    mapping = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}
    if not flags.isin(mapping).all():
        raise ValueError("Legal Netting Confirmed must be Yes/No.")
    df["Netting Confirmed"] = flags.map(mapping).astype(bool)
    if not df["Direction"].isin(["PAY", "RECEIVE"]).all():
        raise ValueError("Direction must be PAY or RECEIVE.")
    # Net only obligations within the same entity, counterparty, currency, netting set and value date,
    # and only where legal netting is explicitly confirmed on every row in the set.
    group = ["Entity", "Counterparty", "Currency", "Netting Set", "Value Date"]
    net_rows, consumed = [], set()
    for key, part in df.groupby(group, sort=True):
        pay = float(part.loc[part["Direction"].eq("PAY"), "Amount"].sum())
        receive = float(part.loc[part["Direction"].eq("RECEIVE"), "Amount"].sum())
        can_net = len(part) > 1 and bool(part["Netting Confirmed"].all())
        if can_net:
            net_rows.append({"Entity":key[0],"Counterparty":key[1],"Currency":key[2],"Netting Set":key[3],
                             "Value Date":key[4],"Gross Pay":pay,"Gross Receive":receive,
                             "Net Pay":max(pay-receive,0.0),"Net Receive":max(receive-pay,0.0),
                             "Gross-to-Net Reduction":min(pay,receive),"Obligation Count":len(part),
                             "Netting Applied":True,"Priority":float(part["Priority"].min()),
                             "Payment Cutoff":part["Payment Cutoff"].min()})
            consumed.update(part["Obligation ID"].tolist())
    for _, row in df[~df["Obligation ID"].isin(consumed)].iterrows():
        net_rows.append({"Entity":row["Entity"],"Counterparty":row["Counterparty"],"Currency":row["Currency"],
                         "Netting Set":row["Netting Set"],"Value Date":row["Value Date"],
                         "Gross Pay":row["Amount"] if row["Direction"]=="PAY" else 0.0,
                         "Gross Receive":row["Amount"] if row["Direction"]=="RECEIVE" else 0.0,
                         "Net Pay":row["Amount"] if row["Direction"]=="PAY" else 0.0,
                         "Net Receive":row["Amount"] if row["Direction"]=="RECEIVE" else 0.0,
                         "Gross-to-Net Reduction":0.0,"Obligation Count":1,"Netting Applied":False,
                         "Priority":float(row["Priority"]),"Payment Cutoff":row["Payment Cutoff"]})
    netted = pd.DataFrame(net_rows).merge(cash, on=["Entity","Currency"], how="left", validate="many_to_one")
    if netted["Available Cash"].isna().any():
        raise ValueError("Every obligation entity/currency requires an available cash balance.")
    netted = netted.sort_values(["Payment Cutoff","Priority","Value Date","Entity","Currency","Counterparty"], kind="stable")
    remaining = {}
    decisions = []
    for _, row in netted.iterrows():
        key=(row["Entity"],row["Currency"])
        if key not in remaining:
            remaining[key]=float(row["Available Cash"])
        amount=float(row["Net Pay"])
        cash_before=remaining[key]
        pay_now=min(amount,cash_before)
        remaining[key]-=pay_now
        decisions.append({"Entity":row["Entity"],"Currency":row["Currency"],"Counterparty":row["Counterparty"],
                          "Netting Set":row["Netting Set"],"Value Date":row["Value Date"],
                          "Gross Pay":row["Gross Pay"],"Gross Receive":row["Gross Receive"],
                          "Net Pay":row["Net Pay"],"Net Receive":row["Net Receive"],
                          "Gross-to-Net Reduction":row["Gross-to-Net Reduction"],
                          "Obligation Count":row["Obligation Count"],"Netting Applied":row["Netting Applied"],
                          "Available Cash Before":cash_before,"Payment Amount Prioritized":pay_now,
                          "Funding Shortfall":amount-pay_now,"Available Cash After":remaining[key],
                          "Priority":row["Priority"],"Payment Cutoff":row["Payment Cutoff"]})
    result=pd.DataFrame(decisions)
    return {"queue":result,"total_gross_pay":float(result["Gross Pay"].sum()),
            "total_net_pay":float(result["Net Pay"].sum()),
            "gross_to_net_reduction":float(result["Gross-to-Net Reduction"].sum()),
            "total_funding_shortfall":float(result["Funding Shortfall"].sum()),
            "methodology":"Netting only within identical legal netting sets after explicit confirmation; cash is sequenced by cutoff and priority. No cash pooling across entities/currencies."}



RECEIPT_FIELDS = [
    "Obligation ID", "Entity", "Currency", "Counterparty", "Direction", "Amount",
    "Payment Cutoff", "Receipt Status", "Receipt Available At", "Priority",
]
OPENING_CASH_FIELDS = ["Entity", "Currency", "Opening Cash"]
CONFIRMED_RECEIPT_STATUSES = {"SETTLED", "CONFIRMED", "RECEIVED"}


def analyze_settlement_receipt_liquidity(obligations: pd.DataFrame,
                                         opening_cash: pd.DataFrame) -> dict:
    """Sequence settlement cash by timestamp; pending receipts never fund payments."""
    df = _required(obligations, RECEIPT_FIELDS, "Settlement receipt liquidity")
    cash = _required(opening_cash, OPENING_CASH_FIELDS, "Opening cash balances")
    _ids(df, ["Obligation ID", "Entity", "Currency", "Counterparty", "Direction", "Receipt Status"],
         "Settlement receipt liquidity")
    _ids(cash, ["Entity", "Currency"], "Opening cash balances")
    if df["Obligation ID"].duplicated().any() or cash.duplicated(["Entity", "Currency"]).any():
        raise ValueError("Obligation IDs and entity/currency opening cash keys must be unique.")
    if not df["Direction"].isin(["PAY", "RECEIVE"]).all():
        raise ValueError("Direction must be PAY or RECEIVE.")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    cash["Opening Cash"] = pd.to_numeric(cash["Opening Cash"], errors="coerce")
    if not np.isfinite(df["Amount"].to_numpy(float)).all() or not np.isfinite(cash["Opening Cash"].to_numpy(float)).all():
        raise ValueError("Amounts and opening cash must be finite.")
    if (df["Amount"] < 0).any() or (cash["Opening Cash"] < 0).any():
        raise ValueError("Amounts and opening cash must be non-negative.")
    df["Payment Cutoff"] = pd.to_datetime(df["Payment Cutoff"], errors="coerce")
    df["Receipt Available At"] = pd.to_datetime(df["Receipt Available At"], errors="coerce")
    if df[["Payment Cutoff", "Receipt Available At"]].isna().any().any():
        raise ValueError("Payment cutoffs and receipt availability timestamps must be valid.")
    df["Priority"] = pd.to_numeric(df["Priority"], errors="coerce")
    if not np.isfinite(df["Priority"].to_numpy(float)).all() or (df["Priority"] < 0).any():
        raise ValueError("Priority must be finite and non-negative.")
    cash_keys = set(map(tuple, cash[["Entity", "Currency"]].to_numpy()))
    obligation_keys = set(map(tuple, df[["Entity", "Currency"]].drop_duplicates().to_numpy()))
    if not obligation_keys.issubset(cash_keys):
        raise ValueError("Every obligation entity/currency pair requires an opening cash balance.")
    df["Receipt Confirmed"] = df["Receipt Status"].isin(CONFIRMED_RECEIPT_STATUSES)
    # A confirmed receipt enters the cash ladder only when funds are available.
    # Pending receipts are excluded and shown at their contractual cutoff, not at
    # an unconfirmed forecast availability timestamp.
    df["Event Timestamp"] = np.where(
        df["Direction"].eq("PAY") | ~df["Receipt Confirmed"],
        df["Payment Cutoff"], df["Receipt Available At"]
    )
    df["Event Timestamp"] = pd.to_datetime(df["Event Timestamp"], errors="coerce")
    df["Cash Impact"] = np.where(
        df["Direction"].eq("RECEIVE") & df["Receipt Confirmed"], df["Amount"],
        np.where(df["Direction"].eq("PAY"), -df["Amount"], 0.0)
    )
    df["Receipt Excluded"] = df["Direction"].eq("RECEIVE") & ~df["Receipt Confirmed"]
    df = df.sort_values(["Entity", "Currency", "Event Timestamp", "Priority", "Obligation ID"],
                        kind="stable").reset_index(drop=True)
    df = df.merge(cash, on=["Entity", "Currency"], how="left", validate="many_to_one")
    # Build the cash ladder sequentially after the final sort. This avoids relying
    # on merge/index alignment when calculating intraday balances.
    df = df.sort_values(["Entity", "Currency", "Event Timestamp", "Priority", "Obligation ID"],
                        kind="stable").reset_index(drop=True)
    df["Closing Cash"] = np.nan
    for key, indexes in df.groupby(["Entity", "Currency"], sort=False).groups.items():
        opening = float(df.loc[indexes[0], "Opening Cash"])
        running_cash = opening
        for index in indexes:
            running_cash += float(df.loc[index, "Cash Impact"])
            df.loc[index, "Closing Cash"] = running_cash
    df["Funding Shortfall"] = (-df["Closing Cash"]).clip(lower=0.0)
    df["Cash Event Type"] = np.select(
        [df["Direction"].eq("PAY"), df["Receipt Confirmed"]],
        ["PAYMENT", "CONFIRMED RECEIPT"], default="PENDING RECEIPT - EXCLUDED"
    )
    summary = df.groupby(["Entity", "Currency"], as_index=False, sort=True).agg(
        **{
            "Opening Cash": ("Opening Cash", "first"),
            "Ending Cash": ("Closing Cash", "last"),
            "Minimum Intraday Cash": ("Closing Cash", "min"),
            "Peak Funding Shortfall": ("Funding Shortfall", "max"),
            "Confirmed Receipts": ("Cash Impact", lambda x: float(x[x > 0].sum())),
            "Pending Receipts Excluded": ("Amount", lambda x: float(x[df.loc[x.index, "Receipt Excluded"]].sum())),
            "Payments": ("Amount", lambda x: float(x[df.loc[x.index, "Direction"].eq("PAY")].sum())),
            "Pending Receipt Count": ("Receipt Excluded", "sum"),
        }
    )
    numeric = ["Opening Cash", "Ending Cash", "Minimum Intraday Cash", "Peak Funding Shortfall",
               "Confirmed Receipts", "Pending Receipts Excluded", "Payments"]
    if not np.isfinite(summary[numeric].to_numpy(float)).all() or not np.isfinite(df["Closing Cash"].to_numpy(float)).all():
        raise ValueError("Settlement liquidity aggregation overflowed.")
    return {
        "events": df, "summary": summary,
        "total_peak_funding_shortfall": float(summary["Peak Funding Shortfall"].sum()),
        "pending_receipt_count": int(df["Receipt Excluded"].sum()),
        "confirmed_receipt_count": int((df["Direction"].eq("RECEIVE") & df["Receipt Confirmed"]).sum()),
        "methodology": "Only receipts marked SETTLED, CONFIRMED or RECEIVED are credited, and only at Receipt Available At. Pending/forecast receipts are excluded from available cash. No cross-entity or cross-currency pooling."
    }



STRESS_SCENARIO_FIELDS = ["Scenario", "Receipt Delay Hours", "Payment Acceleration Hours", "Receipt Failure (%)", "Payment Shock (%)"]


def simulate_intraday_liquidity_stress(obligations: pd.DataFrame, opening_cash: pd.DataFrame,
                                       scenarios: pd.DataFrame) -> dict:
    """Run deterministic operational stress overlays; no probability calibration."""
    base = _required(obligations, RECEIPT_FIELDS, "Settlement receipt liquidity")
    sc = _required(scenarios, STRESS_SCENARIO_FIELDS, "Intraday liquidity stress scenarios")
    _ids(sc, ["Scenario"], "Intraday liquidity stress scenarios")
    if sc["Scenario"].duplicated().any():
        raise ValueError("Scenario names must be unique.")
    numeric = STRESS_SCENARIO_FIELDS[1:]
    for col in numeric:
        sc[col] = pd.to_numeric(sc[col], errors="coerce")
        if not np.isfinite(sc[col].to_numpy(float)).all():
            raise ValueError(f"{col} must contain finite numbers.")
    if (sc[["Receipt Delay Hours", "Payment Acceleration Hours"]] < 0).any().any():
        raise ValueError("Receipt delay and payment acceleration must be non-negative.")
    if ((sc[["Receipt Failure (%)", "Payment Shock (%)"]] < 0) |
        (sc[["Receipt Failure (%)", "Payment Shock (%)"]] > 100)).any().any():
        raise ValueError("Receipt failure and payment shock must be between 0 and 100 percent.")
    results = []
    event_frames = []
    for _, scenario in sc.iterrows():
        stressed = base.copy()
        stressed["Payment Cutoff"] = pd.to_datetime(stressed["Payment Cutoff"], errors="coerce")
        stressed["Receipt Available At"] = pd.to_datetime(stressed["Receipt Available At"], errors="coerce")
        pay = stressed["Direction"].astype(str).str.upper().eq("PAY")
        receive = stressed["Direction"].astype(str).str.upper().eq("RECEIVE")
        stressed.loc[pay, "Payment Cutoff"] -= pd.to_timedelta(float(scenario["Payment Acceleration Hours"]), unit="h")
        stressed.loc[pay, "Amount"] = pd.to_numeric(stressed.loc[pay, "Amount"], errors="coerce") * (1 + float(scenario["Payment Shock (%)"]) / 100)
        stressed.loc[receive, "Receipt Available At"] += pd.to_timedelta(float(scenario["Receipt Delay Hours"]), unit="h")
        confirmed = stressed["Receipt Status"].astype(str).str.strip().str.upper().isin(CONFIRMED_RECEIPT_STATUSES)
        failed = receive & confirmed & (float(scenario["Receipt Failure (%)"]) > 0)
        if float(scenario["Receipt Failure (%)"]) >= 100:
            stressed.loc[failed, "Receipt Status"] = "FAILED"
        elif float(scenario["Receipt Failure (%)"]) > 0:
            stressed.loc[failed, "Amount"] = pd.to_numeric(stressed.loc[failed, "Amount"], errors="coerce") * (1 - float(scenario["Receipt Failure (%)"]) / 100)
        result = analyze_settlement_receipt_liquidity(stressed, opening_cash)
        summary = result["summary"].copy()
        summary.insert(0, "Scenario", scenario["Scenario"])
        summary["Receipt Delay Hours"] = float(scenario["Receipt Delay Hours"])
        summary["Payment Acceleration Hours"] = float(scenario["Payment Acceleration Hours"])
        summary["Receipt Failure (%)"] = float(scenario["Receipt Failure (%)"])
        summary["Payment Shock (%)"] = float(scenario["Payment Shock (%)"])
        results.append(summary)
        events = result["events"].copy()
        events.insert(0, "Scenario", scenario["Scenario"])
        event_frames.append(events)
    detail = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    events = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    scenario_summary = detail[["Scenario", "Entity", "Currency", "Peak Funding Shortfall",
                                "Minimum Intraday Cash", "Ending Cash", "Pending Receipt Count"]].copy()
    return {
        "detail": detail, "events": events, "scenario_summary": scenario_summary,
        "worst_peak_funding_shortfall": float(scenario_summary["Peak Funding Shortfall"].max()),
        "methodology": "Deterministic overlays: delay all receipt availability timestamps, accelerate payment cutoffs, apply a haircut to confirmed receipt amounts through failure percentage, and increase payment amounts through payment shock. No event probabilities, correlations, intraday credit lines or payment-rail confirmation are inferred."
    }


def collateral_settlement_control_page() -> None:
    st.title("Collateral Reconciliation, Margin Dispute & Settlement Optimization")
    st.caption("Three controls: reconcile expected vs custodian collateral, manage margin disputes and prioritize settlement obligations. User-provided data only; legal netting requires explicit confirmation.")
    t1,t2,t3,t4,t5=st.tabs(["Collateral Reconciliation","Margin Disputes","Settlement Queue","Receipt-Confirmed Liquidity","Intraday Stress Simulation"])
    with t1:
        exp=pd.DataFrame([{"Allocation Ref":"ALLOC-001","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Asset ID":"UST-01","Allocated Credit":490000,"Value Date":"2026-12-15"}])
        act=pd.DataFrame([{"Allocation Ref":"ALLOC-001","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Asset ID":"UST-01","Received Credit":490000,"Value Date":"2026-12-15","Settlement Status":"SETTLED"}])
        st.download_button("Download expected allocation template",exp.to_csv(index=False).encode(),"ulil_expected_collateral_template.csv","text/csv")
        st.download_button("Download custodian movement template",act.to_csv(index=False).encode(),"ulil_actual_collateral_template.csv","text/csv")
        eu=st.file_uploader("Upload expected allocations",type=["csv"],key="ulil_expected_collateral")
        au=st.file_uploader("Upload actual custodian movements",type=["csv"],key="ulil_actual_collateral")
        if st.button("RECONCILE COLLATERAL MOVEMENTS",key="ulil_run_collateral_recon"):
            try:
                r=reconcile_collateral_movements(pd.read_csv(eu) if eu else exp,pd.read_csv(au) if au else act)
                a,b,c=st.columns(3);a.metric("Matched",r["matched"]);b.metric("Breaks",r["breaks"]);c.metric("Absolute credit difference",f'{r["absolute_credit_difference"]:,.2f}')
                st.dataframe(r["detail"],use_container_width=True,hide_index=True)
                st.download_button("Export collateral reconciliation",r["detail"].to_csv(index=False).encode(),"ulil_collateral_reconciliation.csv","text/csv")
            except (ValueError,TypeError,KeyError) as exc: st.error(str(exc))
    with t2:
        disputes=pd.DataFrame([{"Dispute ID":"DSP-001","Margin Call ID":"MC-001","Entity":"FUND-A","Counterparty":"BANK-A","Currency":"USD","Disputed Amount":25000,"Reason":"Valuation difference","Opened At":"2026-12-14 09:00","Response Due":"2026-12-15 17:00","Owner":"TREASURY","Status":"OPEN","Resolution":""}])
        st.download_button("Download dispute register template",disputes.to_csv(index=False).encode(),"ulil_margin_dispute_template.csv","text/csv")
        du=st.file_uploader("Upload margin call dispute register",type=["csv"],key="ulil_dispute_register")
        asof=st.date_input("Dispute control as-of date",value=pd.Timestamp.now().date(),key="ulil_dispute_asof")
        if st.button("ANALYZE MARGIN DISPUTES",key="ulil_run_dispute"):
            try:
                r=analyze_margin_call_disputes(pd.read_csv(du) if du else disputes,asof)
                a,b,c=st.columns(3);a.metric("Open disputes",r["open_count"]);b.metric("Overdue responses",r["overdue_count"]);c.metric("Open disputed amount",f'{r["open_disputed_amount"]:,.2f}')
                st.dataframe(r["detail"],use_container_width=True,hide_index=True)
                st.dataframe(r["summary"],use_container_width=True,hide_index=True)
                st.download_button("Export dispute watchlist",r["detail"].to_csv(index=False).encode(),"ulil_margin_dispute_watchlist.csv","text/csv")
            except (ValueError,TypeError,KeyError) as exc: st.error(str(exc))
    with t3:
        obligations=pd.DataFrame([
            {"Obligation ID":"PAY-1","Entity":"FUND-A","Counterparty":"BANK-A","Currency":"USD","Netting Set":"CSA-01","Value Date":"2026-12-15","Direction":"PAY","Amount":80000,"Legal Netting Confirmed":"Yes","Priority":1,"Payment Cutoff":"2026-12-15 12:00"},
            {"Obligation ID":"REC-1","Entity":"FUND-A","Counterparty":"BANK-A","Currency":"USD","Netting Set":"CSA-01","Value Date":"2026-12-15","Direction":"RECEIVE","Amount":30000,"Legal Netting Confirmed":"Yes","Priority":1,"Payment Cutoff":"2026-12-15 12:00"},
            {"Obligation ID":"PAY-2","Entity":"FUND-A","Counterparty":"BANK-B","Currency":"USD","Netting Set":"CSA-02","Value Date":"2026-12-15","Direction":"PAY","Amount":90000,"Legal Netting Confirmed":"No","Priority":2,"Payment Cutoff":"2026-12-15 15:00"},
        ])
        cash=pd.DataFrame([{"Entity":"FUND-A","Currency":"USD","Available Cash":70000}])
        st.download_button("Download settlement obligation template",obligations.to_csv(index=False).encode(),"ulil_settlement_obligations_template.csv","text/csv")
        st.download_button("Download available cash template",cash.to_csv(index=False).encode(),"ulil_settlement_cash_template.csv","text/csv")
        ou=st.file_uploader("Upload settlement obligations",type=["csv"],key="ulil_settlement_obligations")
        cu=st.file_uploader("Upload available cash balances",type=["csv"],key="ulil_settlement_cash")
        if st.button("OPTIMIZE SETTLEMENT QUEUE",key="ulil_run_settlement_queue"):
            try:
                r=optimize_settlement_queue(pd.read_csv(ou) if ou else obligations,pd.read_csv(cu) if cu else cash)
                a,b,c,d=st.columns(4);a.metric("Gross pay",f'{r["total_gross_pay"]:,.2f}');b.metric("Net pay",f'{r["total_net_pay"]:,.2f}');c.metric("Gross-to-net reduction",f'{r["gross_to_net_reduction"]:,.2f}');d.metric("Funding shortfall",f'{r["total_funding_shortfall"]:,.2f}')
                st.dataframe(r["queue"],use_container_width=True,hide_index=True)
                st.download_button("Export settlement priority queue",r["queue"].to_csv(index=False).encode(),"ulil_settlement_priority_queue.csv","text/csv")
            except (ValueError,TypeError,KeyError) as exc: st.error(str(exc))

    with t4:
        receipt_rows=pd.DataFrame([
            {"Obligation ID":"PAY-01","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A","Direction":"PAY","Amount":80000,"Payment Cutoff":"2026-12-15 12:00","Receipt Status":"N/A","Receipt Available At":"2026-12-15 12:00","Priority":1},
            {"Obligation ID":"REC-01","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-B","Direction":"RECEIVE","Amount":50000,"Payment Cutoff":"2026-12-15 13:00","Receipt Status":"CONFIRMED","Receipt Available At":"2026-12-15 11:00","Priority":1},
            {"Obligation ID":"REC-02","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-C","Direction":"RECEIVE","Amount":40000,"Payment Cutoff":"2026-12-15 15:00","Receipt Status":"PENDING","Receipt Available At":"2026-12-15 10:00","Priority":2},
        ])
        opening=pd.DataFrame([{"Entity":"FUND-A","Currency":"USD","Opening Cash":60000}])
        st.download_button("Download receipt liquidity template",receipt_rows.to_csv(index=False).encode(),"ulil_settlement_receipt_liquidity_template.csv","text/csv")
        st.download_button("Download opening cash template",opening.to_csv(index=False).encode(),"ulil_settlement_receipt_opening_cash_template.csv","text/csv")
        ru=st.file_uploader("Upload settlement obligations with receipt status",type=["csv"],key="ulil_receipt_liquidity_events")
        ro=st.file_uploader("Upload opening cash balances",type=["csv"],key="ulil_receipt_liquidity_opening")
        if st.button("RUN RECEIPT-CONFIRMED LIQUIDITY",key="ulil_run_receipt_liquidity"):
            try:
                r=analyze_settlement_receipt_liquidity(pd.read_csv(ru) if ru else receipt_rows,pd.read_csv(ro) if ro else opening)
                a,b,c=st.columns(3)
                a.metric("Peak funding shortfall",f'{r["total_peak_funding_shortfall"]:,.2f}')
                b.metric("Confirmed receipts",r["confirmed_receipt_count"])
                c.metric("Pending receipts excluded",r["pending_receipt_count"])
                st.dataframe(r["summary"],use_container_width=True,hide_index=True)
                st.dataframe(r["events"],use_container_width=True,hide_index=True)
                st.caption(r["methodology"])
                st.download_button("Export receipt-confirmed cash ladder",r["events"].to_csv(index=False).encode(),"ulil_receipt_confirmed_cash_ladder.csv","text/csv")
            except (ValueError,TypeError,KeyError) as exc: st.error(str(exc))

    with t5:
        stress_scenarios=pd.DataFrame([
            {"Scenario":"BASELINE","Receipt Delay Hours":0,"Payment Acceleration Hours":0,"Receipt Failure (%)":0,"Payment Shock (%)":0},
            {"Scenario":"RECEIPT DELAY","Receipt Delay Hours":4,"Payment Acceleration Hours":0,"Receipt Failure (%)":0,"Payment Shock (%)":0},
            {"Scenario":"COMBINED SEVERE","Receipt Delay Hours":8,"Payment Acceleration Hours":2,"Receipt Failure (%)":50,"Payment Shock (%)":10},
        ])
        st.download_button("Download stress scenario template",stress_scenarios.to_csv(index=False).encode(),"ulil_intraday_stress_scenarios_template.csv","text/csv")
        su=st.file_uploader("Upload stress scenarios",type=["csv"],key="ulil_intraday_stress_scenarios")
        if st.button("RUN INTRADAY LIQUIDITY STRESS",key="ulil_run_intraday_stress"):
            try:
                r=simulate_intraday_liquidity_stress(pd.read_csv(ru) if ru else receipt_rows,pd.read_csv(ro) if ro else opening,pd.read_csv(su) if su else stress_scenarios)
                st.metric("Worst entity/currency peak funding shortfall",f'{r["worst_peak_funding_shortfall"]:,.2f}')
                st.dataframe(r["scenario_summary"],use_container_width=True,hide_index=True)
                st.dataframe(r["detail"],use_container_width=True,hide_index=True)
                st.dataframe(r["events"],use_container_width=True,hide_index=True)
                st.caption(r["methodology"])
                st.download_button("Export stress results",r["detail"].to_csv(index=False).encode(),"ulil_intraday_stress_results.csv","text/csv")
            except (ValueError,TypeError,KeyError) as exc: st.error(str(exc))
