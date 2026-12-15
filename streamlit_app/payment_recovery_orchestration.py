from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

PAYMENT_FIELDS = [
    "Payment ID", "Transaction ID", "Entity", "Currency", "Counterparty", "Amount",
    "Due At", "Payment Status", "Attempt Count", "Max Attempts", "Next Retry At",
    "Retry Window End", "Idempotency Key", "Recovery Route",
]
RAIL_FIELDS = [
    "Transaction ID", "Payment ID", "Entity", "Currency", "Counterparty",
    "Amount", "Observed At", "Rail Status",
]
RETRYABLE = {"FAILED", "REJECTED", "RETURNED", "TIMEOUT"}
TERMINAL = {"SETTLED", "CANCELLED", "CANCELED"}


def _required_frame(frame: pd.DataFrame, fields: list[str], label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
        raise ValueError(f"{label} must be a non-empty DataFrame with unique columns.")
    missing = [c for c in fields if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing required fields: " + ", ".join(missing))
    d = frame[fields].copy()
    return d


def orchestrate_payment_recovery(payments: pd.DataFrame, rail: pd.DataFrame, as_of=None) -> dict:
    """Reconcile expected payments to rail observations and create a gated retry plan; never sends payments."""
    p = _required_frame(payments, PAYMENT_FIELDS, "Payments")
    r = _required_frame(rail, RAIL_FIELDS, "Rail observations")
    p_text = ["Payment ID", "Transaction ID", "Entity", "Currency", "Counterparty",
              "Payment Status", "Idempotency Key", "Recovery Route"]
    r_text = ["Transaction ID", "Payment ID", "Entity", "Currency", "Counterparty", "Rail Status"]
    for df, fields, label in [(p, p_text, "Payments"), (r, r_text, "Rail observations")]:
        for col in fields:
            df[col] = df[col].fillna("").astype(str).str.strip().str.upper()
            if df[col].eq("").any():
                raise ValueError(f"{label}: {col} cannot be blank.")
    for col in ["Payment ID", "Transaction ID", "Entity", "Currency", "Counterparty"]:
        p[col] = p[col].str.upper()
        r[col] = r[col].str.upper()
    if p["Payment ID"].duplicated().any() or p["Transaction ID"].duplicated().any():
        raise ValueError("Payment ID and current Transaction ID must each be unique.")
    if r["Transaction ID"].duplicated().any():
        raise ValueError("Rail Transaction ID must be unique.")
    if p["Idempotency Key"].duplicated().any():
        raise ValueError("Idempotency Key must be unique across payment instructions.")
    for col in ["Amount", "Attempt Count", "Max Attempts"]:
        p[col] = pd.to_numeric(p[col], errors="coerce")
    r["Amount"] = pd.to_numeric(r["Amount"], errors="coerce")
    if p[["Amount", "Attempt Count", "Max Attempts"]].isna().any().any() or r["Amount"].isna().any():
        raise ValueError("Amounts and attempt counters must be numeric.")
    if not np.isfinite(p[["Amount", "Attempt Count", "Max Attempts"]].to_numpy(float)).all() or not np.isfinite(r["Amount"].to_numpy(float)).all():
        raise ValueError("Amounts and attempt counters must be finite.")
    if (p["Amount"] <= 0).any() or (r["Amount"] < 0).any():
        raise ValueError("Payment amount must be positive and rail amount non-negative.")
    if (p["Attempt Count"] < 0).any() or (p["Max Attempts"] < 1).any() or (p["Attempt Count"] % 1 != 0).any() or (p["Max Attempts"] % 1 != 0).any():
        raise ValueError("Attempt Count must be a non-negative integer and Max Attempts a positive integer.")
    p["Attempt Count"] = p["Attempt Count"].astype(int)
    p["Max Attempts"] = p["Max Attempts"].astype(int)
    for col in ["Due At", "Next Retry At", "Retry Window End"]:
        p[col] = pd.to_datetime(p[col], errors="coerce")
    r["Observed At"] = pd.to_datetime(r["Observed At"], errors="coerce")
    if p[["Due At", "Retry Window End"]].isna().any().any() or r["Observed At"].isna().any():
        raise ValueError("Due At, Retry Window End and Observed At must be valid timestamps.")
    if (p["Retry Window End"] < p["Due At"]).any():
        raise ValueError("Retry Window End cannot be earlier than Due At.")
    if (p["Next Retry At"].notna() & (p["Next Retry At"] < p["Due At"])).any():
        raise ValueError("Next Retry At cannot be earlier than Due At.")
    if not p["Payment Status"].isin(RETRYABLE | TERMINAL | {"PENDING", "PROCESSING"}).all():
        raise ValueError("Unsupported Payment Status.")
    if not r["Rail Status"].isin(RETRYABLE | TERMINAL | {"PENDING", "PROCESSING", "UNKNOWN"}).all():
        raise ValueError("Unsupported Rail Status.")
    now = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now()
    if pd.isna(now):
        raise ValueError("as_of must be a valid timestamp.")
    joined = p.merge(r, on="Transaction ID", how="outer", suffixes=("_Expected", "_Rail"), indicator=True)
    rows = []
    for _, x in joined.iterrows():
        if x["_merge"] == "left_only":
            status, reason = "MISSING_AT_RAIL", "Expected transaction not present in supplied rail file."
            vals = {k: x.get(k) for k in ["Payment ID_Expected", "Entity_Expected", "Currency_Expected", "Counterparty_Expected", "Amount_Expected", "Payment Status"]}
        elif x["_merge"] == "right_only":
            status, reason = "UNEXPECTED_AT_RAIL", "Rail transaction has no matching expected transaction."
            vals = {k: x.get(k) for k in ["Payment ID_Rail", "Entity_Rail", "Currency_Rail", "Counterparty_Rail", "Amount_Rail", "Rail Status"]}
        else:
            breaks = []
            for field in ["Payment ID", "Entity", "Currency", "Counterparty"]:
                if x[f"{field}_Expected"] != x[f"{field}_Rail"]:
                    breaks.append(field)
            if not np.isclose(x["Amount_Expected"], x["Amount_Rail"], rtol=0, atol=0.01):
                breaks.append("Amount")
            if breaks:
                status, reason = "IDENTITY_OR_AMOUNT_BREAK", "Mismatch: " + ", ".join(breaks)
            elif x["Payment Status"] != x["Rail Status"]:
                status, reason = "STATUS_MISMATCH", f'Expected {x["Payment Status"]}; rail reports {x["Rail Status"]}.'
            else:
                status, reason = "MATCHED", "Expected transaction and rail observation match."
            vals = {k: x.get(k) for k in ["Payment ID_Expected", "Entity_Expected", "Currency_Expected", "Counterparty_Expected", "Amount_Expected", "Payment Status", "Rail Status"]}
        rows.append({"Transaction ID": x["Transaction ID"], "Reconciliation Status": status,
                     "Exception": reason, **vals})
    reconciliation = pd.DataFrame(rows)
    plans = []
    for _, x in p.iterrows():
        rail_row = r.loc[r["Transaction ID"].eq(x["Transaction ID"])]
        observed_status = rail_row.iloc[0]["Rail Status"] if not rail_row.empty else "NOT_OBSERVED"
        gates = []
        if x["Payment Status"] in TERMINAL or observed_status in TERMINAL:
            gates.append("TERMINAL_STATUS")
        if x["Payment Status"] not in RETRYABLE or observed_status not in (RETRYABLE | {"NOT_OBSERVED"}):
            gates.append("NOT_RETRYABLE")
        if x["Attempt Count"] >= x["Max Attempts"]:
            gates.append("MAX_ATTEMPTS_REACHED")
        if pd.isna(x["Next Retry At"]):
            gates.append("RETRY_TIME_NOT_SET")
        elif x["Next Retry At"] > now:
            gates.append("RETRY_NOT_YET_DUE")
        if x["Retry Window End"] < now:
            gates.append("RETRY_WINDOW_EXPIRED")
        if x["Idempotency Key"] in set(p.loc[p["Payment ID"] != x["Payment ID"], "Idempotency Key"]):
            gates.append("DUPLICATE_IDEMPOTENCY_KEY")
        eligible = not gates
        plans.append({"Payment ID": x["Payment ID"], "Transaction ID": x["Transaction ID"],
                      "Entity": x["Entity"], "Currency": x["Currency"], "Counterparty": x["Counterparty"],
                      "Amount": x["Amount"], "Current Attempt": int(x["Attempt Count"]),
                      "Proposed Attempt": int(x["Attempt Count"] + 1),
                      "Proposed Retry At": x["Next Retry At"] if eligible else pd.NaT,
                      "Idempotency Key": x["Idempotency Key"], "Recovery Route": x["Recovery Route"],
                      "Observed Rail Status": observed_status, "Retry Eligible": eligible,
                      "Blocked By": "; ".join(gates) if gates else ""})
    retry_plan = pd.DataFrame(plans)
    summary = {"payments": int(len(p)), "rail_observations": int(len(r)),
               "matched": int(reconciliation["Reconciliation Status"].eq("MATCHED").sum()),
               "reconciliation_exceptions": int((~reconciliation["Reconciliation Status"].eq("MATCHED")).sum()),
               "retry_eligible": int(retry_plan["Retry Eligible"].sum()),
               "retry_blocked": int((~retry_plan["Retry Eligible"]).sum()),
               "retry_amount": float(retry_plan.loc[retry_plan["Retry Eligible"], "Amount"].sum())}
    return {"reconciliation": reconciliation, "retry_plan": retry_plan, "summary": summary}


def payment_recovery_orchestration_page() -> None:
    st.title("Payment Recovery Orchestration & Settlement Retry")
    st.caption("Reconciles expected payments with supplied rail observations and builds a gated retry proposal. No payment is transmitted, retried or released.")
    payments_sample = pd.DataFrame([{
        "Payment ID":"PAY-1001","Transaction ID":"TX-1001","Entity":"FUND-A","Currency":"USD",
        "Counterparty":"BANK-A","Amount":125000,"Due At":"2026-12-15 09:00",
        "Payment Status":"FAILED","Attempt Count":1,"Max Attempts":3,
        "Next Retry At":"2026-12-15 09:30","Retry Window End":"2026-12-15 16:00",
        "Idempotency Key":"IDEM-PAY-1001","Recovery Route":"SAME_RAIL_REPAIR"
    }])
    rail_sample = pd.DataFrame([{
        "Transaction ID":"TX-1001","Payment ID":"PAY-1001","Entity":"FUND-A","Currency":"USD",
        "Counterparty":"BANK-A","Amount":125000,"Observed At":"2026-12-15 09:05","Rail Status":"FAILED"
    }])
    a,b = st.columns(2)
    a.download_button("Download expected payments template", payments_sample.to_csv(index=False).encode(), "ulil_expected_payments.csv", "text/csv")
    b.download_button("Download rail observations template", rail_sample.to_csv(index=False).encode(), "ulil_rail_observations.csv", "text/csv")
    up1 = st.file_uploader("Expected payment instructions", type=["csv"], key="payment_recovery_expected")
    up2 = st.file_uploader("Bank / payment-rail observations", type=["csv"], key="payment_recovery_rail")
    as_of = st.text_input("Analysis timestamp (optional)", key="payment_recovery_asof")
    if st.button("RECONCILE & BUILD RETRY PLAN", type="primary", key="run_payment_recovery"):
        try:
            result = orchestrate_payment_recovery(pd.read_csv(up1) if up1 else payments_sample,
                                                  pd.read_csv(up2) if up2 else rail_sample,
                                                  as_of.strip() or None)
            m = result["summary"]
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("Payments", m["payments"])
            c2.metric("Matched", m["matched"])
            c3.metric("Exceptions", m["reconciliation_exceptions"])
            c4.metric("Retry eligible", m["retry_eligible"])
            c5.metric("Proposed retry amount", f'{m["retry_amount"]:,.2f}')
            t1,t2 = st.tabs(["Failed transaction reconciliation","Retry proposal & controls"])
            with t1:
                st.dataframe(result["reconciliation"], use_container_width=True, hide_index=True)
                st.download_button("Export reconciliation", result["reconciliation"].to_csv(index=False).encode(), "ulil_payment_reconciliation.csv", "text/csv")
            with t2:
                st.dataframe(result["retry_plan"], use_container_width=True, hide_index=True)
                st.download_button("Export retry proposal", result["retry_plan"].to_csv(index=False).encode(), "ulil_payment_retry_proposal.csv", "text/csv")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            st.error(str(exc))
