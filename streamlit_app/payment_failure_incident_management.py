from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = [
    "Incident ID", "Obligation ID", "Entity", "Currency", "Counterparty",
    "Failure Type", "Detected At", "Severity", "Amount", "Status",
    "Owner", "Next Action", "Response Due", "Resolution", "Resolved At",
]


def analyze_payment_failure_incidents(incidents: pd.DataFrame, as_of=None) -> dict:
    """Operational incident register with explicit counterparty and SLA-based escalation."""
    if not isinstance(incidents, pd.DataFrame) or incidents.empty or incidents.columns.has_duplicates:
        raise ValueError("Incidents must be a non-empty DataFrame with unique columns.")
    missing = [c for c in REQUIRED if c not in incidents.columns]
    if missing:
        raise ValueError("Incidents missing required fields: " + ", ".join(missing))
    d = incidents[REQUIRED].copy()
    text_fields = ["Incident ID", "Obligation ID", "Entity", "Currency", "Counterparty",
                   "Failure Type", "Severity", "Status", "Owner", "Next Action"]
    for col in text_fields:
        d[col] = d[col].fillna("").astype(str).str.strip()
        if d[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    d["Incident ID"] = d["Incident ID"].str.upper()
    d["Obligation ID"] = d["Obligation ID"].str.upper()
    d["Entity"] = d["Entity"].str.upper()
    d["Currency"] = d["Currency"].str.upper()
    d["Severity"] = d["Severity"].str.upper()
    d["Status"] = d["Status"].str.upper()
    d["Counterparty"] = d["Counterparty"].str.upper()
    if d["Incident ID"].duplicated().any():
        raise ValueError("Incident IDs must be unique.")
    if not d["Severity"].isin({"CRITICAL", "HIGH", "MEDIUM", "LOW"}).all():
        raise ValueError("Severity must be CRITICAL, HIGH, MEDIUM or LOW.")
    if not d["Status"].isin({"OPEN", "INVESTIGATING", "ESCALATED", "RECOVERY", "RESOLVED", "CLOSED"}).all():
        raise ValueError("Status must be OPEN, INVESTIGATING, ESCALATED, RECOVERY, RESOLVED or CLOSED.")
    d["Amount"] = pd.to_numeric(d["Amount"], errors="coerce")
    if d["Amount"].isna().any() or not np.isfinite(d["Amount"].to_numpy(float)).all() or (d["Amount"] < 0).any():
        raise ValueError("Incident amount must be a finite non-negative number.")
    d["Detected At"] = pd.to_datetime(d["Detected At"], errors="coerce")
    d["Response Due"] = pd.to_datetime(d["Response Due"], errors="coerce")
    d["Resolved At"] = pd.to_datetime(d["Resolved At"], errors="coerce")
    if d[["Detected At", "Response Due"]].isna().any().any():
        raise ValueError("Detected At and Response Due must be valid timestamps.")
    if (d["Response Due"] < d["Detected At"]).any():
        raise ValueError("Response Due cannot be earlier than Detected At.")
    if (d["Resolved At"].notna() & (d["Resolved At"] < d["Detected At"])).any():
        raise ValueError("Resolved At cannot be earlier than Detected At.")
    now = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now()
    if pd.isna(now):
        raise ValueError("as_of must be a valid timestamp.")
    active = ~d["Status"].isin({"RESOLVED", "CLOSED"})
    d["Age (Hours)"] = ((now - d["Detected At"]).dt.total_seconds() / 3600).clip(lower=0)
    d["SLA Breached"] = active & (d["Response Due"] < now)
    d["Escalation Required"] = active & (d["SLA Breached"] | d["Severity"].isin({"CRITICAL", "HIGH"}))
    d["Operational State"] = np.select(
        [~active, d["Escalation Required"], d["Status"].eq("RECOVERY"), d["Status"].eq("INVESTIGATING")],
        ["CLOSED", "ESCALATE", "RECOVERY IN PROGRESS", "UNDER INVESTIGATION"],
        default="MONITOR",
    )
    d["Hours To Response Due"] = ((d["Response Due"] - now).dt.total_seconds() / 3600)
    open_rows = d[active]
    counterparty = (open_rows.groupby(["Entity", "Currency", "Counterparty"], as_index=False)
                    .agg(**{"Open Incidents": ("Incident ID", "count"),
                            "Open Amount": ("Amount", "sum"),
                            "SLA Breaches": ("SLA Breached", "sum"),
                            "Escalations": ("Escalation Required", "sum")}))
    summary = {
        "incident_count": int(len(d)),
        "open_count": int(active.sum()),
        "resolved_count": int((~active).sum()),
        "sla_breaches": int(d["SLA Breached"].sum()),
        "escalation_required": int(d["Escalation Required"].sum()),
        "open_amount": float(open_rows["Amount"].sum()),
        "critical_open": int((active & d["Severity"].eq("CRITICAL")).sum()),
    }
    d["_Severity Rank"] = d["Severity"].map({"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3})
    ordered = d.sort_values(["Escalation Required", "_Severity Rank", "Response Due"],
                            ascending=[False, True, True], kind="stable").drop(columns=["_Severity Rank"])
    return {"incidents": ordered,
            "counterparty_exposure": counterparty, "summary": summary}


def payment_failure_incident_management_page() -> None:
    st.title("Liquidity Incident Management & Payment Failure Recovery")
    st.caption("Incident triage, SLA escalation, named ownership and recovery tracking. This is a user-maintained operational register, not a live payment-rail status feed.")
    sample = pd.DataFrame([
        {"Incident ID":"INC-001","Obligation ID":"PAY-1001","Entity":"FUND-A","Currency":"USD","Counterparty":"BANK-A",
         "Failure Type":"PAYMENT REJECTED","Detected At":"2026-12-15 09:00","Severity":"CRITICAL","Amount":125000,
         "Status":"OPEN","Owner":"TREASURY OPS","Next Action":"Confirm reject reason and arrange alternate settlement",
         "Response Due":"2026-12-15 09:30","Resolution":"","Resolved At":""},
        {"Incident ID":"INC-002","Obligation ID":"PAY-1002","Entity":"FUND-B","Currency":"IDR","Counterparty":"BANK-B",
         "Failure Type":"SETTLEMENT DELAY","Detected At":"2026-12-15 08:00","Severity":"HIGH","Amount":250000000,
         "Status":"RECOVERY","Owner":"PAYMENTS TEAM","Next Action":"Obtain revised settlement ETA and confirm liquidity",
         "Response Due":"2026-12-15 10:00","Resolution":"","Resolved At":""},
    ])
    st.download_button("Download incident register template", sample.to_csv(index=False).encode(), "ulil_payment_failure_incident_template.csv", "text/csv")
    upload = st.file_uploader("Upload payment failure incident register", type=["csv"], key="payment_failure_incidents")
    as_of = st.text_input("Analysis timestamp (optional; blank = current system time)", value="", key="payment_incident_as_of")
    if st.button("ANALYZE INCIDENTS & ESCALATIONS", type="primary", key="analyze_payment_incidents"):
        try:
            frame = pd.read_csv(upload) if upload else sample
            result = analyze_payment_failure_incidents(frame, as_of.strip() or None)
            m = result["summary"]
            a,b,c,d,e = st.columns(5)
            a.metric("Open incidents", m["open_count"])
            b.metric("SLA breaches", m["sla_breaches"])
            c.metric("Escalations", m["escalation_required"])
            d.metric("Open amount", f'{m["open_amount"]:,.2f}')
            e.metric("Critical open", m["critical_open"])
            t1,t2 = st.tabs(["Incident command queue","Counterparty exposure"])
            with t1:
                st.dataframe(result["incidents"], use_container_width=True, hide_index=True)
                st.download_button("Export incident queue", result["incidents"].to_csv(index=False).encode(), "ulil_payment_failure_incident_queue.csv", "text/csv")
            with t2:
                st.dataframe(result["counterparty_exposure"], use_container_width=True, hide_index=True)
                st.download_button("Export counterparty exposure", result["counterparty_exposure"].to_csv(index=False).encode(), "ulil_payment_failure_counterparty_exposure.csv", "text/csv")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            st.error(str(exc))
