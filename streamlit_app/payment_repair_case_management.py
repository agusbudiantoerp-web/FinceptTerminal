from __future__ import annotations

import pandas as pd
import streamlit as st

CASE_FIELDS = ["Case ID", "Message ID", "Transaction ID", "Entity", "Currency", "Counterparty", "Exception Type", "Reason Code", "Amount", "Opened At", "SLA Due", "Owner", "Priority", "Status", "Proposed Repair", "Evidence Reference"]
EVENT_FIELDS = ["Event ID", "Case ID", "Event At", "Action", "Actor", "Actor Role", "Evidence Reference", "Approval By"]
TERMINAL = {"RESOLVED", "CLOSED", "REJECTED"}
TRANSITIONS = {
    "OPEN": {"INVESTIGATING", "CANCELLED"},
    "INVESTIGATING": {"REPAIR_PROPOSED", "PENDING_APPROVAL", "RESOLVED", "CANCELLED"},
    "REPAIR_PROPOSED": {"PENDING_APPROVAL", "INVESTIGATING", "CANCELLED"},
    "PENDING_APPROVAL": {"APPROVED", "REJECTED", "INVESTIGATING"},
    "APPROVED": {"RESUBMISSION_READY", "RESOLVED"},
    "RESUBMISSION_READY": {"RESOLVED"},
    "REJECTED": set(), "RESOLVED": {"CLOSED"}, "CLOSED": set(), "CANCELLED": set(),
}


def _required_frame(rows, fields, label):
    frame = pd.DataFrame(rows or [])
    missing = [name for name in fields if name not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {', '.join(missing)}")
    return frame[fields].copy()


def analyze_payment_repair_cases(cases, events=None, as_of=None):
    """Build an auditable repair queue; approval never triggers a payment transmission."""
    case_df = _required_frame(cases, CASE_FIELDS, "Case register")
    event_df = _required_frame(events or [], EVENT_FIELDS, "Case event register") if events is not None else pd.DataFrame(columns=EVENT_FIELDS)
    if case_df.empty:
        return {"cases": pd.DataFrame(), "event_audit": event_df, "summary": pd.DataFrame()}
    for col in ["Case ID", "Message ID", "Transaction ID", "Entity", "Currency", "Counterparty", "Owner"]:
        case_df[col] = case_df[col].fillna("").astype(str).str.strip()
        if case_df[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    if case_df["Case ID"].duplicated().any():
        raise ValueError("Case ID values must be unique.")
    if event_df["Event ID"].fillna("").astype(str).str.strip().eq("").any() or event_df["Event ID"].duplicated().any():
        if not event_df.empty:
            raise ValueError("Event ID must be present and unique.")
    if not event_df.empty and not event_df["Case ID"].isin(case_df["Case ID"]).all():
        raise ValueError("Every event must reference an existing Case ID.")
    case_df["Currency"] = case_df["Currency"].str.upper()
    case_df["Amount"] = pd.to_numeric(case_df["Amount"], errors="coerce")
    if case_df["Amount"].isna().any() or (~case_df["Amount"].map(lambda x: pd.notna(x) and abs(float(x)) != float("inf"))).any() or (case_df["Amount"] < 0).any():
        raise ValueError("Amount must be finite and non-negative.")
    case_df["Priority"] = case_df["Priority"].fillna("").astype(str).str.upper()
    if not case_df["Priority"].isin(["CRITICAL", "HIGH", "MEDIUM", "LOW"]).all():
        raise ValueError("Priority must be CRITICAL, HIGH, MEDIUM or LOW.")
    case_df["Status"] = case_df["Status"].fillna("").astype(str).str.upper()
    if not case_df["Status"].isin(set(TRANSITIONS) | {"CANCELLED"}).all():
        raise ValueError("Unsupported case status.")
    opened = pd.to_datetime(case_df["Opened At"], errors="coerce", utc=True)
    due = pd.to_datetime(case_df["SLA Due"], errors="coerce", utc=True)
    if opened.isna().any() or due.isna().any():
        raise ValueError("Opened At and SLA Due must be valid timestamps.")
    if (due < opened).any():
        raise ValueError("SLA Due cannot precede Opened At.")
    current = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    current = current.tz_convert("UTC")
    if not event_df.empty:
        event_df["Event ID"] = event_df["Event ID"].fillna("").astype(str).str.strip()
        event_df["Case ID"] = event_df["Case ID"].fillna("").astype(str).str.strip()
        event_df["Action"] = event_df["Action"].fillna("").astype(str).str.upper()
        event_df["Actor"] = event_df["Actor"].fillna("").astype(str).str.strip()
        event_df["Actor Role"] = event_df["Actor Role"].fillna("").astype(str).str.upper()
        event_df["Evidence Reference"] = event_df["Evidence Reference"].fillna("").astype(str).str.strip()
        event_df["Approval By"] = event_df["Approval By"].fillna("").astype(str).str.strip()
        event_df["_at"] = pd.to_datetime(event_df["Event At"], errors="coerce", utc=True)
        if event_df["_at"].isna().any() or event_df["Actor"].eq("").any():
            raise ValueError("Events require valid Event At and Actor.")
    audit_rows = []
    enriched = []
    for idx, case in case_df.iterrows():
        cid = case["Case ID"]
        history = event_df[event_df["Case ID"] == cid].sort_values("_at", kind="stable") if not event_df.empty else event_df
        state = "OPEN"
        last_actor = ""
        approval_valid = True
        for _, ev in history.iterrows():
            action = ev["Action"]
            target = action if action in (set(TRANSITIONS) | {"CANCELLED"}) else ""
            if not target or target not in TRANSITIONS.get(state, set()):
                audit_rows.append({"Case ID": cid, "Event ID": ev["Event ID"], "Control Result": "INVALID_TRANSITION", "Detail": f"{state} -> {action}"})
                approval_valid = False
                continue
            if target == "APPROVED":
                approver = ev["Approval By"] or ev["Actor"]
                maker = last_actor or str(case["Owner"])
                if not ev["Evidence Reference"] or not approver or approver == maker:
                    audit_rows.append({"Case ID": cid, "Event ID": ev["Event ID"], "Control Result": "MAKER_CHECKER_OR_EVIDENCE_BREAK", "Detail": "Approval requires evidence and an approver different from the proposer/owner."})
                    approval_valid = False
                    continue
            state = target
            last_actor = ev["Actor"]
            audit_rows.append({"Case ID": cid, "Event ID": ev["Event ID"], "Control Result": "VALID", "Detail": f"State changed to {state}"})
        if str(case["Status"]).upper() != state:
            audit_rows.append({"Case ID": cid, "Event ID": "", "Control Result": "REGISTER_EVENT_STATE_MISMATCH", "Detail": f"Register={case['Status']}; event-derived={state}"})
            approval_valid = False
        is_overdue = current > due.iloc[idx] and state not in TERMINAL and state != "CANCELLED"
        enriched.append({**case.to_dict(), "Current State": state, "SLA Overdue": bool(is_overdue), "Hours to SLA": round((due.iloc[idx] - current).total_seconds()/3600, 2), "Approval Controls Passed": bool(approval_valid), "Actionable": bool(state == "RESUBMISSION_READY" and approval_valid)})
    result = pd.DataFrame(enriched)
    summary = result.groupby(["Entity", "Currency", "Priority", "Current State"], dropna=False).agg(**{"Case Count": ("Case ID", "count"), "Open Amount": ("Amount", "sum"), "SLA Overdue": ("SLA Overdue", "sum")}).reset_index()
    return {"cases": result, "event_audit": pd.DataFrame(audit_rows, columns=["Case ID", "Event ID", "Control Result", "Detail"]), "summary": summary}


def payment_repair_case_page():
    st.title("Payment Repair Queue & Exception Case Management")
    st.caption("Exception ownership, repair proposals, maker-checker approval, SLA monitoring and evidence audit.")
    st.warning("Approval only marks a case as ready for controlled downstream handling. No payment is edited, transmitted, retried or released by this module.")
    cases_file = st.file_uploader("Payment exception case register CSV", type=["csv"], key="repair_cases")
    events_file = st.file_uploader("Case event / approval audit CSV", type=["csv"], key="repair_events")
    st.download_button("Case register template", pd.DataFrame(columns=CASE_FIELDS).to_csv(index=False).encode(), "payment_repair_cases_template.csv", "text/csv")
    st.download_button("Event register template", pd.DataFrame(columns=EVENT_FIELDS).to_csv(index=False).encode(), "payment_repair_events_template.csv", "text/csv")
    if cases_file:
        try:
            data = analyze_payment_repair_cases(pd.read_csv(cases_file).to_dict("records"), pd.read_csv(events_file).to_dict("records") if events_file else None)
            df = data["cases"]
            cols = st.columns(4)
            cols[0].metric("Cases", len(df))
            cols[1].metric("SLA overdue", int(df["SLA Overdue"].sum()))
            cols[2].metric("Pending approval", int((df["Current State"] == "PENDING_APPROVAL").sum()))
            cols[3].metric("Ready for controlled handling", int(df["Actionable"].sum()))
            t1, t2, t3 = st.tabs(["Case queue", "Entity & currency summary", "Audit"])
            with t1:
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.download_button("Download case queue", df.to_csv(index=False).encode(), "payment_repair_queue.csv", "text/csv")
            with t2:
                st.dataframe(data["summary"], use_container_width=True, hide_index=True)
                st.download_button("Download summary", data["summary"].to_csv(index=False).encode(), "payment_repair_summary.csv", "text/csv")
            with t3:
                st.dataframe(data["event_audit"], use_container_width=True, hide_index=True)
                st.download_button("Download event audit", data["event_audit"].to_csv(index=False).encode(), "payment_repair_event_audit.csv", "text/csv")
        except Exception as exc:
            st.error(str(exc))
