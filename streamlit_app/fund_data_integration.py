from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st


def apply_field_mapping(source: pd.DataFrame, mapping: dict[str, str], required_fields: list[str] | None = None) -> pd.DataFrame:
    """Map source headers into a canonical schema and report missing required fields."""
    if not mapping or any(not str(k).strip() or not str(v).strip() for k, v in mapping.items()):
        raise ValueError("Field mapping must contain non-empty source and canonical names.")
    if len(set(mapping.values())) != len(mapping.values()):
        raise ValueError("Canonical field names must be unique.")
    missing = [k for k in mapping if k not in source.columns]
    if missing:
        raise ValueError(f"Source columns not found: {', '.join(missing)}")
    out = source.rename(columns=mapping).copy()
    required_fields = required_fields or []
    absent = [c for c in required_fields if c not in out.columns]
    if absent:
        raise ValueError(f"Required canonical fields missing: {', '.join(absent)}")
    return out


def combine_institutional_sources(sources: dict[str, pd.DataFrame], source_field: str = "Source System") -> pd.DataFrame:
    """Append normalized source frames while preserving lineage."""
    if not sources:
        raise ValueError("At least one source dataset is required.")
    frames = []
    for name, frame in sources.items():
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"Source {name} is not a dataframe.")
        item = frame.copy()
        item[source_field] = str(name)
        frames.append(item)
    return pd.concat(frames, ignore_index=True, sort=False)


def build_audit_trail(events: pd.DataFrame, previous_hash: str = "GENESIS") -> pd.DataFrame:
    required = ["Event ID", "Timestamp", "Actor", "Action", "Object", "Details"]
    if not set(required).issubset(events.columns):
        raise ValueError(f"Audit events require: {', '.join(required)}")
    out = events[required].copy()
    for c in required:
        out[c] = out[c].fillna("").astype(str).str.strip()
    if out["Event ID"].eq("").any() or out["Event ID"].duplicated().any():
        raise ValueError("Audit Event IDs must be unique and non-empty.")
    if out[["Timestamp", "Actor", "Action", "Object"]].eq("").any().any():
        raise ValueError("Timestamp, actor, action and object are mandatory.")
    out = out.sort_values(["Timestamp", "Event ID"], kind="stable").reset_index(drop=True)
    prior = str(previous_hash)
    hashes = []
    for row in out.to_dict("records"):
        payload = json.dumps({"previous": prior, **row}, sort_keys=True, separators=(",", ":"))
        prior = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        hashes.append(prior)
    out["Previous Hash"] = [str(previous_hash)] + hashes[:-1] if hashes else []
    out["Event Hash"] = hashes
    return out


def assess_period_end_readiness(checks: pd.DataFrame, journal: pd.DataFrame | None = None, reconciliations: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    required = ["Control", "Owner", "Status", "Evidence Ref"]
    if not set(required).issubset(checks.columns):
        raise ValueError(f"Close checklist requires: {', '.join(required)}")
    out = checks[required].copy()
    for c in required:
        out[c] = out[c].fillna("").astype(str).str.strip()
    out["Status"] = out["Status"].str.upper()
    valid = {"COMPLETE", "PENDING", "FAILED", "NOT_APPLICABLE"}
    if out["Control"].eq("").any() or out["Control"].duplicated().any() or not out["Status"].isin(valid).all():
        raise ValueError("Close controls must be unique and use COMPLETE/PENDING/FAILED/NOT_APPLICABLE.")
    out["Evidence Status"] = np.where(out["Status"].eq("COMPLETE") & out["Evidence Ref"].eq(""), "MISSING_EVIDENCE", "OK")
    journal_pending = 0
    if journal is not None and not journal.empty and "Approval Status" in journal.columns:
        journal_pending = int(journal["Approval Status"].astype(str).str.upper().ne("APPROVED").sum())
    recon_breaks = 0
    if reconciliations is not None and not reconciliations.empty and "Status" in reconciliations.columns:
        recon_breaks = int(reconciliations["Status"].astype(str).str.upper().isin(["BREAK", "FAILED", "UNRECONCILED"]).sum())
    incomplete = int((~out["Status"].isin(["COMPLETE", "NOT_APPLICABLE"])).sum())
    missing_evidence = int(out["Evidence Status"].ne("OK").sum())
    summary = {"Controls": len(out), "Incomplete Controls": incomplete, "Missing Evidence": missing_evidence, "Unapproved Journals": journal_pending, "Reconciliation Breaks": recon_breaks, "Close Readiness": "READY_FOR_REVIEW" if not any([incomplete, missing_evidence, journal_pending, recon_breaks]) else "NOT_READY"}
    return out, summary


def fund_data_integration_page():
    st.title("Institutional Fund Data Integration & Close Governance")
    st.caption("Canonical mapping, source lineage, hash-linked audit log and period-end readiness. This workspace does not itself create immutable/WORM storage or external system connections.")
    tabs = st.tabs(["Field Mapping & Integration", "Audit Trail", "Period-End Readiness"])
    with tabs[0]:
        st.subheader("Source field mapping")
        src = st.data_editor(pd.DataFrame({"Investor Code": ["INV-01"], "Fund Code": ["FUND-A"], "Unit Balance": [125000.0]}), num_rows="dynamic", key="fdi_source")
        mapping_text = st.text_area("Mapping JSON (source column → canonical column)", '{"Investor Code":"Investor ID","Fund Code":"Fund","Unit Balance":"Units"}', key="fdi_mapping')
        if st.button("Apply field mapping", key="fdi_map_run"):
            try:
                mapping = json.loads(mapping_text)
                mapped = apply_field_mapping(src, mapping, ["Investor ID", "Fund", "Units"])
                mapped["Source System"] = "Manual Upload"
                st.dataframe(mapped, use_container_width=True)
                st.download_button("Download canonical dataset", mapped.to_csv(index=False), "canonical_fund_data.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
        st.markdown("**Source integration preview**")
        left = st.data_editor(pd.DataFrame({"Record ID": ["001"], "Amount": [100.0]}), num_rows="dynamic", key="fdi_left")
        right = st.data_editor(pd.DataFrame({"Record ID": ["002"], "Amount": [150.0]}), num_rows="dynamic", key="fdi_right")
        if st.button("Combine source datasets", key="fdi_combine"):
            combined = combine_institutional_sources({"Internal Ledger": left, "Administrator": right})
            st.dataframe(combined, use_container_width=True)
            st.download_button("Download integrated data", combined.to_csv(index=False), "integrated_fund_sources.csv", "text/csv")
    with tabs[1]:
        st.subheader("Hash-linked operational audit trail")
        events = st.data_editor(pd.DataFrame([{"Event ID":"EVT-001","Timestamp":datetime.now(timezone.utc).isoformat(timespec="seconds"),"Actor":"Operator","Action":"RECONCILE","Object":"FUND-A","Details":"Manual reconciliation completed"}]), num_rows="dynamic", key="fdi_events")
        previous = st.text_input("Previous chain hash", value="GENESIS", key="fdi_prev")
        if st.button("Build audit chain", key="fdi_audit_run"):
            try:
                trail = build_audit_trail(events, previous)
                st.dataframe(trail, use_container_width=True)
                st.download_button("Download audit trail CSV", trail.to_csv(index=False), "fund_operational_audit_trail.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
    with tabs[2]:
        st.subheader("Period-end close checklist")
        checklist = st.data_editor(pd.DataFrame([
            {"Control":"NAV reviewed","Owner":"Fund Controller","Status":"COMPLETE","Evidence Ref":"NAV-REVIEW-001"},
            {"Control":"Cash reconciled","Owner":"Treasury","Status":"PENDING","Evidence Ref":""},
            {"Control":"Fees accrued","Owner":"Fund Accounting","Status":"COMPLETE","Evidence Ref":"FEE-ACCRUAL-001"},
            {"Control":"Investor register reconciled","Owner":"Transfer Agency","Status":"COMPLETE","Evidence Ref":"TA-REC-001"},
        ]), num_rows="dynamic", key="fdi_close")
        journals = st.data_editor(pd.DataFrame({"Journal ID":["J-001"],"Approval Status":["APPROVED"]}), num_rows="dynamic", key="fdi_journals")
        recons = st.data_editor(pd.DataFrame({"Control":["Cash"],"Status":["MATCHED"]}), num_rows="dynamic", key="fdi_recons")
        if st.button("Assess period-end readiness", key="fdi_close_run"):
            try:
                result, summary = assess_period_end_readiness(checklist, journals, recons)
                cols = st.columns(4)
                cols[0].metric("Controls", summary["Controls"])
                cols[1].metric("Incomplete", summary["Incomplete Controls"])
                cols[2].metric("Missing Evidence", summary["Missing Evidence"])
                cols[3].metric("Unapproved Journals", summary["Unapproved Journals"])
                st.metric("Close readiness", summary["Close Readiness"])
                st.dataframe(result, use_container_width=True)
                st.json(summary)
                st.download_button("Download close checklist", result.to_csv(index=False), "fund_period_end_readiness.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
