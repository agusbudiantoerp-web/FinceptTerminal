from __future__ import annotations

from datetime import date
import pandas as pd
import streamlit as st

from fund_general_ledger import (
    ACCOUNT_COLUMNS, JOURNAL_COLUMNS, validate_chart_of_accounts,
    validate_journal, build_trial_balance
)

APPROVAL_COLUMNS = ["Journal ID", "Prepared By", "Approved By", "Approval Status", "Evidence Ref"]
RECON_COLUMNS = ["Account Code", "Subledger Balance", "Reconciled By", "Evidence Ref", "Status"]
CHECK_COLUMNS = ["Control", "Owner", "Status", "Evidence Ref", "Notes"]


def validate_approvals(approvals: pd.DataFrame, journal: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    errors = []
    missing = [c for c in APPROVAL_COLUMNS if c not in approvals.columns]
    if missing:
        return pd.DataFrame(), [f"Missing approval columns: {', '.join(missing)}"]
    out = approvals[APPROVAL_COLUMNS].copy()
    for c in APPROVAL_COLUMNS:
        out[c] = out[c].fillna("").astype(str).str.strip()
    out["Approval Status"] = out["Approval Status"].str.upper()
    if out["Journal ID"].eq("").any() or out["Journal ID"].duplicated().any():
        errors.append("Approval register requires unique, non-empty Journal IDs.")
    if set(out["Journal ID"]) != set(journal["Journal ID"]):
        errors.append("Approval register must contain exactly one record for every journal ID.")
    if not out["Approval Status"].isin(["APPROVED", "PENDING", "REJECTED"]).all():
        errors.append("Approval Status must be APPROVED, PENDING or REJECTED.")
    if (out["Approval Status"] == "APPROVED").any():
        approved = out["Approval Status"].eq("APPROVED")
        if out.loc[approved, "Approved By"].eq("").any():
            errors.append("Approved journals require an Approved By value.")
        if out.loc[approved, "Prepared By"].eq(out.loc[approved, "Approved By"]).any():
            errors.append("Maker-checker control: preparer cannot approve their own journal.")
    return out, errors


def reconcile_subledgers(trial_balance: pd.DataFrame, reconciliations: pd.DataFrame, tolerance: float = 0.01) -> tuple[pd.DataFrame, list[str]]:
    missing = [c for c in RECON_COLUMNS if c not in reconciliations.columns]
    if missing:
        return pd.DataFrame(), [f"Missing reconciliation columns: {', '.join(missing)}"]
    out = reconciliations[RECON_COLUMNS].copy()
    out["Account Code"] = out["Account Code"].fillna("").astype(str).str.strip()
    out["Subledger Balance"] = pd.to_numeric(out["Subledger Balance"], errors="coerce")
    out["Reconciled By"] = out["Reconciled By"].fillna("").astype(str).str.strip()
    out["Evidence Ref"] = out["Evidence Ref"].fillna("").astype(str).str.strip()
    out["Status"] = out["Status"].fillna("").astype(str).str.upper().str.strip()
    if out["Account Code"].eq("").any() or out["Account Code"].duplicated().any():
        return out, ["Subledger reconciliation account codes must be unique and non-empty."]
    if out["Subledger Balance"].isna().any() or not out["Subledger Balance"].map(lambda x: pd.notna(x) and abs(x) < float("inf")).all():
        return out, ["Subledger balances must be finite numeric values."]
    ledger = trial_balance.set_index("Account Code")["Account Balance"]
    out["Ledger Balance"] = out["Account Code"].map(ledger)
    if out["Ledger Balance"].isna().any():
        return out, ["Reconciliation contains account codes absent from the trial balance."]
    out["Difference"] = out["Subledger Balance"] - out["Ledger Balance"]
    out["Reconciliation Result"] = out["Difference"].abs().le(tolerance).map({True: "MATCH", False: "BREAK"})
    out.loc[out["Status"] != "RECONCILED", "Reconciliation Result"] = "NOT SIGNED OFF"
    errors = []
    if out["Reconciled By"].eq("").any():
        errors.append("Every reconciliation requires a named preparer.")
    if out["Evidence Ref"].eq("").any():
        errors.append("Every reconciliation requires an evidence reference.")
    if not out["Status"].eq("RECONCILED").all():
        errors.append("All subledger accounts must be marked RECONCILED.")
    if not out["Reconciliation Result"].eq("MATCH").all():
        errors.append("One or more subledger balances do not match the ledger.")
    return out, errors


def validate_close_checklist(checks: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing = [c for c in CHECK_COLUMNS if c not in checks.columns]
    if missing:
        return pd.DataFrame(), [f"Missing close checklist columns: {', '.join(missing)}"]
    out = checks[CHECK_COLUMNS].copy()
    for c in CHECK_COLUMNS:
        out[c] = out[c].fillna("").astype(str).str.strip()
    out["Status"] = out["Status"].str.upper()
    errors = []
    if out["Control"].eq("").any() or out["Control"].duplicated().any():
        errors.append("Close control names must be unique and non-empty.")
    if not out["Status"].isin(["COMPLETE", "OPEN", "WAIVED"]).all():
        errors.append("Checklist status must be COMPLETE, OPEN or WAIVED.")
    waived = out["Status"].eq("WAIVED")
    if waived.any() and out.loc[waived, "Notes"].eq("").any():
        errors.append("Every waived control requires a documented rationale.")
    if out["Owner"].eq("").any():
        errors.append("Every close control requires an owner.")
    if out["Evidence Ref"].eq("").any():
        errors.append("Every close control requires an evidence reference.")
    if out["Status"].isin(["OPEN", "WAIVED"]).any():
        errors.append("All close controls must be COMPLETE; waived controls remain exceptions.")
    return out, errors


def fund_period_close_page() -> None:
    st.title("Fund Period Closing & Audit Control Center")
    st.caption("Close-readiness gate · maker-checker approvals · subledger reconciliation · evidence register")
    st.warning("Control checklist only. This does not legally lock accounting books, create an immutable audit log, or replace administrator/auditor sign-off.")
    with st.expander("1 · Ledger source data", expanded=True):
        coa_file = st.file_uploader("Chart of accounts CSV", type=["csv"], key="close_coa")
        journal_file = st.file_uploader("Journal lines CSV", type=["csv"], key="close_journal")
        coa_template = pd.DataFrame([
            ["1000", "Cash", "ASSET", "DEBIT"],
            ["2000", "Payables", "LIABILITY", "CREDIT"],
            ["3000", "Capital", "EQUITY", "CREDIT"],
            ["4000", "Income", "INCOME", "CREDIT"],
            ["5000", "Expense", "EXPENSE", "DEBIT"],
        ], columns=ACCOUNT_COLUMNS)
        journal_template = pd.DataFrame([
            ["OPEN-01", 1, date.today().isoformat(), "1000", "Opening cash", 100000, 0],
            ["OPEN-01", 2, date.today().isoformat(), "3000", "Opening capital", 0, 100000],
        ], columns=JOURNAL_COLUMNS)
        st.download_button("COA template", coa_template.to_csv(index=False), "period_close_coa.csv", "text/csv")
        st.download_button("Journal template", journal_template.to_csv(index=False), "period_close_journal.csv", "text/csv")
        accounts = pd.read_csv(coa_file) if coa_file else coa_template
        raw_journal = pd.read_csv(journal_file) if journal_file else journal_template
    coa, coa_errors = validate_chart_of_accounts(accounts)
    journal, journal_errors = validate_journal(raw_journal, coa) if not coa_errors else (pd.DataFrame(), ["Correct chart of accounts first."])
    for e in coa_errors + journal_errors:
        st.error(e)
    if coa_errors or journal_errors:
        st.stop()
    dates = pd.to_datetime(journal["Date"])
    period = st.date_input("Close period", value=(dates.min().date(), dates.max().date()), key="close_period")
    if not isinstance(period, tuple) or len(period) != 2:
        st.info("Select both a period start and end date.")
        st.stop()
    start, end = period
    if start > end:
        st.error("Period start must not be after period end.")
        st.stop()
    period_journal = journal[(journal["Date"] >= start) & (journal["Date"] <= end)].copy()
    as_of = st.date_input("Closing trial balance date", value=end, key="close_asof")
    tb = build_trial_balance(coa, journal, as_of)
    period_ids = set(period_journal["Journal ID"])
    st.subheader("2 · Journal maker-checker approval")
    approval_template = pd.DataFrame([[jid, "Preparer", "Approver", "PENDING", ""] for jid in sorted(period_ids)], columns=APPROVAL_COLUMNS)
    approval_file = st.file_uploader("Journal approval register CSV", type=["csv"], key="close_approvals")
    st.download_button("Approval register template", approval_template.to_csv(index=False), "period_close_approvals.csv", "text/csv")
    approvals_raw = pd.read_csv(approval_file) if approval_file else approval_template
    approvals, approval_errors = validate_approvals(approvals_raw, period_journal) if not period_journal.empty else (pd.DataFrame(columns=APPROVAL_COLUMNS), [])
    approved_count = int(approvals["Approval Status"].eq("APPROVED").sum()) if not approvals.empty else 0
    st.dataframe(approvals, use_container_width=True, hide_index=True)
    if approval_errors:
        for e in approval_errors: st.error(e)
    st.subheader("3 · Subledger reconciliations")
    recon_template = pd.DataFrame(columns=RECON_COLUMNS)
    recon_file = st.file_uploader("Subledger reconciliation CSV", type=["csv"], key="close_recon")
    st.download_button("Reconciliation template", recon_template.to_csv(index=False), "period_close_reconciliation.csv", "text/csv")
    if recon_file:
        recon, recon_errors = reconcile_subledgers(tb, pd.read_csv(recon_file))
    else:
        recon, recon_errors = pd.DataFrame(columns=RECON_COLUMNS + ["Ledger Balance", "Difference", "Reconciliation Result"]), ["Subledger reconciliation evidence has not been supplied."]
    st.dataframe(recon, use_container_width=True, hide_index=True)
    for e in recon_errors: st.warning(e)
    st.subheader("4 · Period close checklist")
    default_controls = [
        ["Bank and cash reconciliations", "", "OPEN", "", ""],
        ["Investment positions and pricing reviewed", "", "OPEN", "", ""],
        ["Accruals and expenses reviewed", "", "OPEN", "", ""],
        ["Corporate actions and income reconciled", "", "OPEN", "", ""],
        ["NAV and general ledger reconciled", "", "OPEN", "", ""],
        ["Journal approvals completed", "", "OPEN", "", ""],
        ["Management review and sign-off", "", "OPEN", "", ""],
    ]
    checklist_template = pd.DataFrame(default_controls, columns=CHECK_COLUMNS)
    checklist_file = st.file_uploader("Completed close checklist CSV", type=["csv"], key="close_checklist")
    st.download_button("Close checklist template", checklist_template.to_csv(index=False), "period_close_checklist.csv", "text/csv")
    checks_raw = pd.read_csv(checklist_file) if checklist_file else checklist_template
    checks, check_errors = validate_close_checklist(checks_raw)
    st.dataframe(checks, use_container_width=True, hide_index=True)
    for e in check_errors: st.warning(e)
    in_period = len(period_journal)
    journals = period_journal["Journal ID"].nunique()
    all_approved = not approvals.empty and not approval_errors and approved_count == journals
    close_ready = all_approved and not recon_errors and not check_errors
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Period journal lines", f"{in_period:,}")
    c2.metric("Journal IDs", f"{journals:,}")
    c3.metric("Approved journals", f"{approved_count:,}/{journals:,}")
    c4.metric("Close readiness", "READY" if close_ready else "BLOCKED")
    exceptions = []
    for e in approval_errors + recon_errors + check_errors:
        exceptions.append({"Control Area": "Approval / Reconciliation / Checklist", "Exception": e})
    if not close_ready and not exceptions:
        exceptions.append({"Control Area": "Approval", "Exception": "All journal IDs require approved maker-checker records."})
    exception_frame = pd.DataFrame(exceptions, columns=["Control Area", "Exception"])
    st.subheader("5 · Close exceptions and audit pack")
    st.dataframe(exception_frame, use_container_width=True, hide_index=True)
    st.download_button("Export period journal", period_journal.to_csv(index=False), "period_close_journal_extract.csv", "text/csv")
    st.download_button("Export closing trial balance", tb.to_csv(index=False), "period_close_trial_balance.csv", "text/csv")
    st.download_button("Export close exceptions", exception_frame.to_csv(index=False), "period_close_exceptions.csv", "text/csv")
    st.caption("A READY result means only that the supplied datasets passed these configured checks. Preserve original evidence, approvals and signed close packs in an independently controlled repository.")
