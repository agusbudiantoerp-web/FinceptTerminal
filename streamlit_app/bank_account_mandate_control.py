from __future__ import annotations

from datetime import date
import math
import pandas as pd
import streamlit as st

ACCOUNT_COLUMNS = ["Account ID", "Legal Entity", "Bank Name", "Currency", "Account Status", "Effective From", "Effective To"]
MANDATE_COLUMNS = ["Account ID", "Signatory ID", "Signatory Name", "Approval Role", "Approval Limit", "Currency", "Valid From", "Valid To", "Mandate Status", "KYC Verified", "Board Approval Reference"]
PAYMENT_COLUMNS = ["Payment ID", "Account ID", "Beneficiary", "Currency", "Amount", "Value Date", "Approval Policy", "Maker Signatory ID", "Checker Signatory ID", "Payment Status"]


def _text(value):
    return "" if value is None or pd.isna(value) else str(value).strip()


def _date(value):
    if value is None or pd.isna(value) or _text(value) == "":
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed.date()


def _number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def evaluate_bank_account_mandates(accounts: pd.DataFrame, mandates: pd.DataFrame, payments: pd.DataFrame, as_of=None):
    """Evaluate account and signatory controls for payment requests; never initiates payments."""
    as_of = pd.to_datetime(as_of or date.today()).date()
    frames = [accounts.copy() if accounts is not None else pd.DataFrame(),
              mandates.copy() if mandates is not None else pd.DataFrame(),
              payments.copy() if payments is not None else pd.DataFrame()]
    for frame, columns in zip(frames, [ACCOUNT_COLUMNS, MANDATE_COLUMNS, PAYMENT_COLUMNS]):
        for col in columns:
            if col not in frame.columns:
                frame[col] = None
    a, m, p = frames
    exceptions = []
    for label, frame, key in [("ACCOUNT", a, "Account ID"), ("MANDATE", m, "Signatory ID"), ("PAYMENT", p, "Payment ID")]:
        ids = frame[key].dropna().astype(str).str.strip()
        duplicates = set(ids[ids.duplicated(keep=False)])
        for item in sorted(duplicates):
            exceptions.append({"Record Type": label, "Record ID": item, "Reason": f"DUPLICATE_{key.upper().replace(' ', '_')}"})
    account_ids = a["Account ID"].dropna().astype(str).str.strip()
    duplicate_accounts = set(account_ids[account_ids.duplicated(keep=False)])
    mandate_ids = m["Signatory ID"].dropna().astype(str).str.strip()
    duplicate_signatories = set(mandate_ids[mandate_ids.duplicated(keep=False)])
    payment_ids = p["Payment ID"].dropna().astype(str).str.strip()
    duplicate_payments = set(payment_ids[payment_ids.duplicated(keep=False)])
    account_map = {}
    for _, row in a.iterrows():
        key = _text(row["Account ID"])
        if key and key not in duplicate_accounts:
            account_map[key] = row
    mandate_map = {}
    for _, row in m.iterrows():
        key = _text(row["Signatory ID"])
        if key and key not in duplicate_signatories:
            mandate_map.setdefault(key, []).append(row)

    results = []
    for _, row in p.iterrows():
        pid, account_id = _text(row["Payment ID"]), _text(row["Account ID"])
        currency, beneficiary = _text(row["Currency"]).upper(), _text(row["Beneficiary"])
        amount, value_date = _number(row["Amount"]), _date(row["Value Date"])
        policy = _text(row["Approval Policy"]).upper()
        maker_id, checker_id = _text(row["Maker Signatory ID"]), _text(row["Checker Signatory ID"])
        status = _text(row["Payment Status"]).upper()
        reasons = []
        if not pid: reasons.append("MISSING_PAYMENT_ID")
        if pid in duplicate_payments: reasons.append("DUPLICATE_PAYMENT_ID")
        if account_id in duplicate_accounts: reasons.append("DUPLICATE_ACCOUNT_ID")
        account = account_map.get(account_id)
        if account is None: reasons.append("ACCOUNT_NOT_FOUND_OR_DUPLICATE")
        else:
            if _text(account["Account Status"]).upper() != "ACTIVE": reasons.append("ACCOUNT_NOT_ACTIVE")
            start, end = _date(account["Effective From"]), _date(account["Effective To"])
            if start is None or start > as_of or (end is not None and end < as_of): reasons.append("ACCOUNT_OUTSIDE_EFFECTIVE_PERIOD")
            if _text(account["Currency"]).upper() != currency: reasons.append("ACCOUNT_CURRENCY_MISMATCH")
        if not beneficiary: reasons.append("MISSING_BENEFICIARY")
        if amount is None or amount <= 0: reasons.append("INVALID_PAYMENT_AMOUNT")
        if value_date is None: reasons.append("INVALID_VALUE_DATE")
        elif value_date < as_of: reasons.append("VALUE_DATE_IN_PAST")
        if status not in {"PENDING", "READY_FOR_REVIEW", "APPROVED"}: reasons.append("PAYMENT_NOT_PENDING")
        if policy not in {"SINGLE", "DUAL"}: reasons.append("INVALID_APPROVAL_POLICY")

        def validate_signatory(signatory_id, required_role):
            errors = []
            if not signatory_id:
                return ["MISSING_" + required_role + "_SIGNATORY"]
            rows = mandate_map.get(signatory_id, [])
            if len(rows) != 1:
                return ["SIGNATORY_NOT_FOUND_OR_DUPLICATE"]
            mandate = rows[0]
            if _text(mandate["Account ID"]) != account_id:
                errors.append("SIGNATORY_ACCOUNT_MISMATCH")
            if _text(mandate["Mandate Status"]).upper() != "ACTIVE":
                errors.append("MANDATE_NOT_ACTIVE")
            if _text(mandate["Currency"]).upper() != currency:
                errors.append("MANDATE_CURRENCY_MISMATCH")
            start, end = _date(mandate["Valid From"]), _date(mandate["Valid To"])
            if start is None or start > as_of or (end is not None and end < as_of):
                errors.append("MANDATE_OUTSIDE_VALIDITY")
            if _text(mandate["KYC Verified"]).upper() not in {"YES", "TRUE", "Y", "1"}:
                errors.append("SIGNATORY_KYC_NOT_VERIFIED")
            if not _text(mandate["Board Approval Reference"]):
                errors.append("MISSING_BOARD_APPROVAL_REFERENCE")
            role = _text(mandate["Approval Role"]).upper()
            if role not in {required_role, "BOTH"}:
                errors.append("SIGNATORY_ROLE_NOT_AUTHORIZED")
            limit = _number(mandate["Approval Limit"])
            if limit is None or limit < 0:
                errors.append("INVALID_SIGNATORY_LIMIT")
            elif amount is not None and amount > limit:
                errors.append("SIGNATORY_LIMIT_EXCEEDED")
            return errors

        maker_errors = validate_signatory(maker_id, "MAKER")
        reasons.extend("MAKER_" + error for error in maker_errors)
        if policy == "DUAL":
            if not checker_id: reasons.append("MISSING_CHECKER_SIGNATORY")
            elif checker_id == maker_id: reasons.append("MAKER_CHECKER_NOT_INDEPENDENT")
            else:
                checker_errors = validate_signatory(checker_id, "CHECKER")
                reasons.extend("CHECKER_" + error for error in checker_errors)
        elif policy == "SINGLE" and checker_id:
            reasons.append("CHECKER_NOT_EXPECTED_FOR_SINGLE_POLICY")
        decision = "ELIGIBLE_FOR_MANUAL_RELEASE_REVIEW" if not reasons else "BLOCKED"
        results.append({"Payment ID": pid or "UNKNOWN", "Account ID": account_id, "Beneficiary": beneficiary,
                        "Currency": currency, "Amount": amount, "Value Date": value_date.isoformat() if value_date else None,
                        "Maker Signatory ID": maker_id, "Checker Signatory ID": checker_id,
                        "Decision": decision, "Exceptions": "; ".join(dict.fromkeys(reasons))})

    detail = pd.DataFrame(results)
    exception_rows = []
    if not detail.empty:
        for _, row in detail.loc[detail["Decision"] == "BLOCKED"].iterrows():
            for reason in row["Exceptions"].split("; "):
                exception_rows.append({"Payment ID": row["Payment ID"], "Account ID": row["Account ID"], "Reason": reason})
    return {"payment_control_results": detail,
            "eligible_for_review": detail.loc[detail["Decision"] == "ELIGIBLE_FOR_MANUAL_RELEASE_REVIEW"].copy() if not detail.empty else pd.DataFrame(),
            "exceptions": pd.DataFrame(exception_rows, columns=["Payment ID", "Account ID", "Reason"])}


def bank_account_mandate_page():
    st.title("Bank Account Mandate & Signatory Control")
    st.caption("Account mandate register, signatory authority, approval limits and maker-checker validation. No bank connectivity or payment release.")
    st.info("This control checks user-supplied mandate data only. Confirm bank-held mandates and supporting corporate resolutions before any real payment.")
    as_of = st.date_input("Control as-of date", value=date.today(), key="bank_mandate_asof")
    tabs = st.tabs(["Accounts", "Signatory Mandates", "Payment Requests"])
    with tabs[0]:
        st.download_button("Account CSV template", pd.DataFrame([["ACC-001","ENTITY_A","Example Bank","USD","ACTIVE",as_of.isoformat(),""]],columns=ACCOUNT_COLUMNS).to_csv(index=False), "bank_accounts_template.csv", "text/csv")
        account_file = st.file_uploader("Upload bank account register", type=["csv"], key="bank_mandate_accounts")
    with tabs[1]:
        st.download_button("Mandate CSV template", pd.DataFrame([["ACC-001","SIG-M","Maker User","MAKER",250000,"USD",as_of.isoformat(),"","ACTIVE","YES","BOARD-RES-001"],["ACC-001","SIG-C","Checker User","CHECKER",250000,"USD",as_of.isoformat(),"","ACTIVE","YES","BOARD-RES-001"]],columns=MANDATE_COLUMNS).to_csv(index=False), "bank_signatory_mandates_template.csv", "text/csv")
        mandate_file = st.file_uploader("Upload signatory mandates", type=["csv"], key="bank_mandate_signatories")
    with tabs[2]:
        st.download_button("Payment CSV template", pd.DataFrame([["PAY-001","ACC-001","Approved Vendor","USD",125000,as_of.isoformat(),"DUAL","SIG-M","SIG-C","PENDING"]],columns=PAYMENT_COLUMNS).to_csv(index=False), "payment_requests_template.csv", "text/csv")
        payment_file = st.file_uploader("Upload payment requests", type=["csv"], key="bank_mandate_payments")
    if account_file and mandate_file and payment_file:
        try:
            result = evaluate_bank_account_mandates(pd.read_csv(account_file), pd.read_csv(mandate_file), pd.read_csv(payment_file), as_of)
            detail, eligible, exceptions = result["payment_control_results"], result["eligible_for_review"], result["exceptions"]
            c1,c2,c3,c4=st.columns(4)
            c1.metric("Payment requests",len(detail))
            c2.metric("Eligible for review",len(eligible))
            c3.metric("Blocked",len(detail)-len(eligible))
            c4.metric("Blocked amount",f"{detail.loc[detail['Decision']=='BLOCKED','Amount'].fillna(0).sum():,.2f}" if not detail.empty else "0.00")
            st.subheader("Payment mandate decisions")
            st.dataframe(detail,use_container_width=True,hide_index=True)
            st.download_button("Export control decisions",detail.to_csv(index=False),"bank_mandate_control_results.csv","text/csv")
            st.subheader("Exception queue")
            st.dataframe(exceptions,use_container_width=True,hide_index=True)
            st.download_button("Export exceptions",exceptions.to_csv(index=False),"bank_mandate_exceptions.csv","text/csv")
            st.warning("ELIGIBLE_FOR_MANUAL_RELEASE_REVIEW is not a bank authorization. No payment has been approved or sent by this application.")
        except Exception as exc:
            st.error(f"Unable to process mandate files: {exc}")
    else:
        st.caption("Upload all three CSV registers to run account and signatory controls.")
