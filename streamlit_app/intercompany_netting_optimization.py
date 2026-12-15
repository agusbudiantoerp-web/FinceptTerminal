from __future__ import annotations

from datetime import date
import math
import pandas as pd
import streamlit as st

OBLIGATION_COLUMNS = ["Obligation ID", "Debtor Entity", "Creditor Entity", "Currency", "Netting Set ID", "Agreement Reference", "Due Date", "Amount", "Status"]
AGREEMENT_COLUMNS = ["Agreement Reference", "Netting Set ID", "Entity A", "Entity B", "Currency", "Effective From", "Effective To", "Enforceable", "Legal Approval", "Tax Approval", "Status"]


def _truth(value) -> bool:
    return str(value).strip().upper() in {"TRUE", "YES", "Y", "1", "APPROVED"}


def _date(value):
    if value is None or pd.isna(value):
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed.date()


def _text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def _money(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def optimize_intercompany_netting(obligations: pd.DataFrame, agreements: pd.DataFrame, as_of=None):
    """Build bilateral, same-currency net settlement proposals under explicitly approved agreements.

    This is a proposal engine only. It does not determine legal enforceability or execute payments.
    """
    as_of = pd.to_datetime(as_of or date.today()).date()
    o = obligations.copy() if obligations is not None else pd.DataFrame()
    a = agreements.copy() if agreements is not None else pd.DataFrame()
    for col in OBLIGATION_COLUMNS:
        if col not in o.columns:
            o[col] = None
    for col in AGREEMENT_COLUMNS:
        if col not in a.columns:
            a[col] = None

    exceptions = []
    duplicate_obligations = set(o.loc[o["Obligation ID"].notna(), "Obligation ID"].astype(str).str.strip().loc[
        o.loc[o["Obligation ID"].notna(), "Obligation ID"].astype(str).str.strip().duplicated(keep=False)
    ])
    duplicate_agreements = set(a.loc[a["Agreement Reference"].notna(), "Agreement Reference"].astype(str).str.strip().loc[
        a.loc[a["Agreement Reference"].notna(), "Agreement Reference"].astype(str).str.strip().duplicated(keep=False)
    ])
    for duplicate_id in sorted(duplicate_obligations):
        exceptions.append({"Record Type": "OBLIGATION", "Record ID": duplicate_id, "Reason": "DUPLICATE_OBLIGATION_ID"})
    for duplicate_ref in sorted(duplicate_agreements):
        exceptions.append({"Record Type": "AGREEMENT", "Record ID": duplicate_ref, "Reason": "DUPLICATE_AGREEMENT_REFERENCE"})

    agreement_map = {}
    for _, row in a.iterrows():
        ref = _text(row["Agreement Reference"])
        if not ref or ref in duplicate_agreements:
            continue
        agreement_map[ref] = row

    eligible = []
    for _, row in o.iterrows():
        oid = _text(row["Obligation ID"])
        reason = "DUPLICATE_OBLIGATION_ID" if oid in duplicate_obligations else None
        debtor = _text(row["Debtor Entity"])
        creditor = _text(row["Creditor Entity"])
        currency = _text(row["Currency"]).upper()
        netting_set = _text(row["Netting Set ID"])
        agreement_ref = _text(row["Agreement Reference"])
        status = _text(row["Status"]).upper()
        amount = _money(row["Amount"])
        due = _date(row["Due Date"])
        agreement = agreement_map.get(agreement_ref)
        if reason is None and not oid: reason = "MISSING_OBLIGATION_ID"
        elif reason is None and (not debtor or not creditor or debtor == creditor): reason = "INVALID_ENTITY_PAIR"
        elif reason is None and not currency: reason = "MISSING_CURRENCY"
        elif reason is None and not netting_set: reason = "MISSING_NETTING_SET"
        elif reason is None and (amount is None or amount <= 0): reason = "INVALID_AMOUNT"
        elif reason is None and due is None: reason = "INVALID_DUE_DATE"
        elif reason is None and status not in {"OPEN", "APPROVED", "DUE"}: reason = "OBLIGATION_NOT_OPEN"
        elif reason is None and agreement is None: reason = "AGREEMENT_NOT_FOUND"
        else:
            pair = {debtor, creditor}
            agreement_pair = {_text(agreement["Entity A"]), _text(agreement["Entity B"])}
            start, end = _date(agreement["Effective From"]), _date(agreement["Effective To"])
            if pair != agreement_pair: reason = "ENTITY_PAIR_MISMATCH"
            elif _text(agreement["Netting Set ID"]) != netting_set: reason = "NETTING_SET_MISMATCH"
            elif _text(agreement["Currency"]).upper() != currency: reason = "AGREEMENT_CURRENCY_MISMATCH"
            elif not (_truth(agreement["Enforceable"]) and _truth(agreement["Legal Approval"]) and _truth(agreement["Tax Approval"])): reason = "AGREEMENT_APPROVAL_GATE_FAILED"
            elif _text(agreement["Status"]).upper() != "ACTIVE": reason = "AGREEMENT_NOT_ACTIVE"
            elif start is None or start > as_of or (end is not None and end < as_of): reason = "AGREEMENT_OUTSIDE_EFFECTIVE_PERIOD"
        if reason:
            exceptions.append({"Record Type": "OBLIGATION", "Record ID": oid or "UNKNOWN", "Reason": reason})
            continue
        if due > as_of:
            exceptions.append({"Record Type": "OBLIGATION", "Record ID": oid, "Reason": "NOT_YET_DUE"})
            continue
        eligible.append({"Obligation ID": oid, "Debtor Entity": debtor, "Creditor Entity": creditor,
                         "Currency": currency, "Netting Set ID": netting_set, "Agreement Reference": agreement_ref,
                         "Due Date": due.isoformat(), "Amount": amount})

    detail = pd.DataFrame(eligible)
    proposals = []
    if not detail.empty:
        keys = ["Netting Set ID", "Currency"]
        for key, group in detail.groupby(keys, dropna=False):
            netting_set, currency = key
            entities = sorted(set(group["Debtor Entity"]) | set(group["Creditor Entity"]))
            if len(entities) != 2:
                for _, item in group.iterrows():
                    exceptions.append({"Record Type": "OBLIGATION", "Record ID": item["Obligation ID"], "Reason": "NETTING_SET_NOT_BILATERAL"})
                continue
            entity_a, entity_b = entities
            a_to_b = group.loc[(group["Debtor Entity"] == entity_a) & (group["Creditor Entity"] == entity_b), "Amount"].sum()
            b_to_a = group.loc[(group["Debtor Entity"] == entity_b) & (group["Creditor Entity"] == entity_a), "Amount"].sum()
            net = float(a_to_b - b_to_a)
            proposals.append({
                "Netting Set ID": netting_set, "Currency": currency, "Entity A": entity_a, "Entity B": entity_b,
                "Gross A to B": float(a_to_b), "Gross B to A": float(b_to_a),
                "Net Amount": abs(net), "Settlement Payer": entity_a if net > 0 else entity_b if net < 0 else "NONE",
                "Settlement Receiver": entity_b if net > 0 else entity_a if net < 0 else "NONE",
                "Agreement References": ", ".join(sorted(group["Agreement Reference"].unique())),
                "Obligation Count": int(len(group)), "Proposal Status": "PROPOSAL_ONLY"
            })
    summary = pd.DataFrame(proposals)
    exception_frame = pd.DataFrame(exceptions, columns=["Record Type", "Record ID", "Reason"])
    return {"eligible_obligations": detail, "netting_proposals": summary, "exceptions": exception_frame}


def intercompany_netting_page():
    st.title("Intercompany Netting & Settlement Optimization")
    st.caption("Bilateral, same-currency netting proposal control with explicit legal entities and agreement gates. No payment execution.")
    st.info("Use only agreements already reviewed and approved by your legal, tax and treasury teams. This tool records approval flags; it does not provide a legal opinion.")
    today = st.date_input("As-of date", value=date.today(), key="ic_netting_asof")
    left, right = st.columns(2)
    with left:
        st.subheader("Obligation register")
        st.download_button("Download obligation template", pd.DataFrame([
            ["OBL-001", "ENTITY_A", "ENTITY_B", "USD", "NET-USD-01", "ICN-001", today.isoformat(), 125000.0, "OPEN"],
            ["OBL-002", "ENTITY_B", "ENTITY_A", "USD", "NET-USD-01", "ICN-001", today.isoformat(), 45000.0, "OPEN"],
        ], columns=OBLIGATION_COLUMNS).to_csv(index=False), "intercompany_obligations_template.csv", "text/csv")
        obligation_file = st.file_uploader("Upload obligations CSV", type=["csv"], key="ic_netting_obligations")
    with right:
        st.subheader("Netting agreement register")
        st.download_button("Download agreement template", pd.DataFrame([
            ["ICN-001", "NET-USD-01", "ENTITY_A", "ENTITY_B", "USD", today.isoformat(), "", "YES", "YES", "YES", "ACTIVE"],
        ], columns=AGREEMENT_COLUMNS).to_csv(index=False), "intercompany_netting_agreements_template.csv", "text/csv")
        agreement_file = st.file_uploader("Upload agreements CSV", type=["csv"], key="ic_netting_agreements")
    if obligation_file and agreement_file:
        try:
            result = optimize_intercompany_netting(pd.read_csv(obligation_file), pd.read_csv(agreement_file), today)
            proposals = result["netting_proposals"]
            eligible = result["eligible_obligations"]
            exceptions = result["exceptions"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Eligible obligations", len(eligible))
            c2.metric("Netting sets", len(proposals))
            c3.metric("Gross obligations", f"{eligible['Amount'].sum():,.2f}" if not eligible.empty else "0.00")
            c4.metric("Exceptions", len(exceptions))
            st.subheader("Bilateral settlement proposals")
            st.dataframe(proposals, use_container_width=True, hide_index=True)
            st.download_button("Export netting proposals", proposals.to_csv(index=False), "intercompany_netting_proposals.csv", "text/csv")
            st.subheader("Eligible obligation audit")
            st.dataframe(eligible, use_container_width=True, hide_index=True)
            st.subheader("Exception queue")
            st.dataframe(exceptions, use_container_width=True, hide_index=True)
            st.download_button("Export exceptions", exceptions.to_csv(index=False), "intercompany_netting_exceptions.csv", "text/csv")
            st.warning("All results are PROPOSAL_ONLY. Confirm legal enforceability, tax treatment, cut-off, liquidity and settlement instructions outside this application before acting.")
        except Exception as exc:
            st.error(f"Unable to process input files: {exc}")
    else:
        st.caption("Upload both CSV registers to calculate bilateral net settlement proposals.")
