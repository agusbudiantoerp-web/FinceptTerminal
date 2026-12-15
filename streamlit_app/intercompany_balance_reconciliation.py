from __future__ import annotations

import pandas as pd
import streamlit as st

LEDGER_FIELDS = [
    "Loan ID", "Lender Entity", "Borrower Entity", "Currency",
    "Agreement Reference", "As-of Date", "Book Principal", "Book Accrued Interest",
]
CONFIRMATION_FIELDS = [
    "Confirmation ID", "Loan ID", "Confirming Entity", "Counterparty Entity",
    "Currency", "Agreement Reference", "Confirmation Date",
    "Confirmed Principal", "Confirmed Accrued Interest", "Evidence Reference", "Status",
]


def reconcile_intercompany_balances(
    ledger: pd.DataFrame,
    confirmations: pd.DataFrame | None = None,
    principal_tolerance: float = 0.01,
    interest_tolerance: float = 0.01,
) -> dict:
    """Reconcile internal loan balances to explicit bilateral legal-entity confirmations."""
    if not isinstance(ledger, pd.DataFrame) or ledger.empty or ledger.columns.has_duplicates:
        raise ValueError("Loan ledger must be a non-empty DataFrame with unique columns.")
    missing = [c for c in LEDGER_FIELDS if c not in ledger.columns]
    if missing:
        raise ValueError("Loan ledger missing required fields: " + ", ".join(missing))
    l = ledger[LEDGER_FIELDS].copy()
    text_fields = ["Loan ID", "Lender Entity", "Borrower Entity", "Currency", "Agreement Reference"]
    for field in text_fields:
        l[field] = l[field].astype("string").str.strip().str.upper()
        if l[field].isna().any() or l[field].eq("").any():
            raise ValueError(f"{field} cannot be blank.")
    if l["Loan ID"].duplicated().any():
        raise ValueError("Loan IDs must be unique in the internal ledger.")
    if (l["Lender Entity"] == l["Borrower Entity"]).any():
        raise ValueError("Lender and borrower must be distinct legal entities.")
    l["As-of Date"] = pd.to_datetime(l["As-of Date"], errors="coerce")
    if l["As-of Date"].isna().any():
        raise ValueError("Ledger as-of dates must be valid.")
    for field in ["Book Principal", "Book Accrued Interest"]:
        l[field] = pd.to_numeric(l[field], errors="coerce")
        if l[field].isna().any() or not l[field].map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all():
            raise ValueError(f"{field} must contain finite numeric values.")
        if (l[field] < 0).any():
            raise ValueError(f"{field} cannot be negative.")
    for field, value in [("principal_tolerance", principal_tolerance), ("interest_tolerance", interest_tolerance)]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field} must be a finite non-negative number.")
        if not pd.notna(number) or number < 0 or number == float("inf"):
            raise ValueError(f"{field} must be a finite non-negative number.")

    c = pd.DataFrame(columns=CONFIRMATION_FIELDS)
    if confirmations is not None and not confirmations.empty:
        if not isinstance(confirmations, pd.DataFrame) or confirmations.columns.has_duplicates:
            raise ValueError("Confirmation register must have unique columns.")
        missing = [field for field in CONFIRMATION_FIELDS if field not in confirmations.columns]
        if missing:
            raise ValueError("Confirmation register missing required fields: " + ", ".join(missing))
        c = confirmations[CONFIRMATION_FIELDS].copy()
        for field in ["Confirmation ID", "Loan ID", "Confirming Entity", "Counterparty Entity",
                      "Currency", "Agreement Reference", "Evidence Reference", "Status"]:
            c[field] = c[field].astype("string").str.strip().str.upper()
            if c[field].isna().any() or c[field].eq("").any():
                raise ValueError(f"{field} cannot be blank.")
        if c["Confirmation ID"].duplicated().any():
            raise ValueError("Confirmation IDs must be unique.")
        if not c["Loan ID"].isin(l["Loan ID"]).all():
            raise ValueError("Confirmation references an unknown loan.")
        c["Confirmation Date"] = pd.to_datetime(c["Confirmation Date"], errors="coerce")
        for field in ["Confirmed Principal", "Confirmed Accrued Interest"]:
            c[field] = pd.to_numeric(c[field], errors="coerce")
            if c[field].isna().any() or not c[field].map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all():
                raise ValueError(f"{field} must contain finite numeric values.")
            if (c[field] < 0).any():
                raise ValueError(f"{field} cannot be negative.")
        if c["Confirmation Date"].isna().any():
            raise ValueError("Confirmation dates must be valid.")
        if not c["Status"].isin({"CONFIRMED", "DISPUTED", "PENDING", "REJECTED"}).all():
            raise ValueError("Unsupported confirmation status.")
        loan_lookup = l.set_index("Loan ID")
        expected_lender = c["Loan ID"].map(loan_lookup["Lender Entity"])
        expected_borrower = c["Loan ID"].map(loan_lookup["Borrower Entity"])
        expected_currency = c["Loan ID"].map(loan_lookup["Currency"])
        expected_agreement = c["Loan ID"].map(loan_lookup["Agreement Reference"])
        valid_party = (
            ((c["Confirming Entity"] == expected_lender) & (c["Counterparty Entity"] == expected_borrower))
            | ((c["Confirming Entity"] == expected_borrower) & (c["Counterparty Entity"] == expected_lender))
        )
        if not valid_party.all():
            raise ValueError("Confirmation entities must match the loan's explicit lender/borrower pair.")
        if (c["Currency"] != expected_currency).any():
            raise ValueError("Confirmation currency does not match the loan ledger.")
        if (c["Agreement Reference"] != expected_agreement).any():
            raise ValueError("Confirmation agreement reference does not match the loan ledger.")
        if (c["Confirmation Date"].dt.normalize() != c["Loan ID"].map(loan_lookup["As-of Date"]).dt.normalize()).any():
            raise ValueError("Confirmation date must match the ledger as-of date.")
        if c.duplicated(["Loan ID", "Confirming Entity"]).any():
            raise ValueError("Only one confirmation per loan and confirming legal entity is allowed.")

    rows = []
    for _, loan in l.iterrows():
        loan_id = loan["Loan ID"]
        subset = c[c["Loan ID"] == loan_id]
        expected_parties = [loan["Lender Entity"], loan["Borrower Entity"]]
        seen = set(subset["Confirming Entity"].tolist())
        missing_parties = [party for party in expected_parties if party not in seen]
        for party in expected_parties:
            matches = subset[subset["Confirming Entity"] == party]
            if matches.empty:
                rows.append({
                    "Loan ID": loan_id, "Confirming Entity": party, "Counterparty Entity":
                        loan["Borrower Entity"] if party == loan["Lender Entity"] else loan["Lender Entity"],
                    "Currency": loan["Currency"], "Book Principal": float(loan["Book Principal"]),
                    "Confirmed Principal": pd.NA, "Principal Variance": pd.NA,
                    "Book Accrued Interest": float(loan["Book Accrued Interest"]),
                    "Confirmed Accrued Interest": pd.NA, "Interest Variance": pd.NA,
                    "Confirmation Status": "MISSING", "Evidence Reference": "",
                    "Reconciliation Status": "MISSING CONFIRMATION",
                })
                continue
            conf = matches.iloc[0]
            principal_var = float(conf["Confirmed Principal"]) - float(loan["Book Principal"])
            interest_var = float(conf["Confirmed Accrued Interest"]) - float(loan["Book Accrued Interest"])
            identity_ok = conf["Status"] == "CONFIRMED"
            in_tolerance = abs(principal_var) <= float(principal_tolerance) and abs(interest_var) <= float(interest_tolerance)
            status = "MATCHED" if identity_ok and in_tolerance else (
                "AMOUNT BREAK" if identity_ok else "NOT CONFIRMED"
            )
            rows.append({
                "Loan ID": loan_id, "Confirming Entity": party, "Counterparty Entity": conf["Counterparty Entity"],
                "Currency": loan["Currency"], "Book Principal": float(loan["Book Principal"]),
                "Confirmed Principal": float(conf["Confirmed Principal"]), "Principal Variance": principal_var,
                "Book Accrued Interest": float(loan["Book Accrued Interest"]),
                "Confirmed Accrued Interest": float(conf["Confirmed Accrued Interest"]),
                "Interest Variance": interest_var, "Confirmation Status": conf["Status"],
                "Evidence Reference": conf["Evidence Reference"], "Reconciliation Status": status,
            })
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["Loan ID", "Currency"], as_index=False).agg(
        **{"Confirmation Sides": ("Confirming Entity", "count"),
           "Matched Sides": ("Reconciliation Status", lambda s: int(s.eq("MATCHED").sum())),
           "Missing Sides": ("Reconciliation Status", lambda s: int(s.eq("MISSING CONFIRMATION").sum())),
           "Amount Breaks": ("Reconciliation Status", lambda s: int(s.eq("AMOUNT BREAK").sum())),
           "Not Confirmed": ("Reconciliation Status", lambda s: int(s.eq("NOT CONFIRMED").sum()))}
    )
    summary["Bilateral Status"] = summary.apply(
        lambda r: "BILATERALLY MATCHED" if r["Matched Sides"] == 2 else "EXCEPTION / FOLLOW-UP", axis=1
    )
    exceptions = detail[detail["Reconciliation Status"] != "MATCHED"].copy()
    return {"detail": detail, "summary": summary, "exceptions": exceptions}


def intercompany_balance_reconciliation_page():
    st.title("INTERCOMPANY LOAN BALANCE CONFIRMATION & RECONCILIATION")
    st.caption("Two-sided lender/borrower confirmation against internal loan balances, with explicit legal-entity identity, agreement and currency checks.")
    ledger_sample = pd.DataFrame([{
        "Loan ID": "ICL-001", "Lender Entity": "HOLDCO", "Borrower Entity": "OPCO-1",
        "Currency": "IDR", "Agreement Reference": "ICL-AGR-001", "As-of Date": "2026-12-31",
        "Book Principal": 9500000000, "Book Accrued Interest": 680000000,
    }])
    confirm_sample = pd.DataFrame([
        {"Confirmation ID": "CONF-L-001", "Loan ID": "ICL-001", "Confirming Entity": "HOLDCO",
         "Counterparty Entity": "OPCO-1", "Currency": "IDR", "Agreement Reference": "ICL-AGR-001",
         "Confirmation Date": "2026-12-31", "Confirmed Principal": 9500000000,
         "Confirmed Accrued Interest": 680000000, "Evidence Reference": "CONFIRM-LETTER-L", "Status": "CONFIRMED"},
        {"Confirmation ID": "CONF-B-001", "Loan ID": "ICL-001", "Confirming Entity": "OPCO-1",
         "Counterparty Entity": "HOLDCO", "Currency": "IDR", "Agreement Reference": "ICL-AGR-001",
         "Confirmation Date": "2026-12-31", "Confirmed Principal": 9500000000,
         "Confirmed Accrued Interest": 680000000, "Evidence Reference": "CONFIRM-LETTER-B", "Status": "CONFIRMED"},
    ])
    with st.expander("Download input templates"):
        st.download_button("Internal loan ledger template", ledger_sample.to_csv(index=False), "intercompany_loan_ledger.csv", "text/csv")
        st.download_button("Bilateral confirmation template", confirm_sample.iloc[0:0].to_csv(index=False), "intercompany_balance_confirmations.csv", "text/csv")
    lf = st.file_uploader("Internal loan ledger CSV", type=["csv"], key="icbr_ledger")
    cf = st.file_uploader("Lender and borrower confirmations CSV", type=["csv"], key="icbr_confirmations")
    ledger = pd.read_csv(lf) if lf else ledger_sample
    confirmations = pd.read_csv(cf) if cf else None
    st.subheader("Internal loan balances")
    st.dataframe(ledger, use_container_width=True, hide_index=True)
    p_tol = st.number_input("Principal variance tolerance", min_value=0.0, value=0.01, key="icbr_ptol")
    i_tol = st.number_input("Accrued interest variance tolerance", min_value=0.0, value=0.01, key="icbr_itol")
    if st.button("RUN BILATERAL RECONCILIATION", type="primary", use_container_width=True):
        try:
            st.session_state["icbr_result"] = reconcile_intercompany_balances(ledger, confirmations, p_tol, i_tol)
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")
    result = st.session_state.get("icbr_result")
    if result:
        d = result["detail"]
        cols = st.columns(4)
        cols[0].metric("Confirmation sides", len(d))
        cols[1].metric("Bilateral matches", int(result["summary"]["Bilateral Status"].eq("BILATERALLY MATCHED").sum()))
        cols[2].metric("Exceptions", len(result["exceptions"]))
        cols[3].metric("Missing confirmations", int(d["Reconciliation Status"].eq("MISSING CONFIRMATION").sum()))
        st.subheader("Legal-entity confirmation comparison")
        st.dataframe(d, use_container_width=True, hide_index=True)
        st.subheader("Loan-level bilateral status")
        st.dataframe(result["summary"], use_container_width=True, hide_index=True)
        st.subheader("Exception queue")
        st.dataframe(result["exceptions"], use_container_width=True, hide_index=True)
        for key, filename in [("detail", "intercompany_confirmation_reconciliation.csv"),
                              ("summary", "intercompany_bilateral_status.csv"),
                              ("exceptions", "intercompany_confirmation_exceptions.csv")]:
            st.download_button("EXPORT " + key.upper(), result[key].to_csv(index=False).encode(), filename,
                               "text/csv", key="icbr_export_" + key)
    st.caption("Reconciliation is based solely on uploaded ledger balances and confirmation evidence. It does not establish legal enforceability, tax treatment, settlement, accounting entries, or external-party authenticity; unresolved items require human investigation.")
