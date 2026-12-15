import pandas as pd
import pytest

from streamlit_app.intercompany_balance_reconciliation import reconcile_intercompany_balances


def ledger_row(**overrides):
    row = {
        "Loan ID": "L1", "Lender Entity": "HOLDCO", "Borrower Entity": "OPCO",
        "Currency": "IDR", "Agreement Reference": "AGR-1", "As-of Date": "2026-12-31",
        "Book Principal": 9500.0, "Book Accrued Interest": 680.0,
    }
    row.update(overrides)
    return row


def confirmation(entity="HOLDCO", **overrides):
    counterparty = "OPCO" if entity == "HOLDCO" else "HOLDCO"
    row = {
        "Confirmation ID": "C-" + entity, "Loan ID": "L1", "Confirming Entity": entity,
        "Counterparty Entity": counterparty, "Currency": "IDR", "Agreement Reference": "AGR-1",
        "Confirmation Date": "2026-12-31", "Confirmed Principal": 9500.0,
        "Confirmed Accrued Interest": 680.0, "Evidence Reference": "E-" + entity, "Status": "CONFIRMED",
    }
    row.update(overrides)
    return row


def test_bilateral_confirmation_matches_internal_book():
    result = reconcile_intercompany_balances(
        pd.DataFrame([ledger_row()]),
        pd.DataFrame([confirmation("HOLDCO"), confirmation("OPCO")]),
    )
    assert len(result["detail"]) == 2
    assert result["summary"].iloc[0]["Bilateral Status"] == "BILATERALLY MATCHED"
    assert result["exceptions"].empty


def test_missing_confirmation_side_is_exception():
    result = reconcile_intercompany_balances(
        pd.DataFrame([ledger_row()]), pd.DataFrame([confirmation("HOLDCO")])
    )
    assert result["summary"].iloc[0]["Missing Sides"] == 1
    assert result["summary"].iloc[0]["Bilateral Status"] == "EXCEPTION / FOLLOW-UP"


def test_principal_and_interest_breaks_respect_separate_tolerances():
    result = reconcile_intercompany_balances(
        pd.DataFrame([ledger_row()]),
        pd.DataFrame([
            confirmation("HOLDCO", **{"Confirmed Principal": 9490, "Confirmed Accrued Interest": 679}),
            confirmation("OPCO"),
        ]),
        principal_tolerance=1, interest_tolerance=0.1,
    )
    assert result["detail"].iloc[0]["Reconciliation Status"] == "AMOUNT BREAK"
    assert len(result["exceptions"]) == 1


def test_non_confirmed_status_does_not_pass_even_if_amounts_match():
    result = reconcile_intercompany_balances(
        pd.DataFrame([ledger_row()]),
        pd.DataFrame([confirmation("HOLDCO", **{"Status": "PENDING"}), confirmation("OPCO")]),
    )
    assert result["detail"].iloc[0]["Reconciliation Status"] == "NOT CONFIRMED"


def test_rejects_wrong_entity_currency_agreement_date_and_duplicates():
    base = pd.DataFrame([ledger_row()])
    with pytest.raises(ValueError, match="explicit lender/borrower"):
        reconcile_intercompany_balances(base, pd.DataFrame([confirmation("HOLDCO", **{"Counterparty Entity": "THIRD"})]))
    with pytest.raises(ValueError, match="currency"):
        reconcile_intercompany_balances(base, pd.DataFrame([confirmation("HOLDCO", **{"Currency": "USD"})]))
    with pytest.raises(ValueError, match="agreement"):
        reconcile_intercompany_balances(base, pd.DataFrame([confirmation("HOLDCO", **{"Agreement Reference": "OTHER"})]))
    with pytest.raises(ValueError, match="date"):
        reconcile_intercompany_balances(base, pd.DataFrame([confirmation("HOLDCO", **{"Confirmation Date": "2026-12-30"})]))
    with pytest.raises(ValueError, match="one confirmation"):
        reconcile_intercompany_balances(base, pd.DataFrame([confirmation("HOLDCO"), confirmation("HOLDCO", **{"Confirmation ID": "C2"})]))


def test_rejects_unknown_loan_invalid_status_and_negative_values():
    base = pd.DataFrame([ledger_row()])
    with pytest.raises(ValueError, match="unknown loan"):
        reconcile_intercompany_balances(base, pd.DataFrame([confirmation("HOLDCO", **{"Loan ID": "NOPE"})]))
    with pytest.raises(ValueError, match="Unsupported confirmation status"):
        reconcile_intercompany_balances(base, pd.DataFrame([confirmation("HOLDCO", **{"Status": "OPEN"})]))
    with pytest.raises(ValueError, match="cannot be negative"):
        reconcile_intercompany_balances(pd.DataFrame([ledger_row(**{"Book Principal": -1})]))
