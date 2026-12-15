import pytest

from streamlit_app.swift_message_reconciliation import reconcile_swift_messages


def expected():
    return [{"Original Message ID":"M1","Original Transaction ID":"T1","EndToEnd ID":"E1","Instruction ID":"I1","Entity":"ENT-A","Currency":"USD","Counterparty":"CP-A","Amount":100,"Message Type":"pacs.008","Created At":"2026-01-01T00:00:00Z"}]


def status(code="ACSC", reason=""):
    return [{"Status Message ID":"S1","Original Message ID":"M1","Original Transaction ID":"T1","EndToEnd ID":"E1","Transaction Status":code,"Status Reason Code":reason,"Additional Info":"","Status At":"2026-01-01T01:00:00Z","Agent BIC":"BANKUS33"}]


def test_settlement_status_reconciles_by_explicit_message_and_transaction_refs():
    result = reconcile_swift_messages(expected(), status())["reconciliation"]
    assert result.iloc[0]["Reconciliation Status"] == "SETTLED"


def test_missing_and_unexpected_status_reports_are_separated():
    exp = expected()
    sts = status()
    sts[0]["Original Transaction ID"] = "UNKNOWN"
    out = reconcile_swift_messages(exp, sts)
    assert out["reconciliation"].iloc[0]["Reconciliation Status"] == "MISSING_STATUS_REPORT"
    assert len(out["unexpected_status"]) == 1


def test_rejection_reason_code_is_preserved_without_guessing_description():
    out = reconcile_swift_messages(expected(), status("RJCT", "AC04"))
    row = out["reconciliation"].iloc[0]
    assert row["Reconciliation Status"] == "REJECTED"
    assert row["Status Reason Code"] == "AC04"
    assert out["reason_analytics"].iloc[0]["Reason Code"] == "AC04"


def test_return_amount_currency_and_reference_are_reconciled():
    returns = [{"Return Message ID":"R1","Original Message ID":"M1","Original Transaction ID":"T1","Return ID":"RET1","Return Reason Code":"AM04","Additional Info":"returned","Returned Amount":100,"Currency":"USD","Return At":"2026-01-02","Instructing Agent":"BANKUS33","Instructed Agent":"BANKGB22"}]
    out = reconcile_swift_messages(expected(), status("ACSC"), returns)
    assert out["reconciliation"].iloc[0]["Reconciliation Status"] == "RETURNED"
    assert out["reason_analytics"].iloc[-1]["Reason Code"] == "AM04"


def test_return_currency_break_and_unexpected_return_are_detected():
    returns = [{"Return Message ID":"R1","Original Message ID":"M1","Original Transaction ID":"T1","Return ID":"RET1","Return Reason Code":"AC01","Additional Info":"","Returned Amount":20,"Currency":"EUR","Return At":"2026-01-02","Instructing Agent":"A","Instructed Agent":"B"},
               {"Return Message ID":"R2","Original Message ID":"M-X","Original Transaction ID":"T-X","Return ID":"RET2","Return Reason Code":"AC01","Additional Info":"","Returned Amount":5,"Currency":"USD","Return At":"2026-01-02","Instructing Agent":"A","Instructed Agent":"B"}]
    out = reconcile_swift_messages(expected(), status("ACSC"), returns)
    assert out["reconciliation"].iloc[0]["Reconciliation Status"] == "RETURN_CURRENCY_BREAK"
    assert len(out["unexpected_returns"]) == 1


def test_duplicate_identifiers_and_negative_amount_are_rejected():
    exp = expected() * 2
    with pytest.raises(ValueError, match="unique"):
        reconcile_swift_messages(exp, status())
    exp = expected()
    exp[0]["Amount"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        reconcile_swift_messages(exp, status())


def test_entity_and_currency_are_retained_as_separate_dimensions():
    exp = expected()
    exp.append({**exp[0], "Original Message ID":"M2","Original Transaction ID":"T2","Entity":"ENT-B","Currency":"IDR"})
    sts = status()
    sts.append({**sts[0], "Status Message ID":"S2","Original Message ID":"M2","Original Transaction ID":"T2","Transaction Status":"ACSP"})
    out = reconcile_swift_messages(exp, sts)["reconciliation"]
    assert set(out["Entity"]) == {"ENT-A", "ENT-B"}
    assert set(out["Currency"]) == {"USD", "IDR"}
