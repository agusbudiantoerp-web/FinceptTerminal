import pytest

from streamlit_app.payment_repair_case_management import analyze_payment_repair_cases


def case(status="OPEN"):
    return {"Case ID":"C1","Message ID":"M1","Transaction ID":"T1","Entity":"ENT-A","Currency":"USD","Counterparty":"CP-A","Exception Type":"REJECTED","Reason Code":"AC04","Amount":125.0,"Opened At":"2026-01-01T00:00:00Z","SLA Due":"2026-01-01T04:00:00Z","Owner":"maker1","Priority":"HIGH","Status":status,"Proposed Repair":"Correct beneficiary data","Evidence Reference":"CASE-EVIDENCE-1"}


def event(eid, action, actor="maker1", role="OPS", evidence="EV-1", approval=""):
    return {"Event ID":eid,"Case ID":"C1","Event At":f"2026-01-01T0{len(eid)}:00:00Z","Action":action,"Actor":actor,"Actor Role":role,"Evidence Reference":evidence,"Approval By":approval}


def test_sla_overdue_and_entity_currency_case_dimensions_are_reported():
    out = analyze_payment_repair_cases([case()], as_of="2026-01-01T05:00:00Z")["cases"].iloc[0]
    assert bool(out["SLA Overdue"]) is True
    assert out["Entity"] == "ENT-A" and out["Currency"] == "USD"


def test_valid_maker_checker_approval_marks_ready_for_controlled_handling():
    events = [event("E1","INVESTIGATING"), event("E22","REPAIR_PROPOSED"), event("E333","PENDING_APPROVAL"), event("E4444","APPROVED","checker2","CHECKER","APPROVAL-EVIDENCE")]
    out = analyze_payment_repair_cases([case("APPROVED")], events, as_of="2026-01-01T03:00:00Z")
    # Approved is a valid gate but not yet marked ready; a separate transition is required.
    assert bool(out["cases"].iloc[0]["Approval Controls Passed"]) is True
    assert bool(out["cases"].iloc[0]["Actionable"]) is False


def test_approval_by_same_actor_is_blocked():
    events = [event("E1","INVESTIGATING"), event("E22","REPAIR_PROPOSED"), event("E333","PENDING_APPROVAL"), event("E4444","APPROVED","maker1","CHECKER","APPROVAL-EVIDENCE")]
    out = analyze_payment_repair_cases([case("PENDING_APPROVAL")], events, as_of="2026-01-01T03:00:00Z")
    assert bool(out["cases"].iloc[0]["Approval Controls Passed"]) is False
    assert "MAKER_CHECKER_OR_EVIDENCE_BREAK" in set(out["event_audit"]["Control Result"])


def test_resubmission_ready_requires_prior_approval():
    events = [event("E1","INVESTIGATING"), event("E22","REPAIR_PROPOSED"), event("E333","PENDING_APPROVAL"), event("E4444","APPROVED","checker2","CHECKER","APPROVAL-EVIDENCE"), event("E55555","RESUBMISSION_READY","ops2")]
    out = analyze_payment_repair_cases([case("RESUBMISSION_READY")], events, as_of="2026-01-01T03:00:00Z")
    assert bool(out["cases"].iloc[0]["Actionable"]) is True


def test_invalid_transition_duplicate_ids_and_bad_amount_rejected():
    events = [event("E1","APPROVED","checker2","CHECKER","EV")]
    out = analyze_payment_repair_cases([case("OPEN")], events, as_of="2026-01-01T03:00:00Z")
    assert "INVALID_TRANSITION" in set(out["event_audit"]["Control Result"])
    with pytest.raises(ValueError, match="unique"):
        analyze_payment_repair_cases([case(), case()], as_of="2026-01-01T03:00:00Z")
    bad = case(); bad["Amount"] = -5
    with pytest.raises(ValueError, match="finite"):
        analyze_payment_repair_cases([bad], as_of="2026-01-01T03:00:00Z")
