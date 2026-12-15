import pandas as pd
import pytest

from payment_failure_incident_management import analyze_payment_failure_incidents


def _sample():
    return pd.DataFrame([
        {"Incident ID":"I1","Obligation ID":"P1","Entity":"A","Currency":"USD","Counterparty":"BANK-A",
         "Failure Type":"REJECTED","Detected At":"2026-01-01 08:00","Severity":"CRITICAL","Amount":1000,
         "Status":"OPEN","Owner":"OPS","Next Action":"Repair and resubmit",
         "Response Due":"2026-01-01 08:30","Resolution":"","Resolved At":""},
        {"Incident ID":"I2","Obligation ID":"P2","Entity":"A","Currency":"USD","Counterparty":"BANK-B",
         "Failure Type":"DELAY","Detected At":"2026-01-01 08:00","Severity":"LOW","Amount":500,
         "Status":"RESOLVED","Owner":"OPS","Next Action":"Monitor",
         "Response Due":"2026-01-01 09:00","Resolution":"Settled","Resolved At":"2026-01-01 08:45"},
    ])


def test_incident_engine_flags_critical_escalation_and_sla_breach():
    result = analyze_payment_failure_incidents(_sample(), "2026-01-01 09:00")
    assert result["summary"]["incident_count"] == 2
    assert result["summary"]["open_count"] == 1
    assert result["summary"]["resolved_count"] == 1
    assert result["summary"]["sla_breaches"] == 1
    assert result["summary"]["escalation_required"] == 1
    row = result["incidents"].set_index("Incident ID").loc["I1"]
    assert row["Operational State"] == "ESCALATE"
    assert bool(row["SLA Breached"])


def test_incident_engine_preserves_explicit_counterparty_and_currency_silos():
    frame = _sample()
    frame.loc[0, "Counterparty"] = "BANK-ALPHA"
    frame.loc[0, "Currency"] = "EUR"
    result = analyze_payment_failure_incidents(frame, "2026-01-01 08:15")
    exposure = result["counterparty_exposure"]
    assert len(exposure) == 1
    assert exposure.iloc[0]["Counterparty"] == "BANK-ALPHA"
    assert exposure.iloc[0]["Currency"] == "EUR"
    assert exposure.iloc[0]["Open Amount"] == pytest.approx(1000)


def test_incident_engine_rejects_duplicate_ids_invalid_severity_and_bad_dates():
    frame = _sample()
    with pytest.raises(ValueError, match="unique"):
        analyze_payment_failure_incidents(pd.concat([frame, frame.iloc[[0]]]))
    with pytest.raises(ValueError, match="Severity"):
        analyze_payment_failure_incidents(frame.assign(Severity="URGENT"))
    with pytest.raises(ValueError, match="Response Due"):
        analyze_payment_failure_incidents(frame.assign(**{"Response Due":"2025-12-31 07:00"}))
