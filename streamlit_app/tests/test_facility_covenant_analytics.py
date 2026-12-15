import pandas as pd
import pytest

from streamlit_app.facility_covenant_analytics import analyze_facility_covenants


def sample():
    facilities = pd.DataFrame([
        ["F1", "Entity A", "USD", "Bank X", 1000, 700, "2027-12-31", "ACTIVE"],
        ["F2", "Entity B", "IDR", "Bank Y", 2000, 500, "2028-06-30", "ACTIVE"],
    ], columns=["Facility ID", "Entity", "Currency", "Lender", "Facility Limit", "Drawn Amount", "Maturity Date", "Status"])
    covenants = pd.DataFrame([
        ["C1", "F1", "UTILIZATION_PCT", "<=", 75, "%", "2026-01-01", ""],
        ["C2", "F2", "NET_LEVERAGE", "<=", 3.5, "x", "2026-01-01", ""],
    ], columns=["Covenant ID", "Facility ID", "Metric", "Operator", "Threshold", "Unit", "Effective From", "Effective To"])
    observations = pd.DataFrame([
        ["O1", "F1", "C1", "2026-12-01", 0, "facility-register"],
        ["O2", "F2", "C2", "2026-12-01", 4.0, "covenant-certificate"],
    ], columns=["Observation ID", "Facility ID", "Covenant ID", "Observation Date", "Metric Value", "Evidence Reference"])
    return facilities, covenants, observations


def test_utilization_is_derived_and_covenant_breach_detected():
    f, c, o = sample()
    result = analyze_facility_covenants(f, c, o, as_of=pd.Timestamp("2026-12-15").date())
    obs = result["observations"].set_index("Covenant ID")
    assert obs.loc["C1", "Metric Value"] == pytest.approx(70.0)
    assert obs.loc["C1", "Result"] == "COMPLIANT"
    assert obs.loc["C2", "Result"] == "BREACH"
    assert result["summary"].set_index("Entity").loc["Entity A", "Undrawn"] == 300


def test_observation_must_match_explicit_facility_and_covenant():
    f, c, o = sample()
    o.loc[0, "Facility ID"] = "F2"
    with pytest.raises(ValueError, match="references do not match"):
        analyze_facility_covenants(f, c, o)


def test_facility_limit_and_operator_are_validated():
    f, c, o = sample()
    f.loc[0, "Facility Limit"] = 0
    with pytest.raises(ValueError, match="limit must be positive"):
        analyze_facility_covenants(f, c, o)
    f, c, o = sample()
    c.loc[0, "Operator"] = "=="
    with pytest.raises(ValueError, match="Operator"):
        analyze_facility_covenants(f, c, o)


def test_entity_currency_summary_keeps_silos_separate():
    f, c, o = sample()
    result = analyze_facility_covenants(f, c, o)
    assert set(zip(result["summary"]["Entity"], result["summary"]["Currency"])) == {("Entity A", "USD"), ("Entity B", "IDR")}
