import pandas as pd
import pytest

from debt_covenant_forecast import forecast_covenant_headroom


def fixtures():
    facilities = pd.DataFrame([{"Facility ID":"F1","Entity":"HoldCo","Currency":"USD","Facility Limit":1000,"Drawn Amount":700,"Status":"ACTIVE"}])
    covenants = pd.DataFrame([{"Covenant ID":"C1","Facility ID":"F1","Metric":"NET_LEVERAGE","Operator":"<=","Threshold":4.0,"Unit":"x","Effective From":"2026-01-01","Effective To":""}])
    forecasts = pd.DataFrame([
        {"Forecast ID":"P1","Facility ID":"F1","Covenant ID":"C1","Scenario":"BASE","Period":"2027-01-01","Metric Value":3.2,"Evidence Reference":"model"},
        {"Forecast ID":"P2","Facility ID":"F1","Covenant ID":"C1","Scenario":"DOWNSIDE","Period":"2027-01-01","Metric Value":4.4,"Evidence Reference":"model"},
        {"Forecast ID":"P3","Facility ID":"F1","Covenant ID":"C1","Scenario":"BASE","Period":"2027-04-01","Metric Value":3.8,"Evidence Reference":"model"},
    ])
    return facilities,covenants,forecasts


def test_scenario_headroom_and_breach():
    f,c,p=fixtures()
    r=forecast_covenant_headroom(f,c,p)
    d=r["forecast"].set_index("Forecast ID")
    assert d.loc["P1","Headroom"] == pytest.approx(0.8)
    assert d.loc["P1","Result"] == "COMPLIANT"
    assert d.loc["P2","Breach"]
    assert d.loc["P2","Result"] == "BREACH"
    assert r["worst_case"].query("Scenario == 'BASE'")["Worst Headroom"].iloc[0] == pytest.approx(0.2)


def test_out_of_effect_period_not_breach():
    f,c,p=fixtures()
    c.loc[0,"Effective To"]="2026-12-31"
    r=forecast_covenant_headroom(f,c,p)
    assert (r["forecast"]["Result"] == "OUT OF EFFECT").all()
    assert not r["forecast"]["Breach"].any()


def test_rejects_wrong_facility_link():
    f,c,p=fixtures()
    p.loc[0,"Facility ID"]="UNKNOWN"
    with pytest.raises(ValueError, match="unknown facility"):
        forecast_covenant_headroom(f,c,p)


def test_rejects_duplicate_forecast_id():
    f,c,p=fixtures()
    p.loc[1,"Forecast ID"]="P1"
    with pytest.raises(ValueError, match="Duplicate forecast"):
        forecast_covenant_headroom(f,c,p)
