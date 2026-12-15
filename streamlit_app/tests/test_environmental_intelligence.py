import pandas as pd
import pytest

from environmental_intelligence import build_environmental_performance, build_environmental_trend, model_carbon_transition_scenarios


def sample():
    return pd.DataFrame([{
        "Facility": "Plant A", "Period": "2026", "Scope1_tCO2e": 100, "Scope2_tCO2e": 50,
        "Scope3_tCO2e": 25, "Revenue_m": 10, "Energy_MWh": 1000, "Renewable_MWh": 250,
        "Water_m3": 5000, "Waste_t": 20
    }])


def test_environmental_kpis_and_carbon_cost_reconcile():
    result = build_environmental_performance(sample(), 40).iloc[0]
    assert result["Total_Emissions_tCO2e"] == 175
    assert result["Emissions_Intensity_tCO2e_per_Revenue_m"] == 17.5
    assert result["Renewable_Energy_Share_pct"] == 25
    assert result["Indicative_Carbon_Cost"] == 7000


def test_zero_revenue_preserves_missing_intensity():
    frame = sample()
    frame.loc[0, "Revenue_m"] = 0
    result = build_environmental_performance(frame).iloc[0]
    assert pd.isna(result["Emissions_Intensity_tCO2e_per_Revenue_m"])


@pytest.mark.parametrize("mutation", [
    lambda f: f.assign(Renewable_MWh=1200),
    lambda f: f.assign(Scope1_tCO2e=-1),
    lambda f: f.assign(Scope2_tCO2e=float("inf")),
    lambda f: f.assign(Facility=""),
    lambda f: pd.concat([f, f], ignore_index=True),
])
def test_invalid_environmental_inputs_are_rejected(mutation):
    with pytest.raises(ValueError):
        build_environmental_performance(mutation(sample()))


def test_invalid_carbon_price_is_rejected():
    with pytest.raises(ValueError):
        build_environmental_performance(sample(), -1)



def test_carbon_transition_scenarios_reconcile_emissions_and_cost():
    scenarios = pd.DataFrame([
        {"Scenario": "Base", "Carbon_Price_per_tCO2e": 50, "Reduction_pct": 20},
        {"Scenario": "Net Zero", "Carbon_Price_per_tCO2e": 100, "Reduction_pct": 100},
    ])
    result = model_carbon_transition_scenarios(200, scenarios).set_index("Scenario")
    assert result.loc["Base", "Avoided_Emissions_tCO2e"] == 40
    assert result.loc["Base", "Residual_Emissions_tCO2e"] == 160
    assert result.loc["Base", "Baseline_Carbon_Cost"] == 10000
    assert result.loc["Base", "Residual_Carbon_Cost"] == 8000
    assert result.loc["Net Zero", "Residual_Emissions_tCO2e"] == 0


@pytest.mark.parametrize("bad", [
    pd.DataFrame([{"Scenario": "A", "Carbon_Price_per_tCO2e": -1, "Reduction_pct": 10}]),
    pd.DataFrame([{"Scenario": "A", "Carbon_Price_per_tCO2e": 10, "Reduction_pct": 101}]),
    pd.DataFrame([{"Scenario": "A", "Carbon_Price_per_tCO2e": True, "Reduction_pct": 10}]),
    pd.DataFrame([{"Scenario": "", "Carbon_Price_per_tCO2e": 10, "Reduction_pct": 10}]),
    pd.DataFrame([{"Scenario": "A", "Carbon_Price_per_tCO2e": 10, "Reduction_pct": float("inf")}]),
])
def test_invalid_carbon_transition_scenarios_are_rejected(bad):
    with pytest.raises(ValueError):
        model_carbon_transition_scenarios(100, bad)


def test_carbon_transition_rejects_invalid_baseline_and_duplicate_names():
    duplicate = pd.DataFrame([
        {"Scenario": "A", "Carbon_Price_per_tCO2e": 10, "Reduction_pct": 10},
        {"Scenario": "A", "Carbon_Price_per_tCO2e": 20, "Reduction_pct": 20},
    ])
    with pytest.raises(ValueError):
        model_carbon_transition_scenarios(-1, duplicate)
    with pytest.raises(ValueError):
        model_carbon_transition_scenarios(100, duplicate)

def test_environmental_trend_tracks_facilities_and_scope_mix_without_cross_contamination():
    frame = pd.DataFrame([
        {"Facility":"Plant A","Period":"2026-01","Scope1_tCO2e":100,"Scope2_tCO2e":50,"Scope3_tCO2e":50,"Revenue_m":10,"Energy_MWh":100,"Renewable_MWh":20,"Water_m3":500,"Waste_t":10},
        {"Facility":"Plant A","Period":"2026-02","Scope1_tCO2e":80,"Scope2_tCO2e":40,"Scope3_tCO2e":40,"Revenue_m":10,"Energy_MWh":100,"Renewable_MWh":40,"Water_m3":400,"Waste_t":8},
        {"Facility":"Plant B","Period":"2026-01","Scope1_tCO2e":30,"Scope2_tCO2e":20,"Scope3_tCO2e":10,"Revenue_m":5,"Energy_MWh":50,"Renewable_MWh":10,"Water_m3":100,"Waste_t":2},
    ])
    performance = build_environmental_performance(frame)
    trend = build_environmental_trend(performance)
    a = trend.loc[trend["Facility"].eq("Plant A")].reset_index(drop=True)
    b = trend.loc[trend["Facility"].eq("Plant B")].iloc[0]
    assert a.loc[0, "Emissions_Change"] != a.loc[0, "Emissions_Change"]
    assert a.loc[1, "Emissions_Change"] == -40
    assert a.loc[1, "Emissions_Change_pct"] == pytest.approx(-20)
    assert a.loc[1, "Renewable_Share_Change"] == pytest.approx(20)
    assert a.loc[1, "Scope1_Share_pct"] == pytest.approx(50)
    assert b["Emissions_Change"] != b["Emissions_Change"]


def test_environmental_trend_preserves_zero_baseline_percentage_as_missing():
    frame = pd.DataFrame([
        {"Facility":"Plant A","Period":"2026-01","Scope1_tCO2e":0,"Scope2_tCO2e":0,"Scope3_tCO2e":0,"Revenue_m":10,"Energy_MWh":100,"Renewable_MWh":0,"Water_m3":0,"Waste_t":0},
        {"Facility":"Plant A","Period":"2026-02","Scope1_tCO2e":10,"Scope2_tCO2e":0,"Scope3_tCO2e":0,"Revenue_m":10,"Energy_MWh":100,"Renewable_MWh":10,"Water_m3":10,"Waste_t":1},
    ])
    trend = build_environmental_trend(build_environmental_performance(frame))
    assert pd.isna(trend.iloc[1]["Emissions_Change_pct"])
