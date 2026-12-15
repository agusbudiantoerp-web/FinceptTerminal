import pandas as pd
import pytest

from environmental_intelligence import build_environmental_performance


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
