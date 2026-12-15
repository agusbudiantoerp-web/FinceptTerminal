from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ["Facility", "Period", "Scope1_tCO2e", "Scope2_tCO2e", "Scope3_tCO2e", "Revenue_m", "Energy_MWh", "Renewable_MWh", "Water_m3", "Waste_t"]


def build_environmental_performance(frame: pd.DataFrame, carbon_price_per_tonne: float = 0.0) -> pd.DataFrame:
    """Build transparent facility-period environmental KPIs from supplied operational data."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Environmental input must be a non-empty DataFrame.")
    if not frame.columns.is_unique:
        raise ValueError("Environmental input contains duplicate columns.")
    missing = [column for column in REQUIRED if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if isinstance(carbon_price_per_tonne, (bool, np.bool_)) or not np.isfinite(carbon_price_per_tonne) or carbon_price_per_tonne < 0:
        raise ValueError("Carbon price must be a finite non-negative number.")
    out = frame[REQUIRED].copy()
    for column in ["Facility", "Period"]:
        out[column] = out[column].astype("string").str.strip()
        if out[column].isna().any() or out[column].eq("").any():
            raise ValueError(f"{column} must contain non-empty values.")
    numeric = REQUIRED[2:]
    for column in numeric:
        if out[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} must contain numeric values, not booleans.")
        out[column] = pd.to_numeric(out[column], errors="coerce")
        if out[column].isna().any() or not np.isfinite(out[column]).all():
            raise ValueError(f"{column} must contain finite numeric values.")
        if (out[column] < 0).any():
            raise ValueError(f"{column} cannot contain negative values.")
    if (out["Renewable_MWh"] > out["Energy_MWh"]).any():
        raise ValueError("Renewable_MWh cannot exceed total Energy_MWh.")
    if out.duplicated(["Facility", "Period"]).any():
        raise ValueError("Facility and Period combinations must be unique.")
    out["Total_Emissions_tCO2e"] = out[["Scope1_tCO2e", "Scope2_tCO2e", "Scope3_tCO2e"]].sum(axis=1)
    out["Emissions_Intensity_tCO2e_per_Revenue_m"] = out["Total_Emissions_tCO2e"].div(out["Revenue_m"].replace(0, np.nan))
    out["Renewable_Energy_Share_pct"] = np.where(out["Energy_MWh"] > 0, out["Renewable_MWh"] / out["Energy_MWh"] * 100, np.nan)
    out["Water_Intensity_m3_per_Revenue_m"] = out["Water_m3"].div(out["Revenue_m"].replace(0, np.nan))
    out["Waste_Intensity_t_per_Revenue_m"] = out["Waste_t"].div(out["Revenue_m"].replace(0, np.nan))
    out["Indicative_Carbon_Cost"] = out["Total_Emissions_tCO2e"] * float(carbon_price_per_tonne)
    out["Carbon_Price_per_tCO2e"] = float(carbon_price_per_tonne)
    return out



def model_carbon_transition_scenarios(total_emissions_tco2e: float, scenarios: pd.DataFrame) -> pd.DataFrame:
    """Apply explicit user-defined carbon prices and emissions-reduction assumptions."""
    required = ["Scenario", "Carbon_Price_per_tCO2e", "Reduction_pct"]
    if not isinstance(scenarios, pd.DataFrame) or scenarios.empty:
        raise ValueError("At least one carbon transition scenario is required.")
    if not scenarios.columns.is_unique:
        raise ValueError("Scenario input contains duplicate columns.")
    missing = [column for column in required if column not in scenarios.columns]
    if missing:
        raise ValueError(f"Missing scenario columns: {', '.join(missing)}")
    if isinstance(total_emissions_tco2e, (bool, np.bool_)) or not np.isfinite(total_emissions_tco2e) or total_emissions_tco2e < 0:
        raise ValueError("Total emissions must be finite and non-negative.")
    out = scenarios[required].copy()
    out["Scenario"] = out["Scenario"].astype("string").str.strip()
    if out["Scenario"].isna().any() or out["Scenario"].eq("").any() or out["Scenario"].duplicated().any():
        raise ValueError("Scenario names must be non-empty and unique.")
    for column in required[1:]:
        if out[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} must be numeric, not boolean.")
        out[column] = pd.to_numeric(out[column], errors="coerce")
        if out[column].isna().any() or not np.isfinite(out[column]).all():
            raise ValueError(f"{column} must contain finite numeric values.")
        if (out[column] < 0).any():
            raise ValueError(f"{column} cannot be negative.")
    if (out["Reduction_pct"] > 100).any():
        raise ValueError("Reduction_pct cannot exceed 100.")
    out["Baseline_Emissions_tCO2e"] = float(total_emissions_tco2e)
    out["Avoided_Emissions_tCO2e"] = out["Baseline_Emissions_tCO2e"] * out["Reduction_pct"] / 100
    out["Residual_Emissions_tCO2e"] = out["Baseline_Emissions_tCO2e"] - out["Avoided_Emissions_tCO2e"]
    out["Baseline_Carbon_Cost"] = out["Baseline_Emissions_tCO2e"] * out["Carbon_Price_per_tCO2e"]
    out["Residual_Carbon_Cost"] = out["Residual_Emissions_tCO2e"] * out["Carbon_Price_per_tCO2e"]
    out["Avoided_Carbon_Cost"] = out["Baseline_Carbon_Cost"] - out["Residual_Carbon_Cost"]
    return out


def build_environmental_trend(performance: pd.DataFrame) -> pd.DataFrame:
    """Calculate facility-level observed period changes without interpolation."""
    required = ["Facility", "Period", "Scope1_tCO2e", "Scope2_tCO2e", "Scope3_tCO2e", "Total_Emissions_tCO2e", "Emissions_Intensity_tCO2e_per_Revenue_m", "Renewable_Energy_Share_pct", "Water_Intensity_m3_per_Revenue_m", "Waste_Intensity_t_per_Revenue_m"]
    if not isinstance(performance, pd.DataFrame) or performance.empty or not performance.columns.is_unique:
        raise ValueError("A non-empty DataFrame with unique columns is required.")
    missing = [c for c in required if c not in performance.columns]
    if missing: raise ValueError("Missing trend fields: " + ", ".join(missing))
    out = performance[required].copy()
    for c in ("Facility", "Period"):
        out[c] = out[c].astype("string").str.strip()
        if out[c].isna().any() or out[c].eq("").any(): raise ValueError(f"{c} must be non-empty.")
    if out.duplicated(["Facility", "Period"]).any(): raise ValueError("Facility and Period combinations must be unique.")
    optional_nan = {"Emissions_Intensity_tCO2e_per_Revenue_m", "Renewable_Energy_Share_pct", "Water_Intensity_m3_per_Revenue_m", "Waste_Intensity_t_per_Revenue_m"}
    for c in required[2:]:
        if out[c].map(lambda v: isinstance(v, (bool, np.bool_))).any(): raise ValueError(f"{c} cannot contain booleans.")
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if np.isinf(out[c].to_numpy(dtype=float)).any() or (out[c].isna().any() and c not in optional_nan): raise ValueError(f"{c} must contain valid finite values.")
        if (out[c].dropna() < 0).any(): raise ValueError(f"{c} cannot contain negative values.")
    out = out.sort_values(["Facility", "Period"], kind="stable").reset_index(drop=True)
    total = out[["Scope1_tCO2e", "Scope2_tCO2e", "Scope3_tCO2e"]].sum(axis=1)
    if not np.allclose(total, out["Total_Emissions_tCO2e"], rtol=1e-9, atol=1e-9): raise ValueError("Scope emissions do not reconcile to total emissions.")
    for n in (1, 2, 3): out[f"Scope{n}_Share_pct"] = np.where(total > 0, out[f"Scope{n}_tCO2e"] / total * 100, np.nan)
    metrics = {"Total_Emissions_tCO2e":"Emissions", "Emissions_Intensity_tCO2e_per_Revenue_m":"Emissions_Intensity", "Renewable_Energy_Share_pct":"Renewable_Share", "Water_Intensity_m3_per_Revenue_m":"Water_Intensity", "Waste_Intensity_t_per_Revenue_m":"Waste_Intensity"}
    for source, label in metrics.items():
        previous = out.groupby("Facility", sort=False)[source].shift(1)
        out[f"Previous_{label}"] = previous
        out[f"{label}_Change"] = out[source] - previous
        out[f"{label}_Change_pct"] = np.where(previous.notna() & previous.ne(0), (out[source] / previous - 1) * 100, np.nan)
    if np.isinf(out.select_dtypes(include=[np.number]).to_numpy(dtype=float)).any(): raise ValueError("Environmental trend produced infinite values.")
    return out


def environmental_performance_page() -> None:
    import streamlit as st

    st.title("Environmental & Climate Intelligence")
    st.caption("Facility-level emissions, energy, water and waste KPIs from uploaded data. Estimates are not verified ESG disclosures or regulatory reports.")
    template = pd.DataFrame([{
        "Facility": "Plant A", "Period": "2026", "Scope1_tCO2e": 1200, "Scope2_tCO2e": 850,
        "Scope3_tCO2e": 300, "Revenue_m": 250, "Energy_MWh": 18000, "Renewable_MWh": 4200,
        "Water_m3": 95000, "Waste_t": 640
    }])
    st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"), "ulil_environmental_template.csv", "text/csv")
    upload = st.file_uploader("Upload facility-period environmental data (CSV)", type=["csv"], key="environmental_csv")
    carbon_price = st.number_input("Indicative carbon price per tCO2e", min_value=0.0, value=25.0, step=5.0, key="environmental_carbon_price")
    if upload is None:
        st.info("Upload a CSV using the template to calculate environmental performance.")
        return
    try:
        result = build_environmental_performance(pd.read_csv(upload), carbon_price)
    except Exception as exc:
        st.error(f"Environmental data validation failed: {exc}")
        return
    total_emissions = result["Total_Emissions_tCO2e"].sum()
    energy = result["Energy_MWh"].sum()
    renewable = result["Renewable_MWh"].sum()
    water = result["Water_m3"].sum()
    waste = result["Waste_t"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total emissions", f"{total_emissions:,.1f} tCO2e")
    c2.metric("Renewable energy", f"{(renewable / energy * 100):.1f}%" if energy else "—")
    c3.metric("Water use", f"{water:,.1f} m³")
    c4.metric("Waste generated", f"{waste:,.1f} t")
    st.subheader("Facility / period performance")
    st.dataframe(result, use_container_width=True, hide_index=True)
    st.download_button("Export environmental KPI report", result.to_csv(index=False).encode("utf-8"), "ulil_environmental_performance.csv", "text/csv")
    st.caption(f"Indicative carbon-cost exposure: {result['Indicative_Carbon_Cost'].sum():,.2f} in the same currency units as the entered carbon price. Zero revenue produces missing intensity, not an infinite value.")
    st.subheader("Carbon transition scenario analysis")
    st.caption("User-defined reduction assumptions and carbon prices; illustrative sensitivity, not a forecast or externally validated transition pathway.")
    default_scenarios = pd.DataFrame([
        {"Scenario": "Low", "Carbon_Price_per_tCO2e": 25.0, "Reduction_pct": 10.0},
        {"Scenario": "Central", "Carbon_Price_per_tCO2e": 75.0, "Reduction_pct": 25.0},
        {"Scenario": "High", "Carbon_Price_per_tCO2e": 150.0, "Reduction_pct": 40.0},
    ])
    scenario_input = st.data_editor(default_scenarios, num_rows="dynamic", use_container_width=True, key="environmental_scenarios")
    try:
        scenario_result = model_carbon_transition_scenarios(total_emissions, scenario_input)
        st.dataframe(scenario_result, use_container_width=True, hide_index=True)
        st.download_button("Export carbon transition scenarios", scenario_result.to_csv(index=False).encode("utf-8"), "ulil_carbon_transition_scenarios.csv", "text/csv")
    except Exception as exc:
        st.error(f"Carbon scenario validation failed: {exc}")
    st.subheader("Facility emissions & resource trend")
    st.caption("Period changes compare consecutive uploaded observations per facility. No missing periods are interpolated; percentage changes from a zero baseline remain unavailable.")
    try:
        trend = build_environmental_trend(result)
        st.dataframe(trend, use_container_width=True, hide_index=True)
        st.download_button("Export environmental trend audit", trend.to_csv(index=False).encode("utf-8"), "ulil_environmental_trend.csv", "text/csv")
    except Exception as exc:
        st.error(f"Environmental trend validation failed: {exc}")
