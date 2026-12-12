from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = ["Symbol", "Position Market Value", "Asset Class", "Collateral Eligible", "Haircut %", "Initial Margin %", "Maintenance Margin %", "Concentration Group"]


def calculate_margin(
    positions: pd.DataFrame,
    concentration_threshold: float = 0.20,
    concentration_addon_pct: float = 0.05,
    stress_shock_pct: float = 0.10,
) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in positions.columns]
    if missing:
        raise ValueError("Kolom wajib tidak tersedia: " + ", ".join(missing))
    df = positions[REQUIRED].copy()
    if df.empty:
        raise ValueError("Data posisi kosong.")
    for col in ["Position Market Value", "Haircut %", "Initial Margin %", "Maintenance Margin %"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    numeric = df[["Position Market Value", "Haircut %", "Initial Margin %", "Maintenance Margin %"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Input numerik harus finite.")
    if (df["Position Market Value"] < 0).any():
        raise ValueError("Position Market Value tidak boleh negatif.")
    for col in ["Haircut %", "Initial Margin %", "Maintenance Margin %"]:
        if ((df[col] < 0) | (df[col] > 100)).any():
            raise ValueError(f"{col} harus berada pada rentang 0–100%.")
    if (df["Maintenance Margin %"] > df["Initial Margin %"]).any():
        raise ValueError("Maintenance margin tidak boleh melebihi initial margin.")
    if df["Symbol"].astype(str).str.strip().eq("").any() or df["Asset Class"].astype(str).str.strip().eq("").any():
        raise ValueError("Symbol dan Asset Class wajib diisi.")
    eligible = df["Collateral Eligible"].astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y", "eligible"})
    df["Eligible Collateral Value"] = np.where(eligible, df["Position Market Value"] * (1 - df["Haircut %"] / 100), 0.0)
    df["Initial Margin Requirement"] = df["Position Market Value"] * df["Initial Margin %"] / 100
    df["Maintenance Margin Requirement"] = df["Position Market Value"] * df["Maintenance Margin %"] / 100
    df["Stress Loss"] = df["Position Market Value"] * float(stress_shock_pct)
    if not np.isfinite([concentration_threshold, concentration_addon_pct, stress_shock_pct]).all():
        raise ValueError("Parameter stress harus finite.")
    if not 0 < concentration_threshold <= 1 or not 0 <= concentration_addon_pct <= 1 or not 0 <= stress_shock_pct <= 1:
        raise ValueError("Threshold harus (0,1], addon dan stress harus [0,1].")
    group_totals = df.groupby("Concentration Group", dropna=False)["Position Market Value"].transform("sum")
    portfolio_total = float(df["Position Market Value"].sum())
    df["Concentration Weight"] = group_totals / portfolio_total if portfolio_total else 0.0
    df["Concentration Add-on"] = np.where(
        df["Concentration Weight"] > concentration_threshold,
        df["Position Market Value"] * concentration_addon_pct,
        0.0,
    )
    df["Stressed Margin Requirement"] = df["Maintenance Margin Requirement"] + df["Stress Loss"] + df["Concentration Add-on"]
    return df


def margin_summary(result: pd.DataFrame, available_cash: float = 0.0) -> dict:
    cash = float(available_cash)
    if not np.isfinite(cash) or cash < 0:
        raise ValueError("Available cash harus finite dan tidak negatif.")
    initial = float(result["Initial Margin Requirement"].sum())
    maintenance = float(result["Maintenance Margin Requirement"].sum())
    collateral = float(result["Eligible Collateral Value"].sum())
    stressed = float(result["Stressed Margin Requirement"].sum())
    resources = cash + collateral
    return {
        "gross_exposure": float(result["Position Market Value"].sum()),
        "eligible_collateral": collateral,
        "initial_requirement": initial,
        "maintenance_requirement": maintenance,
        "stressed_requirement": stressed,
        "available_cash": cash,
        "resources": resources,
        "initial_headroom": resources - initial,
        "maintenance_headroom": resources - maintenance,
        "stress_headroom": resources - stressed,
        "margin_call": max(0.0, stressed - resources),
    }


def collateral_margin_page() -> None:
    st.title("Collateral & Margin Management")
    st.caption("Scenario-based margin and collateral calculator. Haircuts and margin rates must come from your broker, CCP or internal risk policy; this module does not connect to a clearing house.")
    template = pd.DataFrame([
        {"Symbol":"IDX-EQ-01","Position Market Value":2_000_000_000,"Asset Class":"Equity","Collateral Eligible":"yes","Haircut %":25,"Initial Margin %":40,"Maintenance Margin %":30,"Concentration Group":"IDX Equities"},
        {"Symbol":"UST-01","Position Market Value":1_000_000_000,"Asset Class":"Government Bond","Collateral Eligible":"yes","Haircut %":5,"Initial Margin %":10,"Maintenance Margin %":7,"Concentration Group":"Gov Bonds"},
        {"Symbol":"CRYPTO-01","Position Market Value":250_000_000,"Asset Class":"Digital Asset","Collateral Eligible":"no","Haircut %":100,"Initial Margin %":60,"Maintenance Margin %":45,"Concentration Group":"Digital Assets"},
    ])
    st.download_button("Download CSV template", template.to_csv(index=False).encode(), "ulil_collateral_margin_template.csv", "text/csv")
    upload = st.file_uploader("Upload position and collateral CSV", type=["csv"], key="collateral_margin_csv")
    positions = pd.read_csv(upload) if upload else template
    c1, c2, c3 = st.columns(3)
    with c1:
        cash = st.number_input("Available cash / cash margin", min_value=0.0, value=500_000_000.0, step=50_000_000.0)
    with c2:
        shock = st.slider("Portfolio stress shock", 0, 50, 10) / 100
        threshold = st.slider("Concentration threshold", 5, 100, 20) / 100
    with c3:
        addon = st.slider("Concentration add-on", 0, 50, 5) / 100
    try:
        result = calculate_margin(positions, threshold, addon, shock)
        summary = margin_summary(result, cash)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        return
    a,b,c,d = st.columns(4)
    a.metric("Eligible collateral", f"{summary['eligible_collateral']:,.0f}")
    b.metric("Initial margin", f"{summary['initial_requirement']:,.0f}")
    c.metric("Stressed requirement", f"{summary['stressed_requirement']:,.0f}")
    d.metric("Margin call / gap", f"{summary['margin_call']:,.0f}", delta="Shortfall" if summary["margin_call"] else "Covered")
    st.subheader("Margin headroom")
    st.dataframe(pd.DataFrame([
        {"Scenario":"Initial margin","Requirement":summary["initial_requirement"],"Resources":summary["resources"],"Headroom":summary["initial_headroom"]},
        {"Scenario":"Maintenance margin","Requirement":summary["maintenance_requirement"],"Resources":summary["resources"],"Headroom":summary["maintenance_headroom"]},
        {"Scenario":"Stressed margin","Requirement":summary["stressed_requirement"],"Resources":summary["resources"],"Headroom":summary["stress_headroom"]},
    ]), use_container_width=True, hide_index=True)
    st.subheader("Position-level collateral and margin")
    st.dataframe(result, use_container_width=True, hide_index=True)
    st.download_button("Export margin analysis", result.to_csv(index=False).encode(), "ulil_collateral_margin_analysis.csv", "text/csv")
