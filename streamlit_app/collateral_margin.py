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



def analyze_funding_facilities(facilities: pd.DataFrame, collateral: pd.DataFrame,
                               as_of: str | pd.Timestamp) -> dict:
    """Analyze revolving facilities, shared borrowing bases, maturity buckets and funding costs."""
    fcols = ["Facility", "Currency", "Collateral Pool", "Commitment", "Drawn",
             "Rate %", "Unused Fee %", "Maturity Date", "Covenant Metric", "Covenant Limit"]
    ccols = ["Collateral Pool", "Asset", "Market Value", "Eligible", "Haircut %", "Advance Rate %"]
    if not isinstance(facilities, pd.DataFrame) or not set(fcols).issubset(facilities.columns):
        raise ValueError("Facility schedule requires: " + ", ".join(fcols))
    if not isinstance(collateral, pd.DataFrame) or not set(ccols).issubset(collateral.columns):
        raise ValueError("Collateral schedule requires: " + ", ".join(ccols))
    if facilities.empty or collateral.empty:
        raise ValueError("Facility and collateral schedules cannot be empty.")
    asof = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(asof):
        raise ValueError("As-of date is invalid.")
    f = facilities[fcols].copy()
    c = collateral[ccols].copy()
    for frame, cols in [(f, ["Commitment", "Drawn", "Rate %", "Unused Fee %", "Covenant Metric", "Covenant Limit"]),
                        (c, ["Market Value", "Haircut %", "Advance Rate %"])]:
        for col in cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        values = frame[cols].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("All funding and collateral numeric inputs must be finite.")
    for frame, col in [(f, "Currency"), (f, "Collateral Pool"), (f, "Facility"), (c, "Collateral Pool"), (c, "Asset")]:
        frame[col] = frame[col].astype(str).str.strip().str.upper()
        if frame[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    if f["Facility"].duplicated().any():
        raise ValueError("Facility names must be unique.")
    if (f[["Commitment", "Drawn", "Rate %", "Unused Fee %", "Covenant Metric", "Covenant Limit"]] < 0).any().any():
        raise ValueError("Funding amounts, rates and covenant metrics cannot be negative.")
    if (f["Drawn"] > f["Commitment"]).any():
        raise ValueError("Drawn amount cannot exceed facility commitment.")
    if (f[["Rate %", "Unused Fee %"]] > 100).any().any():
        raise ValueError("Interest and unused fee rates cannot exceed 100%.")
    if (c["Market Value"] < 0).any() or ((c[["Haircut %", "Advance Rate %"]] < 0) | (c[["Haircut %", "Advance Rate %"]] > 100)).any().any():
        raise ValueError("Collateral value must be non-negative; haircut and advance rate must be 0–100%.")
    c["Eligible Flag"] = c["Eligible"].astype(str).str.strip().str.lower().isin({"true","1","yes","y","eligible"})
    c["Net Eligible Value"] = np.where(c["Eligible Flag"], c["Market Value"] * (1-c["Haircut %"]/100), 0.0)
    c["Borrowing Base Contribution"] = c["Net Eligible Value"] * c["Advance Rate %"] / 100
    pool = c.groupby("Collateral Pool", as_index=False).agg(
        **{"Gross Collateral":("Market Value","sum"), "Net Eligible Collateral":("Net Eligible Value","sum"),
           "Borrowing Base":("Borrowing Base Contribution","sum")})
    drawn_pool = f.groupby("Collateral Pool", as_index=False)["Drawn"].sum().rename(columns={"Drawn":"Total Drawn"})
    pool = pool.merge(drawn_pool, on="Collateral Pool", how="left")
    pool["Total Drawn"] = pool["Total Drawn"].fillna(0.0)
    pool["Borrowing Base Headroom"] = pool["Borrowing Base"] - pool["Total Drawn"]
    pool["Borrowing Base Deficit"] = (-pool["Borrowing Base Headroom"]).clip(lower=0)
    f["Maturity Date"] = pd.to_datetime(f["Maturity Date"], errors="coerce")
    if f["Maturity Date"].isna().any():
        raise ValueError("Every facility needs a valid maturity date.")
    f["Days to Maturity"] = (f["Maturity Date"].dt.normalize() - asof.normalize()).dt.days
    f["Maturity Bucket"] = pd.cut(f["Days to Maturity"], bins=[-np.inf,0,30,90,180,365,np.inf],
                                  labels=["Overdue","0–30D","31–90D","91–180D","181–365D",">365D"])
    f["Undrawn Commitment"] = f["Commitment"] - f["Drawn"]
    f["Annual Interest Cost"] = f["Drawn"] * f["Rate %"] / 100
    f["Annual Unused Fee"] = f["Undrawn Commitment"] * f["Unused Fee %"] / 100
    f["Annual Total Funding Cost"] = f["Annual Interest Cost"] + f["Annual Unused Fee"]
    f["Covenant Headroom"] = f["Covenant Limit"] - f["Covenant Metric"]
    f["Covenant Status"] = np.where(f["Covenant Headroom"] >= 0, "WITHIN LIMIT", "BREACH")
    maturity = f.groupby("Maturity Bucket", observed=False, as_index=False).agg(
        **{"Facility Count":("Facility","count"), "Commitment":("Commitment","sum"),
           "Drawn":("Drawn","sum"), "Undrawn":("Undrawn Commitment","sum")})
    return {"facilities":f, "collateral":c, "borrowing_base":pool, "maturity_ladder":maturity,
            "total_commitment":float(f["Commitment"].sum()), "total_drawn":float(f["Drawn"].sum()),
            "total_undrawn":float(f["Undrawn Commitment"].sum()),
            "annual_funding_cost":float(f["Annual Total Funding Cost"].sum()),
            "weighted_drawn_rate":float(np.average(f["Rate %"], weights=f["Drawn"])) if f["Drawn"].sum()>0 else 0.0,
            "borrowing_base_deficit":float(pool["Borrowing Base Deficit"].sum()),
            "covenant_breaches":int(f["Covenant Status"].eq("BREACH").sum())}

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
    st.divider()
    st.subheader("Revolving Facilities, Borrowing Base & Debt Maturity")
    st.caption("Illustrative facility and collateral schedules. Covenant metric definitions, advance rates and fees must be supplied from executed agreements.")
    facility_template = pd.DataFrame([
        {"Facility":"RCF-USD-01","Currency":"USD","Collateral Pool":"POOL-A","Commitment":10_000_000,"Drawn":4_000_000,"Rate %":7.5,"Unused Fee %":0.5,"Maturity Date":"2027-06-30","Covenant Metric":2.5,"Covenant Limit":3.5},
        {"Facility":"RCF-IDR-01","Currency":"IDR","Collateral Pool":"POOL-B","Commitment":50_000_000_000,"Drawn":20_000_000_000,"Rate %":9.0,"Unused Fee %":0.25,"Maturity Date":"2027-12-31","Covenant Metric":2.0,"Covenant Limit":3.0},
    ])
    collateral_template = pd.DataFrame([
        {"Collateral Pool":"POOL-A","Asset":"USD GOV BOND","Market Value":8_000_000,"Eligible":"yes","Haircut %":5,"Advance Rate %":90},
        {"Collateral Pool":"POOL-B","Asset":"IDR RECEIVABLES","Market Value":30_000_000_000,"Eligible":"yes","Haircut %":20,"Advance Rate %":75},
    ])
    with st.expander("Edit funding facility and collateral inputs", expanded=False):
        facilities_in = st.data_editor(facility_template, num_rows="dynamic", use_container_width=True, key="ulil_facility_schedule")
        collateral_in = st.data_editor(collateral_template, num_rows="dynamic", use_container_width=True, key="ulil_borrowing_base_collateral")
        as_of_funding = st.date_input("Funding analysis as-of date", value=pd.Timestamp.today().date(), key="ulil_funding_asof")
    if st.button("RUN FUNDING & MATURITY ANALYSIS", key="run_funding_facilities"):
        try:
            funding = analyze_funding_facilities(facilities_in, collateral_in, as_of_funding)
            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Total commitment", f"{funding['total_commitment']:,.0f}")
            m2.metric("Drawn", f"{funding['total_drawn']:,.0f}")
            m3.metric("Undrawn", f"{funding['total_undrawn']:,.0f}")
            m4.metric("Annual funding cost", f"{funding['annual_funding_cost']:,.0f}")
            m5.metric("Borrowing-base deficit", f"{funding['borrowing_base_deficit']:,.0f}")
            st.caption(f"Weighted drawn rate: {funding['weighted_drawn_rate']:.2f}% · Covenant breaches: {funding['covenant_breaches']}")
            st.markdown("**Debt maturity ladder**")
            st.dataframe(funding["maturity_ladder"], use_container_width=True, hide_index=True)
            st.markdown("**Facility & covenant headroom**")
            st.dataframe(funding["facilities"], use_container_width=True, hide_index=True)
            st.markdown("**Borrowing base by collateral pool**")
            st.dataframe(funding["borrowing_base"], use_container_width=True, hide_index=True)
            st.download_button("Export funding analysis", funding["facilities"].to_csv(index=False).encode(), "ulil_funding_facility_analysis.csv", "text/csv")
            st.download_button("Export borrowing base", funding["borrowing_base"].to_csv(index=False).encode(), "ulil_borrowing_base.csv", "text/csv")
            st.session_state["ulil_funding_analysis"] = funding
        except (ValueError, TypeError, KeyError) as exc:
            st.error(str(exc))
