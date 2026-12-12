from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


REQUIRED = ["Symbol", "Market Value", "Average Daily Value", "Spread bps", "Asset Class"]


def analyze_liquidity(
    holdings: pd.DataFrame,
    participation_rate: float = 0.10,
    stressed_volume_factor: float = 0.50,
    spread_multiplier: float = 2.0,
    impact_coefficient_bps: float = 25.0,
    horizon_days: int = 5,
) -> pd.DataFrame:
    """Estimate liquidation capacity from user-supplied holdings and liquidity inputs."""
    missing = [c for c in REQUIRED if c not in holdings.columns]
    if missing:
        raise ValueError("Kolom wajib tidak tersedia: " + ", ".join(missing))
    p = float(participation_rate)
    vf = float(stressed_volume_factor)
    sm = float(spread_multiplier)
    impact = float(impact_coefficient_bps)
    if isinstance(horizon_days, (bool, np.bool_)) or not isinstance(horizon_days, (int, np.integer)):
        raise ValueError("Horizon harus berupa bilangan bulat.")
    horizon = int(horizon_days)
    if not np.isfinite(p) or not 0 < p <= 1:
        raise ValueError("Participation rate harus >0 dan <=1.")
    if not np.isfinite(vf) or not 0 < vf <= 1:
        raise ValueError("Stressed volume factor harus >0 dan <=1.")
    if sm < 1 or not np.isfinite(sm):
        raise ValueError("Spread multiplier harus finite dan >=1.")
    if impact < 0 or not np.isfinite(impact):
        raise ValueError("Impact coefficient tidak boleh negatif.")
    if horizon < 1 or horizon > 365:
        raise ValueError("Horizon harus antara 1 dan 365 hari.")
    df = holdings[REQUIRED].copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df["Asset Class"] = df["Asset Class"].astype(str).str.strip()
    for col in ["Market Value", "Average Daily Value", "Spread bps"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df.empty or df["Symbol"].eq("").any() or df["Asset Class"].eq("").any():
        raise ValueError("Holdings tidak boleh kosong dan Symbol/Asset Class wajib diisi.")
    if df[["Market Value", "Average Daily Value", "Spread bps"]].isna().any().any():
        raise ValueError("Nilai numerik tidak valid atau kosong.")
    values = df[["Market Value", "Average Daily Value", "Spread bps"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (df["Market Value"] <= 0).any() or (df["Average Daily Value"] <= 0).any() or (df["Spread bps"] < 0).any():
        raise ValueError("Market Value dan ADV harus positif; spread tidak boleh negatif; semua nilai finite.")
    if df["Symbol"].duplicated().any():
        raise ValueError("Symbol harus unik; gabungkan posisi duplikat terlebih dahulu.")
    df["Daily Liquidation Capacity"] = df["Average Daily Value"] * p * vf
    df["Estimated Liquidation Days"] = df["Market Value"] / df["Daily Liquidation Capacity"]
    df["Capacity Within Horizon"] = np.minimum(df["Market Value"], df["Daily Liquidation Capacity"] * horizon)
    participation = np.minimum(p, 1.0)
    df["Estimated Cost bps"] = (df["Spread bps"] * sm / 2.0) + impact * np.sqrt(participation)
    df["Estimated Full Liquidation Cost"] = df["Market Value"] * df["Estimated Cost bps"] / 10000.0
    df["Liquidity Bucket"] = pd.cut(
        df["Estimated Liquidation Days"],
        bins=[0, 1, 3, 7, 30, np.inf],
        labels=["T+0/1", "2-3 days", "4-7 days", "8-30 days", ">30 days"],
        right=True,
        include_lowest=True,
    ).astype(str)
    return df


def redemption_summary(result: pd.DataFrame, redemption_amount: float, horizon_days: int) -> dict:
    amount = float(redemption_amount)
    if not np.isfinite(amount) or amount < 0:
        raise ValueError("Redemption harus finite dan tidak negatif.")
    total = float(result["Market Value"].sum())
    capacity = float(result["Capacity Within Horizon"].sum())
    return {
        "portfolio_value": total,
        "redemption": amount,
        "redemption_pct": amount / total if total else 0.0,
        "liquidation_capacity": capacity,
        "coverage": capacity / amount if amount > 0 else float("inf"),
        "funding_gap": max(0.0, amount - capacity),
        "horizon_days": int(horizon_days),
        "capacity_pct": capacity / total if total else 0.0,
        "estimated_cost_full": float(result["Estimated Full Liquidation Cost"].sum()),
    }



def build_redemption_liquidation_plan(result: pd.DataFrame, redemption_amount: float) -> dict:
    """Allocate a redemption to the lowest estimated-cost positions first, within horizon capacity."""
    required = {"Symbol", "Market Value", "Capacity Within Horizon", "Estimated Cost bps"}
    if not isinstance(result, pd.DataFrame) or not required.issubset(result.columns):
        raise ValueError("Liquidity result is missing required planning columns.")
    amount = float(redemption_amount)
    if not np.isfinite(amount) or amount < 0:
        raise ValueError("Redemption amount must be finite and non-negative.")
    plan = result.copy()
    numeric_cols = ["Market Value", "Capacity Within Horizon", "Estimated Cost bps"]
    for col in numeric_cols:
        plan[col] = pd.to_numeric(plan[col], errors="coerce")
    if plan.empty or not np.isfinite(plan[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError("Planning inputs must be non-empty and finite.")
    if (plan["Market Value"] < 0).any() or (plan["Capacity Within Horizon"] < 0).any() or (plan["Estimated Cost bps"] < 0).any():
        raise ValueError("Market value, capacity and estimated cost cannot be negative.")
    if plan["Symbol"].astype(str).str.strip().eq("").any() or plan["Symbol"].duplicated().any():
        raise ValueError("Planning symbols must be non-blank and unique.")
    plan["Redemption Allocation"] = 0.0
    remaining = amount
    order = plan.sort_values(["Estimated Cost bps", "Symbol"], kind="stable").index
    for idx in order:
        allocation = min(remaining, float(plan.at[idx, "Capacity Within Horizon"]))
        plan.at[idx, "Redemption Allocation"] = allocation
        remaining = max(0.0, remaining - allocation)
        if remaining <= 1e-9:
            break
    plan["Residual Market Value"] = plan["Market Value"] - plan["Redemption Allocation"]
    plan["Estimated Allocation Cost"] = plan["Redemption Allocation"] * plan["Estimated Cost bps"] / 10000.0
    plan = plan.sort_values(["Estimated Cost bps", "Symbol"], kind="stable").reset_index(drop=True)
    allocated = float(plan["Redemption Allocation"].sum())
    return {"plan": plan, "requested": amount, "allocated": allocated,
            "funding_gap": max(0.0, amount - allocated),
            "coverage": allocated / amount if amount > 0 else float("inf"),
            "estimated_execution_cost": float(plan["Estimated Allocation Cost"].sum()),
            "fully_funded": amount - allocated <= 1e-8}

def liquidity_redemption_page() -> None:
    st.title("Liquidity Stress & Redemption Capacity Engine")
    st.caption("Scenario estimate from user-supplied holdings, ADV and spreads. Not live executable liquidity or a guarantee of market depth.")
    template = pd.DataFrame([
        {"Symbol": "BBCA.JK", "Market Value": 2_000_000_000, "Average Daily Value": 500_000_000, "Spread bps": 8, "Asset Class": "IDX Equity"},
        {"Symbol": "TLKM.JK", "Market Value": 1_000_000_000, "Average Daily Value": 300_000_000, "Spread bps": 12, "Asset Class": "IDX Equity"},
        {"Symbol": "US-TBILL", "Market Value": 1_500_000_000, "Average Daily Value": 2_000_000_000, "Spread bps": 2, "Asset Class": "Fixed Income"},
    ])
    st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"), "ulil_liquidity_holdings_template.csv", "text/csv")
    upload = st.file_uploader("Upload holdings & liquidity CSV", type=["csv"], key="liquidity_redemption_csv")
    holdings = pd.read_csv(upload) if upload else template
    c1, c2, c3 = st.columns(3)
    with c1:
        participation = st.slider("Max participation vs ADV", 1, 50, 10) / 100
        volume_factor = st.slider("Stressed volume retained", 5, 100, 50) / 100
    with c2:
        spread_mult = st.slider("Spread widening multiplier", 1.0, 10.0, 2.0, 0.25)
        impact_bps = st.number_input("Impact coefficient (bps)", 0.0, 500.0, 25.0, 1.0)
    with c3:
        horizon = st.slider("Liquidation horizon (days)", 1, 30, 5)
        redemption = st.number_input("Redemption request (base currency)", min_value=0.0, value=1_000_000_000.0, step=100_000_000.0)
    try:
        result = analyze_liquidity(holdings, participation, volume_factor, spread_mult, impact_bps, horizon)
        summary = redemption_summary(result, redemption, horizon)
        plan = build_redemption_liquidation_plan(result, redemption)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        return
    a, b, c, d = st.columns(4)
    a.metric("Portfolio value", f"{summary['portfolio_value']:,.0f}")
    b.metric(f"Capacity · {horizon}d", f"{summary['liquidation_capacity']:,.0f}")
    c.metric("Redemption coverage", f"{summary['coverage']:.2f}x" if np.isfinite(summary["coverage"]) else "N/A")
    d.metric("Funding gap", f"{summary['funding_gap']:,.0f}")
    st.caption(f"Capacity covers {summary['capacity_pct']:.1%} of portfolio value; requested redemption is {summary['redemption_pct']:.1%} of NAV.")
    st.subheader("Position-level liquidation analysis")
    st.dataframe(result, use_container_width=True, hide_index=True)

    st.subheader("Cost-aware redemption liquidation plan")
    st.metric("Estimated cost of planned sales", f"{plan['estimated_execution_cost']:,.0f}")
    if plan["fully_funded"]:
        st.success("Redemption can be covered within the selected horizon under the supplied ADV and spread assumptions.")
    else:
        st.warning(f"Estimated funding gap after exhausting modeled capacity: {plan['funding_gap']:,.0f}")
    st.dataframe(plan["plan"], use_container_width=True, hide_index=True)
    st.download_button("Export redemption liquidation plan", plan["plan"].to_csv(index=False).encode("utf-8"), "ulil_redemption_liquidation_plan.csv", "text/csv")
    st.subheader("Liquidity buckets")
    bucket = result.groupby("Liquidity Bucket", observed=False)["Market Value"].sum().reset_index()
    st.bar_chart(bucket.set_index("Liquidity Bucket"))
    st.subheader("Stress cost estimate")
    st.metric("Estimated cost to liquidate all holdings", f"{summary['estimated_cost_full']:,.0f}")
    st.caption("Cost estimate = half-spread × widening multiplier + square-root participation impact coefficient. ADV and spreads are user inputs; taxes, commissions, market gaps, price limits, settlement calendars and correlated selling pressure are not modeled.")
    st.download_button("Export position analysis", result.to_csv(index=False).encode("utf-8"), "ulil_liquidity_redemption_analysis.csv", "text/csv")
