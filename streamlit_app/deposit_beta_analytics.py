from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd

REQUIRED = [
    "Product ID", "Entity", "Customer Segment", "Currency", "Balance",
    "Current Deposit Rate %", "Previous Deposit Rate %",
    "Current Benchmark %", "Previous Benchmark %", "Asset Yield %",
    "Liquidity Premium Bps", "Reserve Cost Bps", "Servicing Cost Bps",
    "Next Reset Date", "Status",
]
SHOCK_REQUIRED = ["Currency", "Scenario", "Shock Bps"]

def analyze_deposit_beta(products: pd.DataFrame, shocks: pd.DataFrame,
                         as_of: date | str | None = None,
                         beta_floor: float = 0.0, beta_cap: float = 2.0) -> dict:
    p, s = products.copy(), shocks.copy()
    missing = [c for c in REQUIRED if c not in p.columns]
    if missing:
        raise ValueError("Product register missing columns: " + ", ".join(missing))
    missing = [c for c in SHOCK_REQUIRED if c not in s.columns]
    if missing:
        raise ValueError("Shock register missing columns: " + ", ".join(missing))
    if p.empty or s.empty:
        raise ValueError("Product and shock registers must not be empty.")
    if not np.isfinite([beta_floor, beta_cap]).all() or beta_floor < 0 or beta_cap < beta_floor:
        raise ValueError("Beta bounds must be finite, nonnegative and ordered.")
    p["Product ID"] = p["Product ID"].astype(str).str.strip()
    if p["Product ID"].eq("").any() or p["Product ID"].duplicated().any():
        raise ValueError("Product ID must be populated and unique.")
    for col in ["Currency"]:
        p[col] = p[col].astype(str).str.strip().str.upper()
        s[col] = s[col].astype(str).str.strip().str.upper()
    for col in ["Status"]:
        p[col] = p[col].astype(str).str.strip().str.upper()
    p["Customer Segment"] = p["Customer Segment"].astype(str).str.strip()
    s["Scenario"] = s["Scenario"].astype(str).str.strip()
    if p["Currency"].eq("").any() or s["Currency"].eq("").any() or s["Scenario"].eq("").any():
        raise ValueError("Currency and scenario identifiers are required.")
    if s.duplicated(["Currency", "Scenario"]).any():
        raise ValueError("Currency/scenario shock keys must be unique.")
    if not p["Status"].isin(["ACTIVE", "INACTIVE", "MATURED"]).all():
        raise ValueError("Status must be ACTIVE, INACTIVE or MATURED.")
    numeric = ["Balance", "Current Deposit Rate %", "Previous Deposit Rate %",
               "Current Benchmark %", "Previous Benchmark %", "Asset Yield %",
               "Liquidity Premium Bps", "Reserve Cost Bps", "Servicing Cost Bps"]
    for col in numeric:
        p[col] = pd.to_numeric(p[col], errors="coerce")
        if not np.isfinite(p[col]).all():
            raise ValueError(f"{col} must contain finite numeric values.")
    s["Shock Bps"] = pd.to_numeric(s["Shock Bps"], errors="coerce")
    if not np.isfinite(s["Shock Bps"]).all():
        raise ValueError("Shock Bps must contain finite numeric values.")
    if (p["Balance"] < 0).any():
        raise ValueError("Balance cannot be negative.")
    if (p[["Current Deposit Rate %", "Previous Deposit Rate %",
           "Current Benchmark %", "Previous Benchmark %", "Asset Yield %"]] < 0).any().any():
        raise ValueError("Rates and yields cannot be negative.")
    if (p[["Liquidity Premium Bps", "Reserve Cost Bps", "Servicing Cost Bps"]] < 0).any().any():
        raise ValueError("Cost add-ons cannot be negative.")
    p["Next Reset Date"] = pd.to_datetime(p["Next Reset Date"], errors="coerce").dt.normalize()
    if p["Next Reset Date"].isna().any():
        raise ValueError("Next Reset Date must contain valid dates.")
    asof = pd.Timestamp(as_of if as_of is not None else pd.Timestamp.today()).normalize()
    active = p[p["Status"].eq("ACTIVE")].copy()
    benchmark_change = active["Current Benchmark %"] - active["Previous Benchmark %"]
    deposit_change = active["Current Deposit Rate %"] - active["Previous Deposit Rate %"]
    active["Observed Benchmark Change Bps"] = benchmark_change * 100
    active["Observed Deposit Change Bps"] = deposit_change * 100
    active["Observed Deposit Beta"] = np.where(
        benchmark_change.abs() > 1e-10, deposit_change / benchmark_change, np.nan
    )
    active["Applied Beta"] = active["Observed Deposit Beta"].clip(beta_floor, beta_cap)
    active["Applied Beta"] = active["Applied Beta"].fillna(beta_floor)
    active["All-in Deposit Cost %"] = (
        active["Current Deposit Rate %"]
        + (active["Liquidity Premium Bps"] + active["Reserve Cost Bps"]
           + active["Servicing Cost Bps"]) / 100
    )
    active["Net Interest Margin Bps"] = (
        active["Asset Yield %"] - active["All-in Deposit Cost %"]
    ) * 100
    active["Annual Deposit Interest Cost"] = active["Balance"] * active["Current Deposit Rate %"] / 100
    active["Annual All-in Funding Cost"] = active["Balance"] * active["All-in Deposit Cost %"] / 100
    active["Annual Net Interest Contribution"] = (
        active["Balance"] * active["Net Interest Margin Bps"] / 10000
    )
    active["Days to Reset"] = (active["Next Reset Date"] - asof).dt.days
    active["Reset Status"] = np.select(
        [active["Days to Reset"] < 0, active["Days to Reset"] <= 30],
        ["OVERDUE", "DUE WITHIN 30D"], default="SCHEDULED"
    )
    missing_ccy = sorted(set(active["Currency"]) - set(s["Currency"]))
    scenarios = []
    for _, shock in s.iterrows():
        subset = active[active["Currency"].eq(shock["Currency"])]
        if subset.empty:
            continue
        new_benchmark = subset["Current Benchmark %"] + float(shock["Shock Bps"]) / 100
        new_deposit = (
            subset["Current Deposit Rate %"]
            + subset["Applied Beta"] * (float(shock["Shock Bps"]) / 100)
        ).clip(lower=0)
        change_cost = subset["Balance"] * (new_deposit - subset["Current Deposit Rate %"]) / 100
        scenarios.append({
            "Currency": shock["Currency"], "Scenario": shock["Scenario"],
            "Shock Bps": float(shock["Shock Bps"]),
            "Benchmark After Shock %": float(new_benchmark.mean()),
            "Deposit Rate After Shock %": float(np.average(new_deposit, weights=subset["Balance"].replace(0, 1))),
            "Annual Deposit Cost Change": float(change_cost.sum()),
            "Annual Net Contribution After Shock": float(
                (subset["Balance"] * (subset["Asset Yield %"] - (
                    new_deposit + (subset["Liquidity Premium Bps"] + subset["Reserve Cost Bps"]
                                   + subset["Servicing Cost Bps"]) / 100
                )) / 100).sum()
            ),
            "Products": int(len(subset)),
        })
    summary = active.groupby(["Currency", "Customer Segment"], as_index=False).agg(
        Products=("Product ID", "count"), Balance=("Balance", "sum"),
        Weighted_Deposit_Rate=("Current Deposit Rate %", lambda x: float(np.average(x, weights=active.loc[x.index, "Balance"])) if active.loc[x.index, "Balance"].sum() > 0 else float(x.mean())),
        Weighted_All_in_Cost=("All-in Deposit Cost %", lambda x: float(np.average(x, weights=active.loc[x.index, "Balance"])) if active.loc[x.index, "Balance"].sum() > 0 else float(x.mean())),
        Annual_Net_Contribution=("Annual Net Interest Contribution", "sum"),
    )
    return {
        "products": active, "summary": summary, "scenarios": pd.DataFrame(scenarios),
        "exceptions": pd.DataFrame([{"Type": "NO SHOCK SCENARIO FOR CURRENCY", "Currency": c} for c in missing_ccy]),
        "as_of": asof.date().isoformat(), "beta_floor": float(beta_floor), "beta_cap": float(beta_cap)
    }

def deposit_beta_page():
    import streamlit as st
    st.title("DEPOSIT BETA & CUSTOMER PRICING MARGIN ANALYTICS")
    st.caption("Deposit pass-through, funding cost, segment margin and benchmark-shock sensitivity.")
    with st.expander("Methodology & limitations", expanded=False):
        st.markdown("Observed beta = change in administered deposit rate divided by change in the supplied benchmark rate. The applied beta is clipped to the configured floor/cap and used for simple parallel-shock scenarios.")
        st.warning("User-supplied snapshots only. This is not a calibrated behavioral deposit model, FTP curve, customer-level profitability engine, regulatory IRRBB measure or live pricing recommendation. It excludes deposit decay, migration, optionality, floors/caps by contract, fees, taxes and behavioral lag estimation.")
    columns = REQUIRED
    sample = pd.DataFrame([
        ["DEP-001", "PT Example", "Retail Savings", "IDR", 5000000000, 2.5, 2.0, 6.0, 5.5, 9.0, 35, 20, 15, "2027-01-15", "ACTIVE"],
        ["DEP-002", "PT Example", "SME Current", "IDR", 2500000000, 3.5, 3.0, 6.0, 5.5, 10.0, 40, 25, 20, "2027-01-05", "ACTIVE"],
    ], columns=columns)
    st.download_button("DOWNLOAD PRODUCT TEMPLATE", sample.to_csv(index=False).encode(), "deposit_products_template.csv", "text/csv")
    shock_sample = pd.DataFrame([["IDR", "UP_100", 100], ["IDR", "DOWN_100", -100]], columns=SHOCK_REQUIRED)
    st.download_button("DOWNLOAD SHOCK TEMPLATE", shock_sample.to_csv(index=False).encode(), "deposit_shocks_template.csv", "text/csv")
    left, right = st.columns(2)
    with left: products_file = st.file_uploader("Upload deposit product CSV", type=["csv"], key="deposit_beta_products")
    with right: shocks_file = st.file_uploader("Upload currency shock CSV", type=["csv"], key="deposit_beta_shocks")
    c1, c2, c3 = st.columns(3)
    with c1: as_of = st.date_input("As-of date", value=date.today(), key="deposit_beta_asof")
    with c2: beta_floor = st.number_input("Beta floor", min_value=0.0, max_value=5.0, value=0.0, step=0.1)
    with c3: beta_cap = st.number_input("Beta cap", min_value=0.0, max_value=5.0, value=2.0, step=0.1)
    if products_file is None or shocks_file is None:
        st.info("Upload kedua CSV untuk menjalankan analisis.")
        return
    try:
        result = analyze_deposit_beta(pd.read_csv(products_file), pd.read_csv(shocks_file), as_of, beta_floor, beta_cap)
    except Exception as exc:
        st.error(f"Analisis tidak dapat dijalankan: {exc}")
        return
    p = result["products"]
    k = st.columns(4)
    with k[0]: st.metric("ACTIVE PRODUCTS", f"{len(p):,}")
    with k[1]: st.metric("DEPOSIT BALANCE", f"{p['Balance'].sum():,.2f}")
    with k[2]: st.metric("ANNUAL FUNDING COST", f"{p['Annual All-in Funding Cost'].sum():,.2f}")
    with k[3]: st.metric("NET INTEREST CONTRIBUTION", f"{p['Annual Net Interest Contribution'].sum():,.2f}")
    tabs = st.tabs(["Product Economics", "Segment Summary", "Beta Scenarios", "Exceptions"])
    with tabs[0]:
        st.dataframe(p, use_container_width=True, hide_index=True)
        st.download_button("EXPORT PRODUCT ECONOMICS", p.to_csv(index=False).encode(), "deposit_product_economics.csv", "text/csv")
    with tabs[1]:
        st.dataframe(result["summary"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT SEGMENT SUMMARY", result["summary"].to_csv(index=False).encode(), "deposit_segment_summary.csv", "text/csv")
    with tabs[2]:
        st.dataframe(result["scenarios"], use_container_width=True, hide_index=True)
        if not result["scenarios"].empty:
            st.bar_chart(result["scenarios"].set_index(["Currency", "Scenario"])["Annual Deposit Cost Change"])
        st.download_button("EXPORT SCENARIOS", result["scenarios"].to_csv(index=False).encode(), "deposit_beta_scenarios.csv", "text/csv")
    with tabs[3]:
        st.dataframe(result["exceptions"], use_container_width=True, hide_index=True)
