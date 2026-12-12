from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def build_portfolio_control_tower(holdings: pd.DataFrame, cash: pd.DataFrame,
                                  controls: pd.DataFrame | None = None,
                                  issuer_limit: float = 0.20,
                                  asset_class_limit: float = 0.60) -> dict:
    required = ["Instrument", "Asset Class", "Issuer", "Currency", "Market Value"]
    missing = [c for c in required if c not in holdings.columns]
    if missing:
        raise ValueError("Holdings missing columns: " + ", ".join(missing))
    h = holdings[required].copy()
    for col in ["Instrument", "Asset Class", "Issuer", "Currency"]:
        h[col] = h[col].fillna("").astype(str).str.strip()
        if h[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    h["Market Value"] = pd.to_numeric(h["Market Value"], errors="coerce")
    if h["Market Value"].isna().any() or not np.isfinite(h["Market Value"].to_numpy(dtype=float)).all() or (h["Market Value"] < 0).any():
        raise ValueError("Market Value must be finite and non-negative.")
    total = float(h["Market Value"].sum())
    if total <= 0:
        raise ValueError("Total portfolio market value must be positive.")
    for name, limit in [("Issuer", issuer_limit), ("Asset class", asset_class_limit)]:
        if not np.isfinite(float(limit)) or not 0 < float(limit) <= 1:
            raise ValueError(f"{name} limit must be between 0 and 1.")
    asset = h.groupby("Asset Class", as_index=False)["Market Value"].sum()
    asset["Weight"] = asset["Market Value"] / total
    asset["Limit"] = float(asset_class_limit)
    asset["Status"] = np.where(asset["Weight"] > asset["Limit"], "BREACH", "WITHIN_LIMIT")
    issuer = h.groupby("Issuer", as_index=False)["Market Value"].sum()
    issuer["Weight"] = issuer["Market Value"] / total
    issuer["Limit"] = float(issuer_limit)
    issuer["Status"] = np.where(issuer["Weight"] > issuer["Limit"], "BREACH", "WITHIN_LIMIT")
    cash_required = ["Currency", "Available Cash", "30D Inflows", "30D Outflows"]
    missing_cash = [c for c in cash_required if c not in cash.columns]
    if missing_cash:
        raise ValueError("Cash ladder missing columns: " + ", ".join(missing_cash))
    c = cash[cash_required].copy()
    c["Currency"] = c["Currency"].fillna("").astype(str).str.strip().str.upper()
    for col in cash_required[1:]:
        c[col] = pd.to_numeric(c[col], errors="coerce")
    nums = c[cash_required[1:]].to_numpy(dtype=float)
    if c["Currency"].eq("").any() or c[cash_required[1:]].isna().any().any() or not np.isfinite(nums).all() or (c[["Available Cash", "30D Inflows", "30D Outflows"]] < 0).any().any():
        raise ValueError("Cash amounts must be finite and non-negative, with valid currencies.")
    c["30D Net Cash"] = c["Available Cash"] + c["30D Inflows"] - c["30D Outflows"]
    c["Coverage"] = np.where(c["30D Outflows"] > 0, (c["Available Cash"] + c["30D Inflows"]) / c["30D Outflows"], np.inf)
    c["Status"] = np.where(c["30D Net Cash"] < 0, "FUNDING_GAP", "COVERED")
    exceptions = []
    for _, row in issuer[issuer["Status"].eq("BREACH")].iterrows():
        exceptions.append({"Severity": "HIGH", "Control": "Issuer concentration", "Reference": row["Issuer"], "Observed": row["Weight"], "Limit": row["Limit"]})
    for _, row in asset[asset["Status"].eq("BREACH")].iterrows():
        exceptions.append({"Severity": "HIGH", "Control": "Asset-class concentration", "Reference": row["Asset Class"], "Observed": row["Weight"], "Limit": row["Limit"]})
    for _, row in c[c["Status"].eq("FUNDING_GAP")].iterrows():
        exceptions.append({"Severity": "HIGH", "Control": "30-day liquidity", "Reference": row["Currency"], "Observed": row["30D Net Cash"], "Limit": 0.0})
    if controls is not None and not controls.empty:
        needed = ["Control", "Status", "Reference"]
        missing_controls = [x for x in needed if x not in controls.columns]
        if missing_controls:
            raise ValueError("Control register missing columns: " + ", ".join(missing_controls))
        for _, row in controls.iterrows():
            status = str(row["Status"]).strip().upper()
            if status not in ["PASS", "CLOSED", "RESOLVED", "OK"]:
                exceptions.append({"Severity": "MEDIUM", "Control": str(row["Control"]), "Reference": str(row["Reference"]), "Observed": status, "Limit": "PASS/CLOSED/RESOLVED/OK"})
    ex = pd.DataFrame(exceptions, columns=["Severity", "Control", "Reference", "Observed", "Limit"])
    summary = pd.DataFrame([
        ("Portfolio market value", total),
        ("Number of positions", int(len(h))),
        ("Issuer concentration breaches", int((issuer["Status"] == "BREACH").sum())),
        ("Asset-class concentration breaches", int((asset["Status"] == "BREACH").sum())),
        ("Currencies with 30D funding gap", int((c["Status"] == "FUNDING_GAP").sum())),
        ("Total open exceptions", int(len(ex))),
        ("30D net cash (sum of currency amounts; not FX-normalized)", float(c["30D Net Cash"].sum())),
    ], columns=["Metric", "Value"])
    return {"summary": summary, "holdings": h, "asset_allocation": asset,
            "issuer_exposure": issuer, "cash_ladder": c, "exceptions": ex}


def portfolio_fund_control_tower_page() -> None:
    st.title("INSTITUTIONAL PORTFOLIO & FUND OPERATIONS CONTROL TOWER")
    st.caption("Consolidated exception dashboard using uploaded records. Currency cash totals are not aggregated into a common base without FX translation.")
    template = pd.DataFrame(columns=["Instrument", "Asset Class", "Issuer", "Currency", "Market Value"])
    st.download_button("Download holdings template", template.to_csv(index=False).encode(), "ulil_control_tower_holdings_template.csv", "text/csv")
    holdings_file = st.file_uploader("Portfolio holdings CSV", type=["csv"], key="ulil_tower_holdings")
    cash_file = st.file_uploader("Cash ladder CSV", type=["csv"], key="ulil_tower_cash")
    controls_file = st.file_uploader("Optional control register CSV", type=["csv"], key="ulil_tower_controls")
    col1, col2 = st.columns(2)
    issuer_limit = col1.number_input("Maximum issuer weight", min_value=0.01, max_value=1.0, value=0.20, step=0.01)
    asset_limit = col2.number_input("Maximum asset-class weight", min_value=0.01, max_value=1.0, value=0.60, step=0.01)
    if holdings_file and cash_file and st.button("Generate control tower", type="primary", key="ulil_generate_control_tower"):
        try:
            controls = pd.read_csv(controls_file) if controls_file else None
            report = build_portfolio_control_tower(pd.read_csv(holdings_file), pd.read_csv(cash_file), controls, issuer_limit, asset_limit)
            st.subheader("Executive control summary")
            st.dataframe(report["summary"], use_container_width=True, hide_index=True)
            tabs = st.tabs(["Exceptions", "Asset Allocation", "Issuer Exposure", "Cash Ladder", "Positions"])
            for tab, key in zip(tabs, ["exceptions", "asset_allocation", "issuer_exposure", "cash_ladder", "holdings"]):
                with tab:
                    st.dataframe(report[key], use_container_width=True, hide_index=True)
                    st.download_button(f"Download {key.replace('_',' ')} CSV", report[key].to_csv(index=False).encode(), f"ulil_{key}.csv", "text/csv", key=f"ulil_tower_download_{key}")
            if report["exceptions"].empty:
                st.success("No configured control exceptions detected.")
            else:
                st.warning(f"{len(report['exceptions'])} exception(s) require review.")
            pack = pd.concat([report["summary"].assign(Section="Summary"), report["exceptions"].assign(Section="Exceptions")], ignore_index=True, sort=False)
            st.download_button("Download executive control summary", pack.to_csv(index=False).encode(), "ulil_fund_control_tower_summary.csv", "text/csv")
        except (ValueError, KeyError) as exc:
            st.error(str(exc))
