from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def reconcile_fund_administrator(internal: pd.DataFrame, administrator: pd.DataFrame, keys: list[str], fields: list[str], tolerances: dict[str, float] | None = None) -> pd.DataFrame:
    """Outer-join internal/admin records and classify missing, duplicate and value breaks."""
    if not isinstance(internal, pd.DataFrame) or not isinstance(administrator, pd.DataFrame):
        raise ValueError("Both reconciliation inputs must be DataFrames.")
    if internal.columns.has_duplicates or administrator.columns.has_duplicates:
        raise ValueError("Reconciliation inputs must have unique column names.")
    if not keys or not fields or len(set(keys)) != len(keys) or len(set(fields)) != len(fields) or set(keys) & set(fields):
        raise ValueError("Select distinct, non-overlapping keys and comparison fields.")
    required = list(dict.fromkeys(keys + fields))
    if not set(required).issubset(internal.columns) or not set(required).issubset(administrator.columns):
        raise ValueError("Both files must contain the selected key and comparison columns.")
    left, right = internal[required].copy(), administrator[required].copy()
    tolerances = tolerances or {}
    if not isinstance(tolerances, dict) or set(tolerances) - set(fields):
        raise ValueError("Tolerances must be a dictionary for selected comparison fields only.")
    for frame in (left, right):
        for key in keys:
            frame[key] = frame[key].astype(str).str.strip()
            if frame[key].eq("").any():
                raise ValueError("Reconciliation keys cannot be blank.")
        if frame.duplicated(keys).any():
            raise ValueError("Duplicate reconciliation keys found; resolve duplicates before matching.")
    merged = left.merge(right, on=keys, how="outer", suffixes=("_Internal", "_Administrator"), indicator=True)
    merged["Breaks"] = ""
    merged.loc[merged["_merge"].eq("left_only"), "Breaks"] = "MISSING_AT_ADMINISTRATOR"
    merged.loc[merged["_merge"].eq("right_only"), "Breaks"] = "MISSING_IN_INTERNAL"
    for field in fields:
        a, b = pd.to_numeric(merged.get(field + "_Internal"), errors="coerce"), pd.to_numeric(merged.get(field + "_Administrator"), errors="coerce")
        both = merged["_merge"].eq("both")
        invalid = both & (a.isna() | b.isna())
        diff = (a - b).abs()
        raw_tol = tolerances.get(field, 0.0)
        if isinstance(raw_tol, (bool, np.bool_)):
            raise ValueError("Tolerances must be numeric, not boolean.")
        tol = float(raw_tol)
        if tol < 0 or not np.isfinite(tol):
            raise ValueError("Tolerances must be finite and non-negative.")
        mismatch = both & ~invalid & (diff > tol)
        merged.loc[invalid, "Breaks"] = merged.loc[invalid, "Breaks"].astype(str).str.cat(pd.Series([f"INVALID_{field}" for _ in range(invalid.sum())], index=merged.index[invalid]), sep=";")
        merged.loc[mismatch, "Breaks"] = merged.loc[mismatch, "Breaks"].astype(str).str.cat(pd.Series([f"{field}_DIFFERENCE" for _ in range(mismatch.sum())], index=merged.index[mismatch]), sep=";")
    merged["Status"] = np.where(merged["Breaks"].eq(""), "MATCHED", "BREAK")
    return merged.drop(columns=["_merge"])


def assess_nav_restatement(original_nav: float, corrected_nav: float, units_outstanding: float, materiality_per_unit: float, holdings: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    vals = [original_nav, corrected_nav, units_outstanding, materiality_per_unit]
    if any(isinstance(x, (bool, np.bool_)) for x in vals):
        raise ValueError("NAV inputs must be numeric, not boolean.")
    try:
        vals = [float(x) for x in vals]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("NAV inputs must be finite numeric values.") from exc
    if not np.isfinite(vals).all() or vals[0] <= 0 or vals[1] <= 0 or vals[2] < 0 or vals[3] < 0:
        raise ValueError("NAV inputs must be finite; NAVs positive and units/materiality non-negative.")
    original_nav, corrected_nav, units_outstanding, materiality_per_unit = vals
    delta = corrected_nav - original_nav
    if not np.isfinite([delta, delta / original_nav, delta * units_outstanding]).all():
        raise ValueError("NAV restatement impact calculation overflowed.")
    summary = pd.DataFrame([{"Original NAV": original_nav, "Corrected NAV": corrected_nav, "Impact per Unit": delta, "Absolute Impact %": abs(delta / original_nav) * 100, "Fund-Level Impact": delta * units_outstanding, "Materiality Threshold / Unit": materiality_per_unit, "Review Flag": "REVIEW_REQUIRED" if abs(delta) >= materiality_per_unit else "BELOW_CONFIGURED_THRESHOLD"}])
    investor = pd.DataFrame(columns=["Investor ID", "Units", "Investor Impact"])
    if holdings is not None:
        if not isinstance(holdings, pd.DataFrame) or holdings.columns.has_duplicates:
            raise ValueError("Investor holdings must be a DataFrame with unique columns.")
    if holdings is not None and not holdings.empty:
        if not {"Investor ID", "Units"}.issubset(holdings.columns):
            raise ValueError("Holdings require Investor ID and Units.")
        investor = holdings[["Investor ID", "Units"]].copy()
        investor["Units"] = pd.to_numeric(investor["Units"], errors="coerce")
        if investor["Units"].isna().any() or not np.isfinite(investor["Units"].to_numpy(dtype=float)).all() or (investor["Units"] < 0).any():
            raise ValueError("Investor units must be finite and non-negative.")
        investor["Investor Impact"] = investor["Units"] * delta
        if not np.isfinite(investor["Investor Impact"].to_numpy(dtype=float)).all():
            raise ValueError("Investor NAV impact calculation overflowed.")
    return summary, investor


def build_regulatory_reporting_pack(portfolio: pd.DataFrame, investors: pd.DataFrame, cash: pd.DataFrame, required_fields: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_fields = required_fields or {"Portfolio": ["Fund", "Asset Class", "Country", "Market Value"], "Investors": ["Investor ID", "Fund", "Units"], "Cash": ["Fund", "Currency", "Balance"]}
    sources = {"Portfolio": portfolio, "Investors": investors, "Cash": cash}
    for name, frame in sources.items():
        if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
            raise ValueError(f"{name} must be a DataFrame with unique columns.")
    checks = []
    for name, fields in required_fields.items():
        frame = sources.get(name)
        if frame is None:
            checks.append({"Dataset": name, "Rows": 0, "Missing Columns": ", ".join(fields), "Missing Critical Values": 0, "Status": "MISSING_DATASET"})
            continue
        missing_cols = [c for c in fields if c not in frame.columns]
        missing_values = int(frame[fields].isna().any(axis=1).sum()) if not missing_cols else 0
        checks.append({"Dataset": name, "Rows": len(frame), "Missing Columns": ", ".join(missing_cols), "Missing Critical Values": missing_values, "Status": "PASS" if not missing_cols and missing_values == 0 else "REVIEW"})
    completeness = pd.DataFrame(checks)
    exposure = pd.DataFrame()
    if {"Fund", "Asset Class", "Country", "Market Value"}.issubset(portfolio.columns):
        p = portfolio.copy()
        p["Market Value"] = pd.to_numeric(p["Market Value"], errors="coerce")
        if p["Market Value"].isna().any() or not np.isfinite(p["Market Value"].to_numpy(dtype=float)).all():
            raise ValueError("Portfolio market values must be finite numbers.")
        exposure = p.groupby(["Fund", "Asset Class", "Country"], dropna=False, as_index=False)["Market Value"].sum()
        if not np.isfinite(exposure["Market Value"].to_numpy(dtype=float)).all():
            raise ValueError("Aggregated fund exposures overflowed.")
        totals = exposure.groupby("Fund")["Market Value"].transform("sum")
        if not np.isfinite(totals.to_numpy(dtype=float)).all():
            raise ValueError("Fund exposure totals overflowed.")
        exposure["Fund Exposure %"] = np.where(totals.abs() > 1e-12, exposure["Market Value"] / totals * 100, np.nan)
    return completeness, exposure


def profile_institutional_data_sources(sources: dict[str, pd.DataFrame], key_fields: dict[str, list[str]] | None = None) -> pd.DataFrame:
    key_fields = key_fields or {}
    if not isinstance(sources, dict) or not isinstance(key_fields or {}, dict):
        raise ValueError("Sources and key fields must be dictionaries.")
    rows = []
    for name, frame in sources.items():
        if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
            raise ValueError(f"{name} must be a DataFrame with unique columns.")
        keys = key_fields.get(name, [])
        missing_keys = [k for k in keys if k not in frame.columns]
        duplicate_keys = int(frame.duplicated(keys).sum()) if keys and not missing_keys else 0
        rows.append({"Source": name, "Rows": len(frame), "Columns": len(frame.columns), "Duplicate Key Rows": duplicate_keys, "Missing Key Columns": ", ".join(missing_keys), "Null Cells": int(frame.isna().sum().sum()), "Status": "REVIEW" if duplicate_keys or missing_keys or frame.empty else "READY"})
    return pd.DataFrame(rows)


def fund_admin_controls_page():
    st.title("Fund Administrator Reconciliation & NAV Error Control")
    st.caption("Operational control workbench — uploaded data only; not a certified administrator, regulator or filing connection.")
    tabs = st.tabs(["Administrator Reconciliation", "NAV Error & Restatement", "Regulatory Reporting Pack", "Data Integration Quality"])
    with tabs[0]:
        st.subheader("Internal vs administrator records")
        left = st.data_editor(pd.DataFrame({"Record ID": ["FUND-001"], "NAV": [10.25], "Units": [1000000.0], "Cash": [250000.0]}), num_rows="dynamic", key="fac_internal")
        right = st.data_editor(pd.DataFrame({"Record ID": ["FUND-001"], "NAV": [10.24], "Units": [1000000.0], "Cash": [250000.0]}), num_rows="dynamic", key="fac_admin")
        keys = st.multiselect("Matching keys", list(left.columns), default=["Record ID"], key="fac_keys")
        fields = st.multiselect("Fields to compare", [c for c in left.columns if c in right.columns and c not in keys], default=[c for c in ["NAV", "Units", "Cash"] if c in left.columns and c not in keys], key="fac_fields")
        if st.button("Run administrator reconciliation", key="fac_reconcile"):
            try:
                result = reconcile_fund_administrator(left, right, keys, fields)
                st.dataframe(result, use_container_width=True)
                st.download_button("Download reconciliation CSV", result.to_csv(index=False), "fund_admin_reconciliation.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
    with tabs[1]:
        st.subheader("NAV correction impact assessment")
        c1, c2, c3, c4 = st.columns(4)
        original = c1.number_input("Original NAV", min_value=0.000001, value=10.25, format="%.6f")
        corrected = c2.number_input("Corrected NAV", min_value=0.000001, value=10.20, format="%.6f")
        units = c3.number_input("Fund units outstanding", min_value=0.0, value=1000000.0)
        threshold = c4.number_input("Review threshold per unit", min_value=0.0, value=0.01, format="%.6f")
        h = st.data_editor(pd.DataFrame({"Investor ID": ["INV-001", "INV-002"], "Units": [50000.0, 25000.0]}), num_rows="dynamic", key="fac_nav_holdings")
        if st.button("Calculate NAV restatement impact", key="fac_nav_run"):
            try:
                summary, impacts = assess_nav_restatement(original, corrected, units, threshold, h)
                st.dataframe(summary, use_container_width=True)
                st.dataframe(impacts, use_container_width=True)
                st.download_button("Download investor impact CSV", impacts.to_csv(index=False), "nav_restatement_investor_impact.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
    with tabs[2]:
        st.subheader("Configurable reporting data pack")
        p = st.data_editor(pd.DataFrame({"Fund": ["Fund A"], "Asset Class": ["Equity"], "Country": ["Indonesia"], "Market Value": [1000000.0]}), num_rows="dynamic", key="fac_report_p")
        i = st.data_editor(pd.DataFrame({"Investor ID": ["INV-001"], "Fund": ["Fund A"], "Units": [100000.0]}), num_rows="dynamic", key="fac_report_i")
        cash = st.data_editor(pd.DataFrame({"Fund": ["Fund A"], "Currency": ["IDR"], "Balance": [250000.0]}), num_rows="dynamic", key="fac_report_cash")
        if st.button("Build reporting data pack", key="fac_report_run"):
            try:
                checks, exposure = build_regulatory_reporting_pack(p, i, cash)
                st.markdown("**Completeness checks**"); st.dataframe(checks, use_container_width=True)
                st.markdown("**Portfolio exposure summary**"); st.dataframe(exposure, use_container_width=True)
                st.download_button("Download completeness CSV", checks.to_csv(index=False), "regulatory_pack_completeness.csv", "text/csv")
                st.download_button("Download exposure CSV", exposure.to_csv(index=False), "regulatory_pack_exposure.csv", "text/csv")
            except Exception as exc:
                st.error(str(exc))
    with tabs[3]:
        st.subheader("Source profiling and data quality")
        source_a = st.data_editor(pd.DataFrame({"Record ID": ["001", "002"], "Value": [100.0, 120.0]}), num_rows="dynamic", key="fac_source_a")
        source_b = st.data_editor(pd.DataFrame({"Record ID": ["001", "001"], "Value": [100.0, 101.0]}), num_rows="dynamic", key="fac_source_b")
        if st.button("Profile source quality", key="fac_profile_run"):
            result = profile_institutional_data_sources({"Internal Ledger": source_a, "Administrator Feed": source_b}, {"Internal Ledger": ["Record ID"], "Administrator Feed": ["Record ID"]})
            st.dataframe(result, use_container_width=True)
            st.download_button("Download source quality CSV", result.to_csv(index=False), "institutional_data_quality.csv", "text/csv")
