from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

NEED_FIELDS = ["Entity", "Currency", "Scenario", "Funding Need", "Available Cash", "Collateral Credit", "Undrawn Facility"]
ACTION_FIELDS = ["Entity", "Currency", "Action", "Priority", "Capacity", "Activation Days", "Cost (bps)", "Available"]


def build_contingency_funding_plan(needs: pd.DataFrame, actions: pd.DataFrame) -> dict:
    """Allocate entity/currency liquidity needs through a transparent ordered funding waterfall."""
    if not isinstance(needs, pd.DataFrame) or needs.empty or needs.columns.has_duplicates:
        raise ValueError("Funding needs must be a non-empty DataFrame with unique columns.")
    if not set(NEED_FIELDS).issubset(needs.columns):
        raise ValueError("Funding needs require: " + ", ".join(NEED_FIELDS))
    if not isinstance(actions, pd.DataFrame) or actions.empty or actions.columns.has_duplicates:
        raise ValueError("Contingency actions must be a non-empty DataFrame with unique columns.")
    if not set(ACTION_FIELDS).issubset(actions.columns):
        raise ValueError("Contingency actions require: " + ", ".join(ACTION_FIELDS))
    n = needs[NEED_FIELDS].copy()
    a = actions[ACTION_FIELDS].copy()
    for df, cols, label in [(n, ["Entity", "Currency", "Scenario"], "Funding needs"),
                            (a, ["Entity", "Currency", "Action"], "Actions")]:
        for col in cols:
            df[col] = df[col].astype(str).str.strip()
            if df[col].eq("").any():
                raise ValueError(f"{label}: {col} cannot be blank.")
    n["Entity"] = n["Entity"].str.upper(); n["Currency"] = n["Currency"].str.upper()
    n["Scenario"] = n["Scenario"].str.upper()
    a["Entity"] = a["Entity"].str.upper(); a["Currency"] = a["Currency"].str.upper()
    a["Action"] = a["Action"].str.strip()
    numeric_need = ["Funding Need", "Available Cash", "Collateral Credit", "Undrawn Facility"]
    numeric_action = ["Priority", "Capacity", "Activation Days", "Cost (bps)"]
    for col in numeric_need: n[col] = pd.to_numeric(n[col], errors="coerce")
    for col in numeric_action: a[col] = pd.to_numeric(a[col], errors="coerce")
    if n[numeric_need].isna().any().any() or not np.isfinite(n[numeric_need].to_numpy(dtype=float)).all():
        raise ValueError("Funding need and resource amounts must be finite numbers.")
    if a[numeric_action].isna().any().any() or not np.isfinite(a[numeric_action].to_numpy(dtype=float)).all():
        raise ValueError("Action priority, capacity, activation days and cost must be finite numbers.")
    if (n[numeric_need] < 0).any().any():
        raise ValueError("Funding needs and resources cannot be negative.")
    if (a[["Priority", "Capacity", "Activation Days", "Cost (bps)"]] < 0).any().any():
        raise ValueError("Action priority, capacity, activation days and cost cannot be negative.")
    if n.duplicated(["Entity", "Currency", "Scenario"]).any():
        raise ValueError("Funding needs must be unique per Entity, Currency and Scenario.")
    if a.duplicated(["Entity", "Currency", "Action"]).any():
        raise ValueError("Action names must be unique per Entity and Currency.")
    avail = a["Available"].astype(str).str.strip().str.lower()
    if not avail.isin({"true", "false", "yes", "no", "1", "0", "available", "unavailable"}).all():
        raise ValueError("Available must be a boolean-like value.")
    a["Available Flag"] = avail.isin({"true", "yes", "1", "available"})
    plans, allocations = [], []
    for _, row in n.iterrows():
        remaining = float(row["Funding Need"])
        steps = [
            ("CASH", float(row["Available Cash"]), 0.0, 0),
            ("COLLATERAL", float(row["Collateral Credit"]), 0.0, 1),
            ("UNDRAWN FACILITY", float(row["Undrawn Facility"]), 0.0, 2),
        ]
        total_cost = 0.0
        max_activation = 0
        for source, capacity, cost_bps, priority in steps:
            used = min(remaining, capacity)
            remaining -= used
            allocations.append({"Entity": row["Entity"], "Currency": row["Currency"], "Scenario": row["Scenario"],
                                "Source": source, "Priority": priority, "Capacity": capacity, "Allocated": used,
                                "Unmet After Step": remaining, "Activation Days": 0, "Cost (bps)": cost_bps,
                                "Estimated Cost": 0.0})
        subset = a[(a["Entity"] == row["Entity"]) & (a["Currency"] == row["Currency"]) & a["Available Flag"]]
        subset = subset.sort_values(["Priority", "Activation Days", "Cost (bps)", "Action"], kind="stable")
        for _, action in subset.iterrows():
            capacity = float(action["Capacity"])
            used = min(remaining, capacity)
            remaining -= used
            cost = used * float(action["Cost (bps)"]) / 10000.0
            total_cost += cost
            if used > 0:
                max_activation = max(max_activation, int(action["Activation Days"]))
            allocations.append({"Entity": row["Entity"], "Currency": row["Currency"], "Scenario": row["Scenario"],
                                "Source": str(action["Action"]), "Priority": float(action["Priority"]),
                                "Capacity": capacity, "Allocated": used, "Unmet After Step": remaining,
                                "Activation Days": int(action["Activation Days"]), "Cost (bps)": float(action["Cost (bps)"]),
                                "Estimated Cost": cost})
        resources = float(row["Available Cash"] + row["Collateral Credit"] + row["Undrawn Facility"])
        action_alloc = sum(x["Allocated"] for x in allocations if x["Entity"] == row["Entity"] and x["Currency"] == row["Currency"] and x["Scenario"] == row["Scenario"] and x["Source"] not in {"CASH", "COLLATERAL", "UNDRAWN FACILITY"})
        funded = min(float(row["Funding Need"]), resources + action_alloc)
        plans.append({"Entity": row["Entity"], "Currency": row["Currency"], "Scenario": row["Scenario"],
                      "Funding Need": float(row["Funding Need"]), "Core Resources": resources,
                      "Contingency Actions Allocated": action_alloc, "Total Funding Allocated": funded,
                      "Residual Funding Gap": max(0.0, remaining),
                      "Funding Coverage (%)": 100.0 if row["Funding Need"] == 0 else funded / float(row["Funding Need"]) * 100,
                      "Estimated Action Cost": total_cost, "Latest Action Activation Days": max_activation,
                      "Funding Status": "FUNDED" if remaining <= 1e-9 else "FUNDING GAP"})
    plan = pd.DataFrame(plans)
    allocation = pd.DataFrame(allocations)
    if not np.isfinite(plan[["Funding Need", "Core Resources", "Contingency Actions Allocated", "Total Funding Allocated",
                             "Residual Funding Gap", "Funding Coverage (%)", "Estimated Action Cost"]].to_numpy(dtype=float)).all():
        raise ValueError("Funding plan calculation overflowed.")
    return {"plan": plan, "allocation": allocation, "actions": a, "needs": n}


def contingency_funding_page() -> None:
    st.title("Institutional Contingency Funding Plan")
    st.caption("Scenario-based funding waterfall by entity and currency. All amounts and facilities are user-supplied; no live bank or custodian connection.")
    needs_template = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Scenario":"BASE","Funding Need":1000000,"Available Cash":250000,"Collateral Credit":300000,"Undrawn Facility":200000},
        {"Entity":"FUND-A","Currency":"USD","Scenario":"SEVERE","Funding Need":1800000,"Available Cash":250000,"Collateral Credit":300000,"Undrawn Facility":200000},
    ])
    actions_template = pd.DataFrame([
        {"Entity":"FUND-A","Currency":"USD","Action":"Committed Repo","Priority":1,"Capacity":400000,"Activation Days":1,"Cost (bps)":85,"Available":"YES"},
        {"Entity":"FUND-A","Currency":"USD","Action":"Asset Sale","Priority":2,"Capacity":500000,"Activation Days":3,"Cost (bps)":140,"Available":"YES"},
        {"Entity":"FUND-A","Currency":"USD","Action":"Emergency Facility","Priority":3,"Capacity":300000,"Activation Days":2,"Cost (bps)":250,"Available":"NO"},
    ])
    st.subheader("Funding requirement and core resources")
    nf = st.file_uploader("Upload scenario funding requirements CSV", type=["csv"], key="cfp_needs")
    st.download_button("Download funding requirements template", needs_template.to_csv(index=False).encode(), "contingency_funding_needs_template.csv", "text/csv")
    needs = pd.read_csv(nf) if nf else needs_template
    st.subheader("Contingency funding actions")
    af = st.file_uploader("Upload contingency actions CSV", type=["csv"], key="cfp_actions")
    st.download_button("Download contingency actions template", actions_template.to_csv(index=False).encode(), "contingency_funding_actions_template.csv", "text/csv")
    actions = pd.read_csv(af) if af else actions_template
    if st.button("BUILD CONTINGENCY FUNDING PLAN", type="primary", key="build_contingency_funding"):
        try:
            result = build_contingency_funding_plan(needs, actions)
            st.subheader("Funding coverage by scenario")
            st.dataframe(result["plan"], use_container_width=True, hide_index=True)
            st.subheader("Funding waterfall allocation")
            st.dataframe(result["allocation"], use_container_width=True, hide_index=True)
            st.download_button("Export funding plan CSV", result["plan"].to_csv(index=False).encode(), "contingency_funding_plan.csv", "text/csv")
            st.download_button("Export waterfall allocation CSV", result["allocation"].to_csv(index=False).encode(), "contingency_funding_waterfall.csv", "text/csv")
            gaps = result["plan"][result["plan"]["Residual Funding Gap"] > 1e-9]
            if not gaps.empty:
                st.warning(f"{len(gaps)} entity/currency/scenario combination(s) retain a funding gap.")
            else:
                st.success("All supplied scenarios are funded by the entered resources and available actions.")
            st.info("Planning diagnostic only. Activation timing, legal availability, collateral eligibility, facility covenants, operational cut-offs and executable market capacity must be independently confirmed. No regulatory liquidity ratio is calculated.")
        except (ValueError, TypeError, OverflowError) as exc:
            st.error(str(exc))
