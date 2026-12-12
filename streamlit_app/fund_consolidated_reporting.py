from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def build_nav_bridge(opening_nav: float, investment_pnl: float, income: float = 0.0,
                     fees: float = 0.0, subscriptions: float = 0.0,
                     redemptions: float = 0.0, fx_pnl: float = 0.0,
                     other_movements: float = 0.0) -> dict:
    values = [opening_nav, investment_pnl, income, fees, subscriptions,
              redemptions, fx_pnl, other_movements]
    if not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError("All NAV bridge inputs must be finite.")
    if opening_nav < 0 or subscriptions < 0 or redemptions < 0:
        raise ValueError("Opening NAV, subscriptions and redemptions cannot be negative.")
    closing = opening_nav + investment_pnl + income - fees + subscriptions - redemptions + fx_pnl + other_movements
    rows = [
        ("Opening NAV", opening_nav), ("Investment P&L", investment_pnl),
        ("Investment income", income), ("Fees and expenses", -fees),
        ("Subscriptions", subscriptions), ("Redemptions", -redemptions),
        ("FX translation P&L", fx_pnl), ("Other movements", other_movements),
        ("Closing NAV", closing),
    ]
    return {"closing_nav": float(closing), "bridge": pd.DataFrame(rows, columns=["Movement", "Amount"])}


def reconcile_subledger_to_gl(subledger: pd.DataFrame, general_ledger: pd.DataFrame,
                              keys: list[str], amount_field: str = "Amount",
                              tolerance: float = 0.01) -> pd.DataFrame:
    if not keys:
        raise ValueError("At least one reconciliation key is required.")
    required = list(dict.fromkeys(keys + [amount_field]))
    for label, frame in [("Subledger", subledger), ("General ledger", general_ledger)]:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing columns: {', '.join(missing)}")
        if frame.duplicated(keys).any():
            raise ValueError(f"{label} contains duplicate reconciliation keys.")
    if not np.isfinite(float(tolerance)) or tolerance < 0:
        raise ValueError("Tolerance must be finite and non-negative.")
    left, right = subledger[required].copy(), general_ledger[required].copy()
    left[amount_field] = pd.to_numeric(left[amount_field], errors="coerce")
    right[amount_field] = pd.to_numeric(right[amount_field], errors="coerce")
    if left[amount_field].isna().any() or right[amount_field].isna().any():
        raise ValueError("Reconciliation amounts must be numeric.")
    merged = left.merge(right, on=keys, how="outer", suffixes=(" Subledger", " GL"), indicator=True)
    lcol, rcol = amount_field + " Subledger", amount_field + " GL"
    merged["Subledger Amount"] = merged[lcol].fillna(0.0)
    merged["GL Amount"] = merged[rcol].fillna(0.0)
    merged["Difference"] = merged["Subledger Amount"] - merged["GL Amount"]
    merged["Status"] = np.select(
        [merged["_merge"].eq("left_only"), merged["_merge"].eq("right_only"),
         merged["Difference"].abs().gt(float(tolerance))],
        ["MISSING_IN_GL", "MISSING_IN_SUBLEDGER", "VALUE_BREAK"], default="MATCHED")
    return merged.drop(columns=[lcol, rcol, "_merge"])


def translate_balances_to_base(balances: pd.DataFrame, base_currency: str,
                               stale_after_days: int = 3, as_of=None) -> pd.DataFrame:
    required = ["Account", "Currency", "Local Balance", "FX to Base", "FX Date"]
    missing = [c for c in required if c not in balances.columns]
    if missing:
        raise ValueError("Missing FX translation columns: " + ", ".join(missing))
    if not str(base_currency).strip():
        raise ValueError("Base currency is required.")
    if stale_after_days < 0:
        raise ValueError("Stale-rate threshold cannot be negative.")
    out = balances[required].copy()
    for col in ["Account", "Currency"]:
        out[col] = out[col].fillna("").astype(str).str.strip().str.upper()
    out["Local Balance"] = pd.to_numeric(out["Local Balance"], errors="coerce")
    out["FX to Base"] = pd.to_numeric(out["FX to Base"], errors="coerce")
    out["FX Date"] = pd.to_datetime(out["FX Date"], errors="coerce")
    if out[["Local Balance", "FX to Base"]].isna().any().any() or not np.isfinite(out[["Local Balance", "FX to Base"]].to_numpy(dtype=float)).all():
        raise ValueError("Balances and FX rates must be finite numeric values.")
    if (out["FX to Base"] <= 0).any() or out["FX Date"].isna().any() or out["Account"].eq("").any() or out["Currency"].eq("").any():
        raise ValueError("FX rates/dates and account/currency fields must be valid.")
    base = str(base_currency).strip().upper()
    out.loc[out["Currency"].eq(base), "FX to Base"] = 1.0
    out["Base Currency"] = base
    out["Base Balance"] = out["Local Balance"] * out["FX to Base"]
    cutoff = pd.Timestamp(as_of if as_of is not None else pd.Timestamp.utcnow().date()).normalize()
    out["FX Age Days"] = (cutoff - out["FX Date"].dt.normalize()).dt.days
    out["FX Status"] = np.where(out["Currency"].eq(base), "BASE_CURRENCY",
                         np.where(out["FX Age Days"] < 0, "FUTURE_RATE",
                         np.where(out["FX Age Days"] > stale_after_days, "STALE_RATE", "CURRENT")))
    return out


def build_capital_activity_bridge(opening_capital: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    for label, frame, required in [
        ("Opening capital", opening_capital, ["Investor ID", "Opening Capital"]),
        ("Capital activity", activity, ["Investor ID", "Activity Type", "Amount"]),
    ]:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing columns: {', '.join(missing)}")
    opening = opening_capital[["Investor ID", "Opening Capital"]].copy()
    opening["Opening Capital"] = pd.to_numeric(opening["Opening Capital"], errors="coerce")
    if opening["Investor ID"].astype(str).duplicated().any() or opening["Opening Capital"].isna().any():
        raise ValueError("Opening investor IDs must be unique and capital numeric.")
    tx = activity[["Investor ID", "Activity Type", "Amount"]].copy()
    tx["Investor ID"] = tx["Investor ID"].astype(str).str.strip()
    tx["Activity Type"] = tx["Activity Type"].astype(str).str.strip().str.upper()
    tx["Amount"] = pd.to_numeric(tx["Amount"], errors="coerce")
    if tx["Amount"].isna().any() or not np.isfinite(tx["Amount"].to_numpy(dtype=float)).all() or (tx["Amount"] < 0).any():
        raise ValueError("Capital activity amounts must be finite and non-negative.")
    if not tx["Activity Type"].isin(["SUBSCRIPTION", "REDEMPTION"]).all():
        raise ValueError("Activity Type must be SUBSCRIPTION or REDEMPTION.")
    unknown = sorted(set(tx["Investor ID"]) - set(opening["Investor ID"].astype(str)))
    if unknown:
        raise ValueError("Unknown investor IDs: " + ", ".join(unknown))
    tx["Signed Amount"] = np.where(tx["Activity Type"].eq("SUBSCRIPTION"), tx["Amount"], -tx["Amount"])
    movement = tx.groupby("Investor ID")["Signed Amount"].sum()
    result = opening.copy()
    result["Net Activity"] = result["Investor ID"].astype(str).map(movement).fillna(0.0)
    result["Closing Capital"] = result["Opening Capital"] + result["Net Activity"]
    if (result["Closing Capital"] < -0.01).any():
        raise ValueError("Redemptions exceed opening capital plus subscriptions for at least one investor.")
    return result


def build_consolidated_report(nav_bridge: dict, gl_reconciliation: pd.DataFrame,
                              translated_balances: pd.DataFrame,
                              capital_bridge: pd.DataFrame) -> dict:
    if "closing_nav" not in nav_bridge or "bridge" not in nav_bridge:
        raise ValueError("A valid NAV bridge result is required.")
    breaks = int((~gl_reconciliation["Status"].eq("MATCHED")).sum()) if "Status" in gl_reconciliation else 0
    stale = int(translated_balances["FX Status"].isin(["STALE_RATE", "FUTURE_RATE"]).sum()) if "FX Status" in translated_balances else 0
    return {
        "summary": pd.DataFrame([
            ("Closing NAV", float(nav_bridge["closing_nav"])),
            ("GL reconciliation breaks", breaks),
            ("Stale/future FX rates", stale),
            ("Investor closing capital", float(capital_bridge["Closing Capital"].sum())),
            ("NAV less investor capital", float(nav_bridge["closing_nav"] - capital_bridge["Closing Capital"].sum())),
        ], columns=["Control", "Value"]),
        "nav_bridge": nav_bridge["bridge"],
        "gl_reconciliation": gl_reconciliation,
        "fx_translation": translated_balances,
        "investor_capital": capital_bridge,
    }


def fund_consolidated_reporting_page() -> None:
    st.title("Fund Consolidated Reporting & NAV Control")
    st.caption("Consolidated operational reporting from user-supplied records; outputs require independent review before accounting or investor use.")
    tabs = st.tabs(["NAV Bridge", "Subledger vs GL", "Multi-Currency Translation", "Investor Capital", "Consolidated Pack"])
    with tabs[0]:
        cols = st.columns(4)
        labels = ["Opening NAV", "Investment P&L", "Income", "Fees", "Subscriptions", "Redemptions", "FX P&L", "Other"]
        defaults = [1000000.0, 25000.0, 5000.0, 3000.0, 50000.0, 20000.0, -1500.0, 0.0]
        vals = []
        for i, (label, default) in enumerate(zip(labels, defaults)):
            with cols[i % 4]:
                vals.append(st.number_input(label, value=default, key=f"fund_nav_bridge_{i}"))
        if st.button("Build NAV bridge", key="fund_build_nav_bridge"):
            try:
                result = build_nav_bridge(*vals)
                st.metric("Closing NAV", f"{result['closing_nav']:,.2f}")
                st.dataframe(result["bridge"], use_container_width=True, hide_index=True)
                st.download_button("Download NAV bridge CSV", result["bridge"].to_csv(index=False).encode(), "fund_nav_bridge.csv", "text/csv")
            except ValueError as exc:
                st.error(str(exc))
    with tabs[1]:
        st.write("Upload subledger and GL CSV files with common key columns and an Amount field.")
        left, right = st.columns(2)
        with left: sub_file = st.file_uploader("Subledger CSV", type=["csv"], key="fund_consol_sub")
        with right: gl_file = st.file_uploader("General ledger CSV", type=["csv"], key="fund_consol_gl")
        if sub_file and gl_file:
            sub, gl = pd.read_csv(sub_file), pd.read_csv(gl_file)
            keys_text = st.text_input("Reconciliation key columns (comma-separated)", "Account Code, Currency")
            tol = st.number_input("Absolute tolerance", min_value=0.0, value=0.01, step=0.01)
            if st.button("Reconcile subledger to GL", key="fund_consol_reconcile"):
                try:
                    result = reconcile_subledger_to_gl(sub, gl, [x.strip() for x in keys_text.split(",") if x.strip()], tolerance=tol)
                    st.dataframe(result, use_container_width=True, hide_index=True)
                    st.download_button("Download reconciliation CSV", result.to_csv(index=False).encode(), "fund_gl_reconciliation.csv", "text/csv")
                except ValueError as exc: st.error(str(exc))
    with tabs[2]:
        uploaded = st.file_uploader("Balance and FX-rate CSV", type=["csv"], key="fund_consol_fx")
        if uploaded:
            base = st.text_input("Base currency", "USD", key="fund_consol_base")
            stale = st.number_input("Stale-rate threshold (days)", min_value=0, value=3, step=1)
            if st.button("Translate balances", key="fund_consol_translate"):
                try:
                    result = translate_balances_to_base(pd.read_csv(uploaded), base, stale)
                    st.dataframe(result, use_container_width=True, hide_index=True)
                    st.download_button("Download translated balances", result.to_csv(index=False).encode(), "fund_fx_translation.csv", "text/csv")
                except ValueError as exc: st.error(str(exc))
    with tabs[3]:
        opening_file = st.file_uploader("Opening investor capital CSV", type=["csv"], key="fund_consol_opening")
        activity_file = st.file_uploader("Investor capital activity CSV", type=["csv"], key="fund_consol_activity")
        if opening_file and activity_file:
            if st.button("Build investor capital bridge", key="fund_consol_capital"):
                try:
                    result = build_capital_activity_bridge(pd.read_csv(opening_file), pd.read_csv(activity_file))
                    st.dataframe(result, use_container_width=True, hide_index=True)
                    st.download_button("Download investor capital bridge", result.to_csv(index=False).encode(), "fund_investor_capital.csv", "text/csv")
                except ValueError as exc: st.error(str(exc))
    with tabs[4]:
        st.info("Build each control tab first. The consolidated pack function combines the resulting NAV, GL, FX and investor outputs for downstream reporting.")
        st.code("build_consolidated_report(nav_bridge, gl_reconciliation, fx_translation, investor_capital)")
