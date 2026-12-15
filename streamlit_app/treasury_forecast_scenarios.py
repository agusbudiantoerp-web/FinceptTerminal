from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

FLOW_FIELDS = ["Flow ID", "Entity", "Currency", "Value Date", "Direction", "Amount", "Confidence %", "Scenario Group", "Counterparty"]
POOL_FIELDS = ["Pool ID", "Entity", "Currency", "Member Account ID", "Legally Authorized", "Effective From", "Effective To"]
ACCOUNT_FIELDS = ["Account ID", "Entity", "Currency", "Available Balance"]


def build_treasury_scenarios(flows: pd.DataFrame, opening_cash: pd.DataFrame,
                             pools: pd.DataFrame | None = None, as_of=None,
                             scenario_overrides: dict | None = None) -> dict:
    """Scenario cash forecast; legally authorized pools are visibility-only and never imply transfers."""
    if not isinstance(flows, pd.DataFrame) or flows.empty or flows.columns.has_duplicates:
        raise ValueError("Flows must be a non-empty DataFrame with unique columns.")
    if not isinstance(opening_cash, pd.DataFrame) or opening_cash.empty or opening_cash.columns.has_duplicates:
        raise ValueError("Opening cash must be a non-empty DataFrame with unique columns.")
    for frame, required, label in [(flows, FLOW_FIELDS, "Flows"), (opening_cash, ACCOUNT_FIELDS, "Opening cash")]:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{label} missing required fields: " + ", ".join(missing))
    f = flows[FLOW_FIELDS].copy()
    o = opening_cash[ACCOUNT_FIELDS].copy()
    for frame, cols, label in [(f, ["Flow ID", "Entity", "Currency", "Direction", "Scenario Group", "Counterparty"], "Flows"),
                               (o, ["Account ID", "Entity", "Currency"], "Opening cash")]:
        for col in cols:
            frame[col] = frame[col].astype(str).str.strip()
            if frame[col].eq("").any():
                raise ValueError(f"{label}: {col} cannot be blank.")
    f["Flow ID"] = f["Flow ID"].str.upper()
    o["Account ID"] = o["Account ID"].str.upper()
    for frame in (f, o):
        frame["Entity"] = frame["Entity"].str.upper()
        frame["Currency"] = frame["Currency"].str.upper()
    if f["Flow ID"].duplicated().any() or o["Account ID"].duplicated().any():
        raise ValueError("Flow IDs and Account IDs must be unique.")
    f["Direction"] = f["Direction"].str.upper()
    if not f["Direction"].isin({"INFLOW", "OUTFLOW"}).all():
        raise ValueError("Direction must be INFLOW or OUTFLOW.")
    f["Amount"] = pd.to_numeric(f["Amount"], errors="coerce")
    f["Confidence %"] = pd.to_numeric(f["Confidence %"], errors="coerce")
    f["Value Date"] = pd.to_datetime(f["Value Date"], errors="coerce")
    o["Available Balance"] = pd.to_numeric(o["Available Balance"], errors="coerce")
    if f[["Amount", "Confidence %", "Value Date"]].isna().any().any() or o["Available Balance"].isna().any():
        raise ValueError("Amounts, confidence, dates and opening balances must be valid.")
    if not np.isfinite(f[["Amount", "Confidence %"]].to_numpy(float)).all() or not np.isfinite(o["Available Balance"].to_numpy(float)).all():
        raise ValueError("Numeric inputs must be finite.")
    if (f["Amount"] < 0).any() or (o["Available Balance"] < 0).any() or not f["Confidence %"].between(0, 100).all():
        raise ValueError("Amounts/balances must be non-negative and confidence must be 0–100%.")
    if as_of is None:
        as_of = pd.Timestamp.now(tz="UTC").tz_localize(None)
    as_of = pd.Timestamp(as_of)
    if as_of.tzinfo is not None:
        as_of = as_of.tz_convert(None)
    f["Base Signed Amount"] = np.where(f["Direction"].eq("INFLOW"), f["Amount"], -f["Amount"])
    f["Days From As Of"] = (f["Value Date"].dt.normalize() - as_of.normalize()).dt.days
    overrides = scenario_overrides or {
        "BASE": {"inflow_confidence_factor": 1.0, "outflow_multiplier": 1.0, "delay_days": 0},
        "DOWNSIDE": {"inflow_confidence_factor": 0.75, "outflow_multiplier": 1.10, "delay_days": 3},
        "SEVERE": {"inflow_confidence_factor": 0.50, "outflow_multiplier": 1.25, "delay_days": 7},
    }
    rows = []
    for scenario, cfg in overrides.items():
        factor = float(cfg.get("inflow_confidence_factor", 1.0))
        out_mult = float(cfg.get("outflow_multiplier", 1.0))
        delay = int(cfg.get("delay_days", 0))
        if not 0 <= factor <= 1 or out_mult < 0 or delay < 0:
            raise ValueError(f"Invalid scenario parameters for {scenario}.")
        x = f.copy()
        x["Scenario"] = str(scenario).upper()
        x["Scenario Date"] = x["Value Date"] + pd.to_timedelta(delay, unit="D")
        inflow = x["Direction"].eq("INFLOW")
        x["Scenario Amount"] = np.where(inflow, x["Amount"] * x["Confidence %"] / 100 * factor,
                                         x["Amount"] * out_mult)
        x["Scenario Signed Amount"] = np.where(inflow, x["Scenario Amount"], -x["Scenario Amount"])
        x["Days From As Of"] = (x["Scenario Date"].dt.normalize() - as_of.normalize()).dt.days
        x["Forecast Bucket"] = pd.cut(x["Days From As Of"], [-999999, -1, 0, 1, 7, 30, 90, 999999],
            labels=["OVERDUE", "TODAY", "1D", "2-7D", "8-30D", "31-90D", ">90D"])
        rows.append(x)
    detail = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    opening = o.groupby(["Entity", "Currency"], as_index=False)["Available Balance"].sum().rename(columns={"Available Balance": "Opening Cash"})
    forecast = detail.groupby(["Scenario", "Entity", "Currency", "Forecast Bucket"], observed=False, as_index=False)["Scenario Signed Amount"].sum()
    forecast = forecast.merge(opening, on=["Entity", "Currency"], how="left", validate="many_to_one")
    forecast["Opening Cash"] = forecast["Opening Cash"].fillna(0.0)
    forecast["Cumulative Cash"] = forecast.groupby(["Scenario", "Entity", "Currency"], observed=False)["Scenario Signed Amount"].cumsum() + forecast["Opening Cash"]
    forecast["Shortfall"] = forecast["Cumulative Cash"].clip(upper=0).abs()
    pool_view = pd.DataFrame(columns=["Pool ID", "Entity", "Currency", "Member Accounts", "Eligible Cash Visibility", "Pool Status"])
    if pools is not None and not pools.empty:
        missing = [c for c in POOL_FIELDS if c not in pools.columns]
        if missing:
            raise ValueError("Pools missing required fields: " + ", ".join(missing))
        p = pools[POOL_FIELDS].copy()
        for col in ["Pool ID", "Entity", "Currency", "Member Account ID", "Legally Authorized"]:
            p[col] = p[col].astype(str).str.strip()
        p["Entity"] = p["Entity"].str.upper()
        p["Currency"] = p["Currency"].str.upper()
        p["Member Account ID"] = p["Member Account ID"].str.upper()
        p["Effective From"] = pd.to_datetime(p["Effective From"], errors="coerce")
        p["Effective To"] = pd.to_datetime(p["Effective To"], errors="coerce")
        if p[["Pool ID", "Entity", "Currency", "Member Account ID"]].eq("").any().any():
            raise ValueError("Pool identity fields cannot be blank.")
        if p.duplicated(["Pool ID", "Member Account ID"]).any():
            raise ValueError("Pool member rows must be unique.")
        if not p["Member Account ID"].isin(o["Account ID"]).all():
            raise ValueError("Pool references an unknown account.")
        if p["Effective From"].isna().any():
            raise ValueError("Pool Effective From dates must be valid.")
        active = p["Legally Authorized"].str.upper().isin({"YES", "TRUE", "1"}) & (p["Effective From"] <= as_of)
        active &= p["Effective To"].isna() | (p["Effective To"] >= as_of)
        p["Pool Status"] = np.where(active, "AUTHORIZED — VISIBILITY ONLY", "NOT AUTHORIZED / INACTIVE")
        p = p.merge(o[["Account ID", "Entity", "Currency", "Available Balance"]], left_on="Member Account ID", right_on="Account ID", suffixes=("", "_Account"), validate="many_to_one")
        mismatch = p["Entity"].ne(p["Entity_Account"]) | p["Currency"].ne(p["Currency_Account"])
        if mismatch.any():
            raise ValueError("Pool member entity/currency must match the account register.")
        p["Eligible Cash Visibility"] = np.where(active, p["Available Balance"], 0.0)
        pool_view = p.groupby(["Pool ID", "Entity", "Currency", "Pool Status"], as_index=False).agg(
            **{"Member Accounts": ("Member Account ID", "nunique"), "Eligible Cash Visibility": ("Eligible Cash Visibility", "sum")})
        pool_view = pool_view.rename(columns={"Pool Status": "Pool Status"})
    return {"detail": detail, "forecast": forecast, "opening": opening, "pools": pool_view, "as_of": as_of}


def treasury_forecast_scenarios_page():
    st.title("Treasury Forecast Scenarios & Cash Pool Visibility")
    st.caption("Scenario-based cash forecasts by legal entity and currency. Pool balances are visibility-only; no cash movement, netting or sweeping is executed.")
    st.download_button("Download cash-flow template", pd.DataFrame(columns=FLOW_FIELDS).to_csv(index=False), "treasury_scenario_flows_template.csv")
    st.download_button("Download opening-cash template", pd.DataFrame(columns=ACCOUNT_FIELDS).to_csv(index=False), "treasury_opening_cash_template.csv")
    st.download_button("Download legal-pool template", pd.DataFrame(columns=POOL_FIELDS).to_csv(index=False), "treasury_legal_pool_template.csv")
    a, b = st.columns(2)
    with a: ff = st.file_uploader("Dated cash flows CSV", type="csv", key="treasury_scenario_flows")
    with b: of = st.file_uploader("Opening cash by account CSV", type="csv", key="treasury_scenario_opening")
    pf = st.file_uploader("Legally authorized cash-pool register CSV (optional)", type="csv", key="treasury_scenario_pools")
    if not ff or not of:
        st.info("Upload cash flows and opening cash to run scenarios.")
        return
    try:
        result = build_treasury_scenarios(pd.read_csv(ff), pd.read_csv(of), pd.read_csv(pf) if pf else None)
    except Exception as exc:
        st.error(str(exc))
        return
    for label, frame in [("Forecast by scenario", result["forecast"]), ("Cash-pool visibility", result["pools"]), ("Scenario flow detail", result["detail"])]:
        st.subheader(label)
        st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button("Export scenario forecast CSV", result["forecast"].to_csv(index=False), "treasury_scenario_forecast.csv")
    st.download_button("Export scenario flow detail CSV", result["detail"].to_csv(index=False), "treasury_scenario_detail.csv")
