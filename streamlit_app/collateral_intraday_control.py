from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


ASSET_FIELDS = [
    "Entity", "Currency", "Asset ID", "Asset Class", "Market Value", "Haircut %",
    "Transfer Cost bps", "Available At", "Encumbered", "Eligible",
]
CALL_FIELDS = ["Entity", "Currency", "Margin Call ID", "Deadline", "Required Credit"]
CASH_FIELDS = ["Entity", "Currency", "Event ID", "Timestamp", "Direction", "Amount", "Cutoff"]
OPENING_FIELDS = ["Entity", "Currency", "Opening Cash"]


def _flag(series: pd.Series, label: str) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    valid = {"true": True, "1": True, "yes": True, "y": True,
             "false": False, "0": False, "no": False, "n": False}
    unknown = sorted(set(values) - set(valid))
    if unknown:
        raise ValueError(f"{label} contains invalid boolean values: {', '.join(unknown)}")
    return values.map(valid).astype(bool)


def optimize_collateral_allocation(assets: pd.DataFrame, calls: pd.DataFrame) -> dict:
    """Allocate eligible, unencumbered assets to margin calls without currency/entity mixing."""
    if not isinstance(assets, pd.DataFrame) or not set(ASSET_FIELDS).issubset(assets.columns):
        raise ValueError("Collateral inventory requires: " + ", ".join(ASSET_FIELDS))
    if not isinstance(calls, pd.DataFrame) or not set(CALL_FIELDS).issubset(calls.columns):
        raise ValueError("Margin calls require: " + ", ".join(CALL_FIELDS))
    a, c = assets[ASSET_FIELDS].copy(), calls[CALL_FIELDS].copy()
    if a.empty or c.empty:
        raise ValueError("Collateral inventory and margin calls must both be non-empty.")
    for frame, cols in [(a, ["Entity", "Currency", "Asset ID", "Asset Class"]),
                        (c, ["Entity", "Currency", "Margin Call ID"])]:
        for col in cols:
            frame[col] = frame[col].astype(str).str.strip().str.upper()
            if frame[col].eq("").any():
                raise ValueError(f"{col} cannot be blank.")
    if a["Asset ID"].duplicated().any():
        raise ValueError("Asset ID must be globally unique to prevent double allocation.")
    if c["Margin Call ID"].duplicated().any():
        raise ValueError("Margin Call ID must be globally unique.")
    for col in ["Market Value", "Haircut %", "Transfer Cost bps"]:
        a[col] = pd.to_numeric(a[col], errors="coerce")
    c["Required Credit"] = pd.to_numeric(c["Required Credit"], errors="coerce")
    if not np.isfinite(a[["Market Value", "Haircut %", "Transfer Cost bps"]].to_numpy(float)).all():
        raise ValueError("Collateral numeric fields must be finite.")
    if not np.isfinite(c["Required Credit"].to_numpy(float)).all():
        raise ValueError("Required Credit must be finite.")
    if (a["Market Value"] < 0).any() or (a["Transfer Cost bps"] < 0).any():
        raise ValueError("Market value and transfer cost must be non-negative.")
    if ((a["Haircut %"] < 0) | (a["Haircut %"] >= 100)).any():
        raise ValueError("Haircut must be in [0, 100).")
    if (c["Required Credit"] < 0).any():
        raise ValueError("Required Credit must be non-negative.")
    a["Available At"] = pd.to_datetime(a["Available At"], errors="coerce")
    c["Deadline"] = pd.to_datetime(c["Deadline"], errors="coerce")
    if a["Available At"].isna().any() or c["Deadline"].isna().any():
        raise ValueError("Available At and Deadline must be valid timestamps.")
    a["Encumbered Flag"] = _flag(a["Encumbered"], "Encumbered")
    a["Eligible Flag"] = _flag(a["Eligible"], "Eligible")
    a["Gross Credit Capacity"] = a["Market Value"] * (1 - a["Haircut %"] / 100)
    a["Available Credit Capacity"] = np.where(
        a["Eligible Flag"] & ~a["Encumbered Flag"], a["Gross Credit Capacity"], 0.0
    )
    a["Remaining Credit Capacity"] = a["Available Credit Capacity"]
    allocations = []
    c = c.sort_values(["Deadline", "Entity", "Currency", "Margin Call ID"], kind="stable")
    for call in c.itertuples(index=False):
        remaining = float(call._4)  # Required Credit after the three identity fields
        candidates = a[
            (a["Entity"] == call.Entity) & (a["Currency"] == call.Currency)
            & (a["Available At"] <= call.Deadline)
            & (a["Remaining Credit Capacity"] > 1e-9)
        ].sort_values(["Transfer Cost bps", "Haircut %", "Available At", "Asset ID"], kind="stable")
        for idx, asset in candidates.iterrows():
            if remaining <= 1e-9:
                break
            credit = min(remaining, float(a.at[idx, "Remaining Credit Capacity"]))
            haircut_factor = 1 - float(asset["Haircut %"]) / 100
            market_value_used = credit / haircut_factor
            transfer_cost = market_value_used * float(asset["Transfer Cost bps"]) / 10000
            allocations.append({
                "Entity": call.Entity, "Currency": call.Currency, "Margin Call ID": call._3,
                "Deadline": call._2, "Asset ID": asset["Asset ID"], "Asset Class": asset["Asset Class"],
                "Allocated Market Value": market_value_used, "Allocated Credit": credit,
                "Haircut %": float(asset["Haircut %"]), "Transfer Cost bps": float(asset["Transfer Cost bps"]),
                "Estimated Transfer Cost": transfer_cost, "Available At": asset["Available At"],
            })
            a.at[idx, "Remaining Credit Capacity"] -= credit
            remaining -= credit
    alloc = pd.DataFrame(allocations, columns=[
        "Entity", "Currency", "Margin Call ID", "Deadline", "Asset ID", "Asset Class",
        "Allocated Market Value", "Allocated Credit", "Haircut %", "Transfer Cost bps",
        "Estimated Transfer Cost", "Available At",
    ])
    allocated = alloc.groupby("Margin Call ID")["Allocated Credit"].sum() if not alloc.empty else pd.Series(dtype=float)
    c["Allocated Credit"] = c["Margin Call ID"].map(allocated).fillna(0.0)
    c["Unfunded Margin Gap"] = (c["Required Credit"] - c["Allocated Credit"]).clip(lower=0)
    c["Coverage %"] = np.where(c["Required Credit"] > 0, c["Allocated Credit"] / c["Required Credit"] * 100, 100.0)
    return {
        "allocations": alloc, "margin_calls": c, "asset_capacity": a,
        "total_required": float(c["Required Credit"].sum()),
        "total_allocated": float(c["Allocated Credit"].sum()),
        "total_gap": float(c["Unfunded Margin Gap"].sum()),
        "estimated_transfer_cost": float(alloc["Estimated Transfer Cost"].sum()) if not alloc.empty else 0.0,
        "methodology": "Greedy allocation by transfer cost, haircut, availability and asset ID; no cross-entity or cross-currency reuse.",
    }


def analyze_intraday_cash_control(events: pd.DataFrame, opening: pd.DataFrame) -> dict:
    """Build entity/currency intraday cash ladders and flag cutoff and negative-balance breaches."""
    if not isinstance(events, pd.DataFrame) or not set(CASH_FIELDS).issubset(events.columns):
        raise ValueError("Cash events require: " + ", ".join(CASH_FIELDS))
    if not isinstance(opening, pd.DataFrame) or not set(OPENING_FIELDS).issubset(opening.columns):
        raise ValueError("Opening balances require: " + ", ".join(OPENING_FIELDS))
    e, o = events[CASH_FIELDS].copy(), opening[OPENING_FIELDS].copy()
    if e.empty or o.empty:
        raise ValueError("Cash events and opening balances must both be non-empty.")
    for frame, cols in [(e, ["Entity", "Currency", "Event ID", "Direction"]),
                        (o, ["Entity", "Currency"])]:
        for col in cols:
            frame[col] = frame[col].astype(str).str.strip().str.upper()
            if frame[col].eq("").any():
                raise ValueError(f"{col} cannot be blank.")
    if e["Event ID"].duplicated().any():
        raise ValueError("Event ID must be unique.")
    if o.duplicated(["Entity", "Currency"]).any():
        raise ValueError("Opening balance must be unique per Entity and Currency.")
    e["Direction"] = e["Direction"].str.upper()
    if not e["Direction"].isin(["INFLOW", "OUTFLOW"]).all():
        raise ValueError("Direction must be INFLOW or OUTFLOW.")
    e["Timestamp"] = pd.to_datetime(e["Timestamp"], errors="coerce")
    e["Cutoff"] = pd.to_datetime(e["Cutoff"], errors="coerce")
    e["Amount"] = pd.to_numeric(e["Amount"], errors="coerce")
    o["Opening Cash"] = pd.to_numeric(o["Opening Cash"], errors="coerce")
    if e[["Timestamp", "Cutoff"]].isna().any().any() or not np.isfinite(e["Amount"].to_numpy(float)).all():
        raise ValueError("Event timestamps, cutoffs and amounts must be valid and finite.")
    if not np.isfinite(o["Opening Cash"].to_numpy(float)).all():
        raise ValueError("Opening cash must be finite.")
    if (e["Amount"] < 0).any() or (o["Opening Cash"] < 0).any():
        raise ValueError("Amounts and opening cash must be non-negative.")
    keys = ["Entity", "Currency"]
    if not set(map(tuple, e[keys].drop_duplicates().to_numpy())).issubset(set(map(tuple, o[keys].to_numpy()))):
        raise ValueError("Every event entity/currency pair needs an opening balance.")
    e = e.merge(o, on=keys, how="left", validate="many_to_one")
    e["Signed Flow"] = np.where(e["Direction"].eq("INFLOW"), e["Amount"], -e["Amount"])
    e = e.sort_values(keys + ["Timestamp", "Event ID"], kind="stable").reset_index(drop=True)
    e["Closing Cash"] = e["Opening Cash"] + e.groupby(keys)["Signed Flow"].cumsum()
    e["Cutoff Breach"] = e["Timestamp"] > e["Cutoff"]
    e["Liquidity Deficit"] = (-e["Closing Cash"]).clip(lower=0)
    summary = e.groupby(keys, as_index=False).agg(
        **{"Opening Cash": ("Opening Cash", "first"), "Ending Cash": ("Closing Cash", "last"),
           "Minimum Intraday Cash": ("Closing Cash", "min"), "Peak Funding Gap": ("Liquidity Deficit", "max"),
           "Events After Cutoff": ("Cutoff Breach", "sum"), "Gross Inflows": ("Signed Flow", lambda x: float(x[x > 0].sum())),
           "Gross Outflows": ("Signed Flow", lambda x: float(-x[x < 0].sum()) )},
    )
    summary["Negative Balance Breach"] = summary["Minimum Intraday Cash"] < 0
    return {"events": e, "summary": summary,
            "total_peak_funding_gap": float(summary["Peak Funding Gap"].sum()),
            "cutoff_breach_count": int(summary["Events After Cutoff"].sum()),
            "negative_balance_pairs": int(summary["Negative Balance Breach"].sum())}


def collateral_intraday_control_page() -> None:
    st.title("Collateral Optimization & Intraday Liquidity Control")
    st.caption("Entity- and currency-segregated collateral allocation plus timestamped intraday cash control. Inputs are user-supplied; no live custodian, CCP, payment-rail or bank connectivity.")
    tab1, tab2 = st.tabs(["Collateral Optimization", "Intraday Liquidity"])
    with tab1:
        assets = pd.DataFrame([
            {"Entity":"FUND-A","Currency":"USD","Asset ID":"UST-01","Asset Class":"UST","Market Value":500000,"Haircut %":2,"Transfer Cost bps":1.5,"Available At":"2026-12-15 08:00","Encumbered":"No","Eligible":"Yes"},
            {"Entity":"FUND-A","Currency":"USD","Asset ID":"CORP-01","Asset Class":"Corporate Bond","Market Value":300000,"Haircut %":8,"Transfer Cost bps":4,"Available At":"2026-12-15 09:30","Encumbered":"No","Eligible":"Yes"},
            {"Entity":"FUND-A","Currency":"IDR","Asset ID":"SBN-01","Asset Class":"SBN","Market Value":4000000000,"Haircut %":5,"Transfer Cost bps":2,"Available At":"2026-12-15 08:00","Encumbered":"No","Eligible":"Yes"},
        ])
        calls = pd.DataFrame([
            {"Entity":"FUND-A","Currency":"USD","Margin Call ID":"MC-USD-01","Deadline":"2026-12-15 10:00","Required Credit":650000},
            {"Entity":"FUND-A","Currency":"IDR","Margin Call ID":"MC-IDR-01","Deadline":"2026-12-15 11:00","Required Credit":1000000000},
        ])
        st.download_button("Download collateral inventory template", assets.to_csv(index=False).encode(), "ulil_collateral_inventory_template.csv", "text/csv")
        st.download_button("Download margin call template", calls.to_csv(index=False).encode(), "ulil_margin_call_template.csv", "text/csv")
        au = st.file_uploader("Upload collateral inventory CSV", type=["csv"], key="ulil_collateral_inventory_upload")
        cu = st.file_uploader("Upload margin calls CSV", type=["csv"], key="ulil_margin_call_upload")
        ai = pd.read_csv(au) if au else assets
        ci = pd.read_csv(cu) if cu else calls
        if st.button("OPTIMIZE COLLATERAL ALLOCATION", type="primary", key="ulil_run_collateral_intraday"):
            try:
                result = optimize_collateral_allocation(ai, ci)
                m1, m2, m3 = st.columns(3)
                m1.metric("Allocated credit", f"{result['total_allocated']:,.2f}")
                m2.metric("Unfunded margin gap", f"{result['total_gap']:,.2f}")
                m3.metric("Estimated transfer cost", f"{result['estimated_transfer_cost']:,.2f}")
                st.dataframe(result["margin_calls"], use_container_width=True, hide_index=True)
                st.dataframe(result["allocations"], use_container_width=True, hide_index=True)
                st.download_button("Export collateral allocation", result["allocations"].to_csv(index=False).encode(), "ulil_collateral_allocation.csv", "text/csv")
            except (ValueError, TypeError, KeyError) as exc:
                st.error(str(exc))
    with tab2:
        events = pd.DataFrame([
            {"Entity":"FUND-A","Currency":"USD","Event ID":"PAY-001","Timestamp":"2026-12-15 09:00","Direction":"OUTFLOW","Amount":250000,"Cutoff":"2026-12-15 16:00"},
            {"Entity":"FUND-A","Currency":"USD","Event ID":"REC-001","Timestamp":"2026-12-15 10:30","Direction":"INFLOW","Amount":150000,"Cutoff":"2026-12-15 16:00"},
            {"Entity":"FUND-A","Currency":"USD","Event ID":"PAY-002","Timestamp":"2026-12-15 14:00","Direction":"OUTFLOW","Amount":100000,"Cutoff":"2026-12-15 16:00"},
            {"Entity":"FUND-A","Currency":"IDR","Event ID":"PAY-003","Timestamp":"2026-12-15 13:00","Direction":"OUTFLOW","Amount":500000000,"Cutoff":"2026-12-15 15:00"},
        ])
        opening = pd.DataFrame([
            {"Entity":"FUND-A","Currency":"USD","Opening Cash":300000},
            {"Entity":"FUND-A","Currency":"IDR","Opening Cash":1000000000},
        ])
        st.download_button("Download intraday event template", events.to_csv(index=False).encode(), "ulil_intraday_events_template.csv", "text/csv")
        st.download_button("Download opening cash template", opening.to_csv(index=False).encode(), "ulil_opening_cash_template.csv", "text/csv")
        eu = st.file_uploader("Upload intraday cash events CSV", type=["csv"], key="ulil_intraday_events_upload")
        ou = st.file_uploader("Upload opening cash CSV", type=["csv"], key="ulil_opening_cash_upload")
        ei = pd.read_csv(eu) if eu else events
        oi = pd.read_csv(ou) if ou else opening
        if st.button("RUN INTRADAY CASH CONTROL", type="primary", key="ulil_run_intraday_control"):
            try:
                result = analyze_intraday_cash_control(ei, oi)
                m1, m2, m3 = st.columns(3)
                m1.metric("Peak funding gap", f"{result['total_peak_funding_gap']:,.2f}")
                m2.metric("Events after cutoff", result["cutoff_breach_count"])
                m3.metric("Negative-balance entity/currency", result["negative_balance_pairs"])
                st.dataframe(result["summary"], use_container_width=True, hide_index=True)
                st.dataframe(result["events"], use_container_width=True, hide_index=True)
                st.download_button("Export intraday cash ladder", result["events"].to_csv(index=False).encode(), "ulil_intraday_cash_ladder.csv", "text/csv")
            except (ValueError, TypeError, KeyError) as exc:
                st.error(str(exc))
