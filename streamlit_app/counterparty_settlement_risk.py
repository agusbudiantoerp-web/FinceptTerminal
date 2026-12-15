from __future__ import annotations
import numpy as np
import pandas as pd

COUNTERPARTY_FIELDS = ["Counterparty ID", "Counterparty Name", "Country", "Risk Rating", "Status"]
EXPOSURE_FIELDS = ["Exposure ID", "Counterparty ID", "Entity", "Currency", "Exposure Type", "Gross Exposure", "Eligible Collateral", "Exposure Limit", "As Of Date", "Reference"]
SETTLEMENT_FIELDS = ["Settlement ID", "Exposure ID", "Counterparty ID", "Entity", "Currency", "Due Date", "Amount", "Direction", "Status", "Bank Reference"]

def _frame(data, fields, label):
    d = pd.DataFrame(data).copy()
    if d.empty: raise ValueError(f"{label} cannot be empty.")
    if d.columns.has_duplicates: raise ValueError(f"{label} columns must be unique.")
    missing = set(fields) - set(d.columns)
    if missing: raise ValueError(f"{label} missing: " + ", ".join(sorted(missing)))
    return d

def _text(d, fields, label):
    for c in fields:
        d[c] = d[c].astype("string").str.strip()
        if d[c].isna().any() or d[c].eq("").any(): raise ValueError(f"{label} {c} cannot be blank.")
    return d

def _numeric(d, fields, label):
    for c in fields:
        if d[c].map(lambda x: isinstance(x, (bool, np.bool_))).any(): raise ValueError(f"{label} {c} must be numeric, not boolean.")
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if not np.isfinite(d[fields].to_numpy(dtype=float)).all(): raise ValueError(f"{label} numeric fields must be finite.")
    return d

def analyze_counterparty_settlement_risk(counterparties, exposures, settlements, as_of=None):
    cp = _frame(counterparties, COUNTERPARTY_FIELDS, "Counterparty register")
    ex = _frame(exposures, EXPOSURE_FIELDS, "Exposure register")
    stl = _frame(settlements, SETTLEMENT_FIELDS, "Settlement register")
    cp = _text(cp, COUNTERPARTY_FIELDS, "Counterparty")
    if cp["Counterparty ID"].duplicated().any(): raise ValueError("Counterparty ID must be unique.")
    cp["Status"] = cp["Status"].str.upper()
    if not cp["Status"].isin(["ACTIVE", "INACTIVE", "BLOCKED"]).all(): raise ValueError("Counterparty status must be ACTIVE, INACTIVE or BLOCKED.")
    ex = _text(ex, ["Exposure ID", "Counterparty ID", "Entity", "Currency", "Exposure Type", "Reference"], "Exposure")
    if ex["Exposure ID"].duplicated().any(): raise ValueError("Exposure ID must be unique.")
    if not ex["Counterparty ID"].isin(cp["Counterparty ID"]).all(): raise ValueError("Every exposure must reference a registered Counterparty ID.")
    ex["Currency"] = ex["Currency"].str.upper()
    ex = _numeric(ex, ["Gross Exposure", "Eligible Collateral", "Exposure Limit"], "Exposure")
    if (ex[["Gross Exposure", "Eligible Collateral"]] < 0).any().any() or (ex["Exposure Limit"] <= 0).any(): raise ValueError("Exposure and collateral must be non-negative; exposure limit must be positive.")
    if (ex["Eligible Collateral"] > ex["Gross Exposure"]).any(): raise ValueError("Eligible Collateral cannot exceed Gross Exposure.")
    ex["As Of Date"] = pd.to_datetime(ex["As Of Date"], errors="coerce")
    if ex["As Of Date"].isna().any(): raise ValueError("Exposure As Of Date must be valid.")
    silo = ["Counterparty ID", "Entity", "Currency"]
    if ex.groupby(silo)["Exposure Limit"].nunique().gt(1).any(): raise ValueError("Exposure Limit must be consistent within each counterparty/entity/currency silo.")
    ex["Net Exposure"] = ex["Gross Exposure"] - ex["Eligible Collateral"]
    cp_names = cp.set_index("Counterparty ID")["Counterparty Name"]
    summary = ex.groupby(silo, as_index=False, sort=True).agg(
        **{"Exposure Limit": ("Exposure Limit", "first"), "Gross Exposure": ("Gross Exposure", "sum"),
           "Eligible Collateral": ("Eligible Collateral", "sum"), "Net Exposure": ("Net Exposure", "sum"),
           "Exposure Count": ("Exposure ID", "count"), "Latest As Of": ("As Of Date", "max")})
    summary["Counterparty Name"] = summary["Counterparty ID"].map(cp_names)
    summary["Utilization %"] = summary["Net Exposure"] / summary["Exposure Limit"] * 100
    summary["Headroom"] = summary["Exposure Limit"] - summary["Net Exposure"]
    stl = _text(stl, ["Settlement ID", "Exposure ID", "Counterparty ID", "Entity", "Currency", "Direction", "Status", "Bank Reference"], "Settlement")
    if stl["Settlement ID"].duplicated().any(): raise ValueError("Settlement ID must be unique.")
    if not stl["Counterparty ID"].isin(cp["Counterparty ID"]).all(): raise ValueError("Every settlement must reference a registered Counterparty ID.")
    if not stl["Exposure ID"].isin(ex["Exposure ID"]).all(): raise ValueError("Every settlement must reference an explicit Exposure ID.")
    ex_keys = ex.set_index("Exposure ID")[["Counterparty ID", "Entity", "Currency"]]
    for c in ["Counterparty ID", "Entity", "Currency"]:
        if not stl[c].astype(str).eq(stl["Exposure ID"].map(ex_keys[c]).astype(str)).all(): raise ValueError(f"Settlement {c} must match its referenced exposure.")
    stl["Currency"] = stl["Currency"].str.upper()
    stl["Direction"] = stl["Direction"].str.upper()
    stl["Status"] = stl["Status"].str.upper()
    if not stl["Direction"].isin(["PAY", "RECEIVE"]).all(): raise ValueError("Settlement Direction must be PAY or RECEIVE.")
    if not stl["Status"].isin(["PENDING", "IN_TRANSIT", "SETTLED", "FAILED", "REJECTED", "CANCELLED"]).all(): raise ValueError("Unsupported settlement status.")
    stl = _numeric(stl, ["Amount"], "Settlement")
    if (stl["Amount"] <= 0).any(): raise ValueError("Settlement Amount must be positive.")
    stl["Due Date"] = pd.to_datetime(stl["Due Date"], errors="coerce")
    if stl["Due Date"].isna().any(): raise ValueError("Settlement Due Date must be valid.")
    asof = pd.to_datetime(as_of if as_of is not None else pd.Timestamp.today().date(), errors="coerce")
    if pd.isna(asof): raise ValueError("As-of date must be valid.")
    stl["Days Overdue"] = (asof.normalize() - stl["Due Date"].dt.normalize()).dt.days.clip(lower=0)
    stl["Open Amount"] = np.where(stl["Status"].isin(["SETTLED", "CANCELLED"]), 0.0, stl["Amount"])
    stl["Settlement Risk"] = np.select(
        [stl["Status"].isin(["FAILED", "REJECTED"]), stl["Open Amount"].gt(0) & stl["Days Overdue"].gt(0), stl["Status"].eq("IN_TRANSIT")],
        ["FAILED_OR_REJECTED", "OVERDUE", "IN_TRANSIT"], default="OPEN_OR_SETTLED")
    stl["Aging Bucket"] = np.select(
        [stl["Open Amount"].eq(0), stl["Days Overdue"].gt(30), stl["Days Overdue"].between(8,30),
         stl["Days Overdue"].between(1,7), stl["Due Date"].dt.normalize().eq(asof.normalize())],
        ["CLOSED", ">30D OVERDUE", "8-30D OVERDUE", "1-7D OVERDUE", "DUE TODAY"], default="NOT YET DUE")
    stl["Payable Open"] = np.where(stl["Direction"].eq("PAY"), stl["Open Amount"], 0.0)
    stl["Receivable Open"] = np.where(stl["Direction"].eq("RECEIVE"), stl["Open Amount"], 0.0)
    stl["Overdue Amount"] = np.where(stl["Open Amount"].gt(0) & stl["Days Overdue"].gt(0), stl["Open Amount"], 0.0)
    stl["Failed Amount"] = np.where(stl["Status"].isin(["FAILED", "REJECTED"]), stl["Amount"], 0.0)
    stl["Overdue Count Flag"] = stl["Settlement Risk"].eq("OVERDUE").astype(int)
    stl["Failed Count Flag"] = stl["Settlement Risk"].eq("FAILED_OR_REJECTED").astype(int)
    ss = stl.groupby(silo, as_index=False, sort=True).agg(
        **{"Open Settlement Amount": ("Open Amount", "sum"), "Payable Open": ("Payable Open", "sum"),
           "Receivable Open": ("Receivable Open", "sum"), "Overdue Amount": ("Overdue Amount", "sum"),
           "Failed Amount": ("Failed Amount", "sum"), "Settlement Count": ("Settlement ID", "count"),
           "Overdue Count": ("Overdue Count Flag", "sum"), "Failed Count": ("Failed Count Flag", "sum"),
           "Maximum Overdue Days": ("Days Overdue", "max")})
    summary = summary.merge(ss, on=silo, how="left")
    fill_cols = ["Open Settlement Amount","Payable Open","Receivable Open","Overdue Amount","Failed Amount","Settlement Count","Overdue Count","Failed Count","Maximum Overdue Days"]
    summary[fill_cols] = summary[fill_cols].fillna(0)
    summary["Counterparty Status"] = summary["Counterparty ID"].map(cp.set_index("Counterparty ID")["Status"])
    summary["Risk Status"] = np.select(
        [summary["Counterparty Status"].ne("ACTIVE"), summary["Utilization %"].gt(100),
         summary["Failed Count"].gt(0) | summary["Overdue Count"].gt(0), summary["Utilization %"].ge(80)],
        ["COUNTERPARTY RESTRICTED","LIMIT BREACH","SETTLEMENT ATTENTION","NEAR LIMIT"], default="WITHIN LIMIT")
    summary["Net Exposure Share %"] = summary.groupby(["Entity","Currency"])["Net Exposure"].transform(lambda s: s / s.sum() * 100 if s.sum() > 0 else 0.0)
    if not np.isfinite(summary.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all(): raise ValueError("Counterparty settlement risk output contains non-finite values.")
    return {"summary": summary.sort_values(["Entity","Currency","Net Exposure"], ascending=[True,True,False]).reset_index(drop=True),
            "exposures": ex.sort_values(["Entity","Currency","Counterparty ID","Exposure ID"]).reset_index(drop=True),
            "settlements": stl.sort_values(["Entity","Currency","Days Overdue","Settlement ID"], ascending=[True,True,False,True]).reset_index(drop=True),
            "as_of": asof, "counterparty_count": int(cp["Counterparty ID"].nunique()),
            "net_exposure": float(ex["Net Exposure"].sum()), "overdue_amount": float(stl["Overdue Amount"].sum()),
            "failed_amount": float(stl["Failed Amount"].sum())}
