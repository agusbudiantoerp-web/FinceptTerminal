from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

TRADE_FIELDS = ["Trade Ref", "Account", "Settle Date", "Symbol", "Side", "Quantity", "Price", "Currency", "Net Amount"]
CUSTODY_FIELDS = ["Trade Ref", "Account", "Settle Date", "Symbol", "Side", "Quantity", "Price", "Currency", "Net Amount", "Settlement Status"]
POSITION_FIELDS = ["Account", "Custodian", "Symbol", "Currency", "Quantity", "Market Value"]


def _normalize(frame: pd.DataFrame, required: list[str], label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
        raise ValueError(f"{label} must be a DataFrame with unique columns.")
    if not set(required).issubset(frame.columns):
        raise ValueError(f"{label} wajib memiliki kolom: {', '.join(required)}.")
    data = frame[required].copy()
    for col in ["Trade Ref", "Account", "Symbol", "Side", "Currency"]:
        if col in data:
            data[col] = data[col].astype(str).str.strip().str.upper()
    if "Settle Date" in data:
        data["Settle Date"] = pd.to_datetime(data["Settle Date"], errors="coerce").dt.normalize()
    numeric_cols = [c for c in ["Quantity", "Price", "Net Amount", "Market Value"] if c in data]
    if numeric_cols and data[numeric_cols].apply(lambda col: col.map(lambda x: isinstance(x, (bool, np.bool_)))).any().any():
        raise ValueError(f"{label}: numeric fields must not contain boolean values.")
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data.isna().any().any():
        raise ValueError(f"{label}: terdapat nilai kosong atau format tanggal/angka tidak valid.")
    identity = [c for c in ["Trade Ref", "Account", "Symbol", "Side", "Currency", "Custodian", "Settlement Status"] if c in data]
    if any(data[col].eq("").any() for col in identity):
        raise ValueError(f"{label}: kolom identitas tidak boleh kosong.")
    for col in ["Quantity", "Price", "Net Amount", "Market Value"]:
        if col in data and not np.isfinite(data[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: {col} harus finite.")
    if "Quantity" in data and (data["Quantity"] <= 0).any():
        raise ValueError(f"{label}: Quantity harus positif.")
    if "Price" in data and (data["Price"] <= 0).any():
        raise ValueError(f"{label}: Price harus positif.")
    for col in ["Net Amount", "Market Value"]:
        if col in data and (data[col] < 0).any():
            raise ValueError(f"{label}: {col} tidak boleh negatif.")
    if "Side" in data and not data["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError(f"{label}: Side hanya boleh BUY atau SELL.")
    return data


def reconcile_settlements(internal: pd.DataFrame, custodian: pd.DataFrame,
                          quantity_tolerance: float = 1e-6,
                          amount_tolerance: float = 1.0,
                          price_tolerance_bps: float = 0.01) -> pd.DataFrame:
    left = _normalize(internal, TRADE_FIELDS, "Internal trade blotter")
    right = _normalize(custodian, CUSTODY_FIELDS, "Custodian settlement file")
    if left["Trade Ref"].duplicated().any() or right["Trade Ref"].duplicated().any():
        raise ValueError("Trade Ref harus unik pada masing-masing file.")
    tolerances = [quantity_tolerance, amount_tolerance, price_tolerance_bps]
    if any(isinstance(value, (bool, np.bool_)) for value in tolerances):
        raise ValueError("Tolerances must be numeric, not boolean.")
    try:
        quantity_tolerance, amount_tolerance, price_tolerance_bps = map(float, tolerances)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Toleransi harus numerik dan finite.") from exc
    if (not np.isfinite(quantity_tolerance) or not np.isfinite(amount_tolerance)
            or not np.isfinite(price_tolerance_bps) or quantity_tolerance < 0
            or amount_tolerance < 0 or price_tolerance_bps < 0):
        raise ValueError("Toleransi harus finite dan tidak boleh negatif.")
    merged = left.merge(right, on="Trade Ref", how="outer", suffixes=("_Internal", "_Custodian"), indicator=True)
    rows = []
    for _, r in merged.iterrows():
        if r["_merge"] == "left_only":
            status, reason = "MISSING_AT_CUSTODIAN", "Trade internal tidak ditemukan pada custodian."
        elif r["_merge"] == "right_only":
            status, reason = "UNMATCHED_CUSTODIAN", "Settlement custodian tidak memiliki trade internal."
        else:
            checks = []
            for field in ["Account", "Settle Date", "Symbol", "Side", "Currency"]:
                if r[f"{field}_Internal"] != r[f"{field}_Custodian"]:
                    checks.append(field)
            if abs(r["Quantity_Internal"] - r["Quantity_Custodian"]) > quantity_tolerance:
                checks.append("Quantity")
            if abs(r["Net Amount_Internal"] - r["Net Amount_Custodian"]) > amount_tolerance:
                checks.append("Net Amount")
            price_difference_bps = (r["Price_Custodian"] - r["Price_Internal"]) / r["Price_Internal"] * 10000.0
            if not np.isfinite(price_difference_bps):
                raise ValueError("Price difference bps overflowed.")
            if abs(price_difference_bps) > price_tolerance_bps:
                checks.append("Price")
            status_column = "Settlement Status_Custodian" if "Settlement Status_Custodian" in r.index else "Settlement Status"
            settlement_status = str(r.get(status_column, "")).upper()
            if checks:
                status, reason = "BREAK", "Mismatch: " + ", ".join(checks)
            elif settlement_status not in {"SETTLED", "COMPLETED"}:
                status, reason = "PENDING_OR_FAILED", f"Custodian status: {settlement_status}"
            else:
                status, reason = "MATCHED_SETTLED", "Trade and custodian settlement matched."
        rows.append({"Trade Ref": r["Trade Ref"], "Reconciliation Status": status, "Exception": reason,
                     "Custodian Status": r.get("Settlement Status_Custodian", "NOT_RECEIVED"),
                     "Account": r.get("Account_Internal", r.get("Account_Custodian")),
                     "Currency": r.get("Currency_Internal", r.get("Currency_Custodian")),
                     "Symbol": r.get("Symbol_Internal", r.get("Symbol_Custodian")),
                     "Settle Date": r.get("Settle Date_Internal", r.get("Settle Date_Custodian")),
                     "Internal Net Amount": r.get("Net Amount_Internal"),
                     "Custodian Net Amount": r.get("Net Amount_Custodian"),
                     "Price Difference (bps)": price_difference_bps if r["_merge"] == "both" else np.nan})
    return pd.DataFrame(rows)



def build_settlement_obligation_aging(reconciliation: pd.DataFrame, as_of: str | pd.Timestamp) -> dict:
    """Age unsettled settlement obligations without aggregating across currencies."""
    required = {"Trade Ref", "Reconciliation Status", "Settle Date", "Currency", "Internal Net Amount"}
    if not isinstance(reconciliation, pd.DataFrame) or not required.issubset(reconciliation.columns):
        raise ValueError("Settlement aging requires: " + ", ".join(sorted(required)))
    asof = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(asof):
        raise ValueError("As-of date must be valid.")
    df = reconciliation.copy()
    if df["Trade Ref"].astype(str).str.strip().eq("").any() or df["Trade Ref"].duplicated().any():
        raise ValueError("Trade Ref must be non-empty and unique.")
    df["Settle Date"] = pd.to_datetime(df["Settle Date"], errors="coerce")
    df["Internal Net Amount"] = pd.to_numeric(df["Internal Net Amount"], errors="coerce")
    if df[["Settle Date", "Internal Net Amount"]].isna().any().any():
        raise ValueError("Settlement dates and internal net amounts must be valid.")
    if not np.isfinite(df["Internal Net Amount"].to_numpy(dtype=float)).all() or (df["Internal Net Amount"] < 0).any():
        raise ValueError("Settlement obligation amounts must be finite and non-negative.")
    df["Currency"] = df["Currency"].astype(str).str.strip().str.upper()
    if df["Currency"].eq("").any():
        raise ValueError("Settlement currency cannot be blank.")
    unsettled = df.loc[~df["Reconciliation Status"].eq("MATCHED_SETTLED")].copy()
    unsettled["Days from Settlement Date"] = (asof.normalize() - unsettled["Settle Date"].dt.normalize()).dt.days
    days = unsettled["Days from Settlement Date"]
    unsettled["Aging Bucket"] = np.select(
        [days.gt(10), days.between(6, 10), days.between(3, 5), days.between(1, 2),
         days.eq(0), days.between(-2, -1), days.lt(-2)],
        [">10D OVERDUE", "6–10D OVERDUE", "3–5D OVERDUE", "1–2D OVERDUE",
         "DUE TODAY", "DUE IN 1–2D", "DUE IN >2D"],
        default="UNCLASSIFIED",
    )
    unsettled["Overdue Days"] = days.clip(lower=0)
    summary = unsettled.groupby(["Currency", "Aging Bucket"], as_index=False, sort=True).agg(
        **{"Obligation Count": ("Trade Ref", "count"),
           "Outstanding Amount": ("Internal Net Amount", "sum"),
           "Maximum Overdue Days": ("Overdue Days", "max")}
    )
    if not np.isfinite(summary[["Outstanding Amount", "Maximum Overdue Days"]].to_numpy(dtype=float)).all():
        raise ValueError("Settlement aging aggregation overflowed.")
    return {
        "obligations": unsettled.sort_values(["Currency", "Days from Settlement Date", "Trade Ref"], ascending=[True, False, True]),
        "summary": summary,
        "unsettled_count": int(len(unsettled)),
        "overdue_count": int(days.gt(0).sum()),
        "due_today_count": int(days.eq(0).sum()),
        "future_due_count": int(days.lt(0).sum()),
        "currencies": sorted(unsettled["Currency"].unique().tolist()),
    }


def reconcile_custody_positions(internal: pd.DataFrame, statement: pd.DataFrame,
                                quantity_tolerance: float = 1e-6,
                                value_tolerance: float = 1.0) -> pd.DataFrame:
    left = _normalize(internal, POSITION_FIELDS, "Internal custody ledger")
    right = _normalize(statement, POSITION_FIELDS, "Custody statement")
    keys = ["Account", "Custodian", "Symbol", "Currency"]
    if isinstance(quantity_tolerance, (bool, np.bool_)) or isinstance(value_tolerance, (bool, np.bool_)):
        raise ValueError("Tolerances must be numeric, not boolean.")
    try:
        quantity_tolerance = float(quantity_tolerance)
        value_tolerance = float(value_tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Tolerances must be numeric and finite.") from exc
    if (not np.isfinite(quantity_tolerance) or not np.isfinite(value_tolerance)
            or quantity_tolerance < 0 or value_tolerance < 0):
        raise ValueError("Tolerances must be finite and non-negative.")
    left = left.groupby(keys, as_index=False)[["Quantity", "Market Value"]].sum()
    right = right.groupby(keys, as_index=False)[["Quantity", "Market Value"]].sum()
    aggregate_cols = ["Quantity", "Market Value"]
    if (not np.isfinite(left[aggregate_cols].to_numpy(dtype=float)).all()
            or not np.isfinite(right[aggregate_cols].to_numpy(dtype=float)).all()):
        raise ValueError("Aggregated custody quantities and values overflowed.")
    merged = left.merge(right, on=keys, how="outer", suffixes=("_Internal", "_Custodian"), indicator=True).fillna({"Quantity_Internal":0,"Quantity_Custodian":0,"Market Value_Internal":0,"Market Value_Custodian":0})
    merged["Quantity Difference"] = merged["Quantity_Internal"] - merged["Quantity_Custodian"]
    merged["Market Value Difference"] = merged["Market Value_Internal"] - merged["Market Value_Custodian"]
    if not np.isfinite(merged[["Quantity Difference", "Market Value Difference"]].to_numpy(dtype=float)).all():
        raise ValueError("Custody reconciliation differences overflowed.")
    merged["Reconciliation Status"] = np.select(
        [merged["_merge"].eq("left_only"), merged["_merge"].eq("right_only"),
         merged["Quantity Difference"].abs().gt(quantity_tolerance),
         merged["Market Value Difference"].abs().gt(value_tolerance)],
        ["MISSING_AT_CUSTODIAN","UNRECOGNIZED_CUSTODIAN_POSITION","QUANTITY_BREAK","VALUATION_BREAK"],
        default="MATCHED")
    return merged.drop(columns=["_merge"])



def calculate_securities_lending(positions: pd.DataFrame, loans: pd.DataFrame) -> dict:
    pcols = ["Account", "Symbol", "Currency", "Custody Quantity", "Lendable %"]
    lcols = ["Loan Ref", "Account", "Symbol", "Currency", "Quantity", "Loan Market Value", "Direction",
             "Fee Rate %", "Start Date", "Due Date", "Collateral Value", "Collateral Haircut %"]
    if not isinstance(positions, pd.DataFrame) or not set(pcols).issubset(positions.columns):
        raise ValueError("Securities positions require: " + ", ".join(pcols))
    if not isinstance(loans, pd.DataFrame) or not set(lcols).issubset(loans.columns):
        raise ValueError("Securities loan records require: " + ", ".join(lcols))
    if positions.empty or loans.empty:
        raise ValueError("Positions and loan records cannot be empty.")
    p, l = positions[pcols].copy(), loans[lcols].copy()
    for frame, cols in [(p, ["Custody Quantity", "Lendable %"]),
                        (l, ["Quantity", "Loan Market Value", "Fee Rate %", "Collateral Value", "Collateral Haircut %"])]:
        for col in cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if not np.isfinite(frame[cols].to_numpy(dtype=float)).all():
            raise ValueError("Securities lending numeric inputs must be finite.")
    for frame, cols in [(p, ["Account","Symbol","Currency"]), (l, ["Loan Ref","Account","Symbol","Currency","Direction"])]:
        for col in cols:
            frame[col] = frame[col].astype(str).str.strip().str.upper()
            if frame[col].eq("").any():
                raise ValueError(f"{col} cannot be blank.")
    if p.duplicated(["Account","Symbol","Currency"]).any() or l["Loan Ref"].duplicated().any():
        raise ValueError("Position keys and Loan Ref must be unique.")
    if (p["Custody Quantity"] < 0).any() or ((p["Lendable %"] < 0) | (p["Lendable %"] > 100)).any():
        raise ValueError("Custody quantity must be non-negative and lendable percentage 0–100%.")
    if (l["Quantity"] <= 0).any() or (l["Loan Market Value"] <= 0).any() or (l["Fee Rate %"] < 0).any() or (l["Collateral Value"] < 0).any() or ((l["Collateral Haircut %"] < 0) | (l["Collateral Haircut %"] > 100)).any():
        raise ValueError("Loan quantities, fees and collateral values are invalid.")
    if not l["Direction"].isin({"LEND","BORROW"}).all():
        raise ValueError("Loan direction must be LEND or BORROW.")
    l["Start Date"] = pd.to_datetime(l["Start Date"], errors="coerce")
    l["Due Date"] = pd.to_datetime(l["Due Date"], errors="coerce")
    if l[["Start Date","Due Date"]].isna().any().any() or (l["Due Date"] < l["Start Date"]).any():
        raise ValueError("Loan start and due dates must be valid and ordered.")
    l["Net Collateral Value"] = l["Collateral Value"] * (1-l["Collateral Haircut %"]/100)
    l["Collateral Coverage %"] = l["Net Collateral Value"]/l["Loan Market Value"]*100
    l["Collateral Surplus / (Shortfall)"] = l["Net Collateral Value"]-l["Loan Market Value"]
    l["Annualized Fee Accrual"] = l["Loan Market Value"] * l["Fee Rate %"] / 100
    lent = l[l["Direction"].eq("LEND")].groupby(["Account","Symbol","Currency"],as_index=False)["Quantity"].sum().rename(columns={"Quantity":"On Loan"})
    out = p.merge(lent,on=["Account","Symbol","Currency"],how="left").fillna({"On Loan":0.0})
    out["Lendable Quantity"] = out["Custody Quantity"]*out["Lendable %"]/100
    out["Available to Lend"] = (out["Lendable Quantity"]-out["On Loan"]).clip(lower=0)
    out["Over-Lent Quantity"] = (out["On Loan"]-out["Lendable Quantity"]).clip(lower=0)
    out["Lending Utilization %"] = np.where(out["Lendable Quantity"]>0,out["On Loan"]/out["Lendable Quantity"]*100,0.0)
    return {"positions":out,"loans":l,"total_on_loan":float(l.loc[l["Direction"].eq("LEND"),"Quantity"].sum()),
            "total_borrowed":float(l.loc[l["Direction"].eq("BORROW"),"Quantity"].sum()),
            "annualized_lending_fee":float(l.loc[l["Direction"].eq("LEND"),"Annualized Fee Accrual"].sum()),
            "annualized_borrow_cost":float(l.loc[l["Direction"].eq("BORROW"),"Annualized Fee Accrual"].sum()),
            "collateral_shortfall":float((-l["Collateral Surplus / (Shortfall)"]).clip(lower=0).sum()),
            "over_lent_quantity":float(out["Over-Lent Quantity"].sum())}


def analyze_repo_financing(trades: pd.DataFrame) -> dict:
    cols = ["Repo Ref","Counterparty","Currency","Direction","Start Date","Maturity Date",
            "Cash Principal","Collateral Market Value","Haircut %","Annual Repo Rate %"]
    if not isinstance(trades,pd.DataFrame) or not set(cols).issubset(trades.columns):
        raise ValueError("Repo schedule requires: "+", ".join(cols))
    if trades.empty:
        raise ValueError("Repo schedule cannot be empty.")
    d=trades[cols].copy()
    for col in ["Repo Ref","Counterparty","Currency","Direction"]:
        d[col]=d[col].astype(str).str.strip().str.upper()
        if d[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    if d["Repo Ref"].duplicated().any(): raise ValueError("Repo Ref must be unique.")
    if not d["Direction"].isin({"REPO","REVERSE REPO"}).all(): raise ValueError("Direction must be REPO or REVERSE REPO.")
    n=["Cash Principal","Collateral Market Value","Haircut %","Annual Repo Rate %"]
    for col in n: d[col]=pd.to_numeric(d[col],errors="coerce")
    if not np.isfinite(d[n].to_numpy(dtype=float)).all(): raise ValueError("Repo numeric inputs must be finite.")
    if (d[["Cash Principal","Collateral Market Value"]]<=0).any().any() or ((d[["Haircut %","Annual Repo Rate %"]]<0)|(d[["Haircut %","Annual Repo Rate %"]]>100)).any().any():
        raise ValueError("Repo amounts must be positive and rates/haircuts within 0–100%.")
    d["Start Date"]=pd.to_datetime(d["Start Date"],errors="coerce")
    d["Maturity Date"]=pd.to_datetime(d["Maturity Date"],errors="coerce")
    if d[["Start Date","Maturity Date"]].isna().any().any() or (d["Maturity Date"]<=d["Start Date"]).any():
        raise ValueError("Repo maturity must be after start date.")
    d["Days"]=(d["Maturity Date"]-d["Start Date"]).dt.days
    d["Collateral After Haircut"]=d["Collateral Market Value"]*(1-d["Haircut %"]/100)
    d["Collateral Coverage %"]=d["Collateral After Haircut"]/d["Cash Principal"]*100
    d["Initial Margin Excess / (Deficit)"]=d["Collateral After Haircut"]-d["Cash Principal"]
    d["Implied Financing Cost"]=d["Cash Principal"]*d["Annual Repo Rate %"]/100*d["Days"]/360
    d["Maturity Bucket"]=pd.cut(d["Days"],bins=[0,1,7,30,90,180,np.inf],labels=["ON","2–7D","8–30D","31–90D","91–180D",">180D"],include_lowest=True)
    summary=d.groupby(["Currency","Direction"],as_index=False).agg(**{"Cash Principal":("Cash Principal","sum"),"Collateral After Haircut":("Collateral After Haircut","sum"),"Financing Cost":("Implied Financing Cost","sum"),"Trade Count":("Repo Ref","count")})
    return {"trades":d,"summary":summary,"total_cash_principal":float(d["Cash Principal"].sum()),
            "total_financing_cost":float(d["Implied Financing Cost"].sum()),
            "collateral_deficit":float((-d["Initial Margin Excess / (Deficit)"]).clip(lower=0).sum())}


def build_settlement_liquidity_exposure(internal: pd.DataFrame, custodian: pd.DataFrame) -> dict:
    """Summarize settlement funding by account, value date and currency; not legal counterparty netting."""
    result = reconcile_settlements(internal, custodian)
    left = _normalize(internal, TRADE_FIELDS, "Internal trade blotter")
    left["Buy Funding"] = np.where(left["Side"].eq("BUY"), left["Net Amount"], 0.0)
    left["Sell Receipts"] = np.where(left["Side"].eq("SELL"), left["Net Amount"], 0.0)
    left["Signed Settlement Cash"] = left["Sell Receipts"] - left["Buy Funding"]
    group_cols = ["Account", "Settle Date", "Currency"]
    exposure = left.groupby(group_cols, as_index=False, sort=True).agg(
        **{"Buy Funding": ("Buy Funding", "sum"),
           "Sell Receipts": ("Sell Receipts", "sum"),
           "Net Settlement Cash": ("Signed Settlement Cash", "sum"),
           "Gross Settlement Amount": ("Net Amount", "sum"),
           "Trade Count": ("Trade Ref", "count")}
    )
    exposure["Gross-to-Net Funding Reduction"] = (
        exposure["Gross Settlement Amount"] - exposure["Net Settlement Cash"].abs()
    ).clip(lower=0)
    if not np.isfinite(exposure[["Buy Funding", "Sell Receipts", "Net Settlement Cash",
                                "Gross Settlement Amount", "Gross-to-Net Funding Reduction"]]
                       .to_numpy(dtype=float)).all():
        raise ValueError("Settlement funding aggregation overflowed.")
    currency_summary = exposure.groupby("Currency", as_index=False, sort=True).agg(
        **{"Buy Funding": ("Buy Funding", "sum"),
           "Sell Receipts": ("Sell Receipts", "sum"),
           "Net Settlement Cash": ("Net Settlement Cash", "sum"),
           "Gross Settlement Amount": ("Gross Settlement Amount", "sum"),
           "Gross-to-Net Funding Reduction": ("Gross-to-Net Funding Reduction", "sum"),
           "Account-Date Buckets": ("Account", "count")}
    )
    if not np.isfinite(currency_summary.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Currency-level settlement funding aggregation overflowed.")
    statuses = result[["Trade Ref", "Reconciliation Status", "Exception", "Settle Date"]].copy()
    return {
        "exposure": exposure,
        "currency_summary": currency_summary,
        "exceptions": statuses,
        "total_buy_funding": float(left.loc[left["Side"].eq("BUY"), "Net Amount"].sum()),
        "total_sell_receipts": float(left.loc[left["Side"].eq("SELL"), "Net Amount"].sum()),
        "failed_or_unmatched": int((~result["Reconciliation Status"].eq("MATCHED_SETTLED")).sum()),
        "netting_scope": "Analytical account/date/currency aggregation only; not confirmation of legal counterparty netting or settlement instructions.",
    }



def analyze_counterparty_settlement_exposure(internal: pd.DataFrame, custodian: pd.DataFrame) -> dict:
    """Measure counterparty settlement exposure using an explicit Counterparty identifier."""
    if not isinstance(internal, pd.DataFrame) or "Counterparty" not in internal.columns:
        raise ValueError("Internal trade blotter must include an explicit Counterparty column.")
    if internal.columns.has_duplicates:
        raise ValueError("Internal trade blotter must have unique columns.")
    left = internal.copy()
    left["Counterparty"] = left["Counterparty"].astype("string").str.strip()
    if left["Counterparty"].isna().any() or left["Counterparty"].eq("").any():
        raise ValueError("Counterparty identifiers cannot be blank.")
    left["Counterparty"] = left["Counterparty"].str.upper()
    if left["Trade Ref"].duplicated().any():
        raise ValueError("Trade Ref must be unique for counterparty attribution.")
    normalized = _normalize(left, TRADE_FIELDS, "Internal trade blotter")
    normalized["Counterparty"] = left["Counterparty"].to_numpy()
    normalized["Buy Funding"] = np.where(normalized["Side"].eq("BUY"), normalized["Net Amount"], 0.0)
    normalized["Sell Receipts"] = np.where(normalized["Side"].eq("SELL"), normalized["Net Amount"], 0.0)
    normalized["Signed Net Settlement"] = normalized["Sell Receipts"] - normalized["Buy Funding"]

    reconciliation = reconcile_settlements(internal, custodian)
    status = reconciliation[["Trade Ref", "Reconciliation Status", "Exception"]].copy()
    detail = normalized.merge(status, on="Trade Ref", how="left", validate="one_to_one")
    detail["Reconciliation Status"] = detail["Reconciliation Status"].fillna("UNMATCHED_INTERNAL")
    detail["Unsettled Buy Funding"] = np.where(
        (~detail["Reconciliation Status"].eq("MATCHED_SETTLED")) & detail["Side"].eq("BUY"),
        detail["Net Amount"], 0.0)
    detail["Unsettled Sell Receipts"] = np.where(
        (~detail["Reconciliation Status"].eq("MATCHED_SETTLED")) & detail["Side"].eq("SELL"),
        detail["Net Amount"], 0.0)
    detail["Unsettled Net Cash"] = detail["Unsettled Sell Receipts"] - detail["Unsettled Buy Funding"]
    keys = ["Counterparty", "Settle Date", "Currency"]
    by_date = detail.groupby(keys, as_index=False, sort=True).agg(
        **{"Gross Buy Funding": ("Buy Funding", "sum"),
           "Gross Sell Receipts": ("Sell Receipts", "sum"),
           "Net Settlement Cash": ("Signed Net Settlement", "sum"),
           "Unsettled Buy Funding": ("Unsettled Buy Funding", "sum"),
           "Unsettled Sell Receipts": ("Unsettled Sell Receipts", "sum"),
           "Unsettled Net Cash": ("Unsettled Net Cash", "sum"),
           "Trade Count": ("Trade Ref", "count"),
           "Unsettled Trade Count": ("Reconciliation Status", lambda x: int((~x.eq("MATCHED_SETTLED")).sum()))}
    )
    by_counterparty = detail.groupby(["Counterparty", "Currency"], as_index=False, sort=True).agg(
        **{"Gross Buy Funding": ("Buy Funding", "sum"),
           "Gross Sell Receipts": ("Sell Receipts", "sum"),
           "Net Settlement Cash": ("Signed Net Settlement", "sum"),
           "Unsettled Buy Funding": ("Unsettled Buy Funding", "sum"),
           "Unsettled Sell Receipts": ("Unsettled Sell Receipts", "sum"),
           "Unsettled Net Cash": ("Unsettled Net Cash", "sum"),
           "Trade Count": ("Trade Ref", "count"),
           "Unsettled Trade Count": ("Reconciliation Status", lambda x: int((~x.eq("MATCHED_SETTLED")).sum()))}
    )
    by_counterparty["Absolute Unsettled Net Exposure"] = by_counterparty["Unsettled Net Cash"].abs()
    by_counterparty["Currency Exposure Share %"] = (
        by_counterparty["Absolute Unsettled Net Exposure"] /
        by_counterparty.groupby("Currency")["Absolute Unsettled Net Exposure"].transform("sum").replace(0, np.nan) * 100
    ).fillna(0.0)
    numeric = ["Gross Buy Funding", "Gross Sell Receipts", "Net Settlement Cash",
               "Unsettled Buy Funding", "Unsettled Sell Receipts", "Unsettled Net Cash"]
    for frame in (by_date, by_counterparty):
        if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
            raise ValueError("Counterparty exposure aggregation overflowed.")
    return {
        "by_settlement_date": by_date,
        "by_counterparty": by_counterparty.sort_values(
            ["Currency", "Absolute Unsettled Net Exposure", "Counterparty"],
            ascending=[True, False, True]),
        "trade_detail": detail.sort_values(["Currency", "Counterparty", "Settle Date", "Trade Ref"]),
        "counterparty_count": int(detail["Counterparty"].nunique()),
        "unsettled_trade_count": int((~detail["Reconciliation Status"].eq("MATCHED_SETTLED")).sum()),
        "netting_scope": "Explicit user-supplied Counterparty identifier × settlement date × currency. Analytical exposure only; not legal netting, credit-limit utilization or settlement instruction.",
    }



def analyze_counterparty_credit_stress(
    counterparty_exposure: pd.DataFrame,
    credit_limits: pd.DataFrame,
    credit_stress_pct: float = 0.0,
    funding_stress_pct: float = 0.0,
    delay_days: int = 0,
) -> dict:
    """Apply explicit counterparty/currency limits and transparent settlement stress assumptions."""
    required_exposure = {"Counterparty", "Currency", "Unsettled Net Cash",
                         "Unsettled Buy Funding", "Unsettled Sell Receipts"}
    required_limits = {"Counterparty", "Currency", "Credit Limit"}
    if not isinstance(counterparty_exposure, pd.DataFrame) or not required_exposure.issubset(counterparty_exposure.columns):
        raise ValueError("Counterparty exposure is missing required explicit identity or unsettled amount fields.")
    if not isinstance(credit_limits, pd.DataFrame) or not required_limits.issubset(credit_limits.columns):
        raise ValueError("Credit limit file requires Counterparty, Currency and Credit Limit columns.")
    for name, value in [("credit stress", credit_stress_pct), ("funding stress", funding_stress_pct)]:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < 0 or value > 1000:
            raise ValueError(f"{name} percentage must be finite and between 0 and 1000.")
    if isinstance(delay_days, bool) or not isinstance(delay_days, (int, np.integer)) or delay_days < 0 or delay_days > 365:
        raise ValueError("Settlement delay days must be an integer between 0 and 365.")
    exp = counterparty_exposure[list(required_exposure)].copy()
    lim = credit_limits[["Counterparty", "Currency", "Credit Limit"]].copy()
    for frame in (exp, lim):
        for col in ("Counterparty", "Currency"):
            frame[col] = frame[col].astype("string").str.strip().str.upper()
            if frame[col].isna().any() or frame[col].eq("").any():
                raise ValueError("Counterparty and Currency identifiers cannot be blank.")
    for col in ("Unsettled Net Cash", "Unsettled Buy Funding", "Unsettled Sell Receipts"):
        exp[col] = pd.to_numeric(exp[col], errors="coerce")
        if exp[col].isna().any() or not np.isfinite(exp[col].to_numpy(dtype=float)).all() or (exp[col] < 0).any() and col != "Unsettled Net Cash":
            raise ValueError(f"{col} must contain finite, valid amounts.")
    lim["Credit Limit"] = pd.to_numeric(lim["Credit Limit"], errors="coerce")
    if lim["Credit Limit"].isna().any() or not np.isfinite(lim["Credit Limit"].to_numpy(dtype=float)).all() or (lim["Credit Limit"] <= 0).any():
        raise ValueError("Credit limits must be finite positive amounts.")
    keys = ["Counterparty", "Currency"]
    if lim.duplicated(keys).any():
        raise ValueError("Credit limit key Counterparty × Currency must be unique.")
    if exp.duplicated(keys).any():
        raise ValueError("Counterparty exposure must be unique by Counterparty × Currency.")
    result = exp.merge(lim, on=keys, how="left", validate="one_to_one")
    result["Base Credit Exposure"] = result["Unsettled Net Cash"].abs()
    result["Stressed Credit Exposure"] = result["Base Credit Exposure"] * (1 + float(credit_stress_pct) / 100)
    result["Credit Limit Utilization %"] = result["Base Credit Exposure"] / result["Credit Limit"] * 100
    result["Stressed Limit Utilization %"] = result["Stressed Credit Exposure"] / result["Credit Limit"] * 100
    result["Limit Status"] = np.select(
        [result["Credit Limit"].isna(),
         result["Stressed Credit Exposure"] > result["Credit Limit"],
         result["Base Credit Exposure"] > result["Credit Limit"]],
        ["NO_LIMIT_CONFIGURED", "STRESS_BREACH", "BASE_BREACH"], default="WITHIN_LIMIT")
    result["Settlement Delay Days"] = int(delay_days)
    result["Delayed Sell Receipts at Risk"] = result["Unsettled Sell Receipts"]
    result["Stressed Gross Funding Requirement"] = result["Unsettled Buy Funding"] * (1 + float(funding_stress_pct) / 100)
    result["Incremental Funding Buffer"] = result["Stressed Gross Funding Requirement"] - result["Unsettled Buy Funding"]
    finite_fields = ["Base Credit Exposure", "Stressed Credit Exposure",
                     "Stressed Gross Funding Requirement", "Incremental Funding Buffer"]
    if not np.isfinite(result[finite_fields].to_numpy(dtype=float)).all():
        raise ValueError("Credit or settlement stress calculation overflowed.")
    configured = result["Credit Limit"].notna()
    if configured.any() and not np.isfinite(result.loc[configured, ["Credit Limit Utilization %", "Stressed Limit Utilization %"]].to_numpy(dtype=float)).all():
        raise ValueError("Credit limit utilization calculation overflowed.")
    result = result.sort_values(["Currency", "Stressed Limit Utilization %", "Counterparty"],
                                ascending=[True, False, True], na_position="last")
    return {
        "detail": result,
        "base_breaches": int(result["Limit Status"].eq("BASE_BREACH").sum()),
        "stress_breaches": int(result["Limit Status"].eq("STRESS_BREACH").sum()),
        "missing_limits": int(result["Limit Status"].eq("NO_LIMIT_CONFIGURED").sum()),
        "stressed_funding_total_by_currency": result.groupby("Currency", as_index=False).agg(
            **{"Stressed Gross Funding Requirement": ("Stressed Gross Funding Requirement", "sum"),
               "Incremental Funding Buffer": ("Incremental Funding Buffer", "sum"),
               "Delayed Sell Receipts at Risk": ("Delayed Sell Receipts at Risk", "sum")}),
        "assumptions": (
            f"Credit exposure is absolute unsettled net cash, stressed by {credit_stress_pct:.2f}%; "
            f"gross buy funding is stressed by {funding_stress_pct:.2f}%; "
            f"sell receipts are assumed unavailable for {delay_days} delay days. "
            "These are user-defined what-if assumptions, not calibrated PD/LGD, legal credit exposure or live limits."
        ),
    }



def analyze_counterparty_cva(default_risk: pd.DataFrame) -> dict:
    """Calculate transparent single-horizon expected loss and discounted CVA proxy."""
    fields = ["Counterparty", "Currency", "EAD", "PD (%)", "LGD (%)", "Maturity (Years)", "Discount Rate (%)"]
    if not isinstance(default_risk, pd.DataFrame) or not set(fields).issubset(default_risk.columns):
        raise ValueError("Default-risk input requires: " + ", ".join(fields))
    data = default_risk[fields].copy()
    for col in ["Counterparty", "Currency"]:
        data[col] = data[col].astype("string").str.strip().str.upper()
        if data[col].isna().any() or data[col].eq("").any():
            raise ValueError("Counterparty and Currency identifiers cannot be blank.")
    if data.duplicated(["Counterparty", "Currency"]).any():
        raise ValueError("Default-risk key Counterparty × Currency must be unique.")
    numeric = ["EAD", "PD (%)", "LGD (%)", "Maturity (Years)", "Discount Rate (%)"]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data[numeric].isna().any().any() or not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Default-risk parameters must be finite numeric values.")
    if (data["EAD"] < 0).any() or (data["Maturity (Years)"] <= 0).any():
        raise ValueError("EAD must be non-negative and maturity must be positive.")
    if ((data["PD (%)"] < 0) | (data["PD (%)"] > 100)).any() or ((data["LGD (%)"] < 0) | (data["LGD (%)"] > 100)).any():
        raise ValueError("PD and LGD must be between 0 and 100 percent.")
    if ((data["Discount Rate (%)"] <= -99.9) | (data["Discount Rate (%)"] > 1000)).any():
        raise ValueError("Discount rate must be greater than -99.9% and no more than 1000%.")
    data["PD Decimal"] = data["PD (%)"] / 100.0
    data["LGD Decimal"] = data["LGD (%)"] / 100.0
    data["Expected Loss"] = data["EAD"] * data["PD Decimal"] * data["LGD Decimal"]
    data["Discount Factor"] = (1.0 + data["Discount Rate (%)"] / 100.0) ** data["Maturity (Years)"]
    data["CVA Proxy"] = data["Expected Loss"] / data["Discount Factor"]
    data["Expected Loss Rate %"] = np.where(data["EAD"] > 0, data["Expected Loss"] / data["EAD"] * 100.0, 0.0)
    if not np.isfinite(data[["Expected Loss", "Discount Factor", "CVA Proxy", "Expected Loss Rate %"]].to_numpy(dtype=float)).all():
        raise ValueError("Expected loss or CVA calculation overflowed.")
    currency = data.groupby("Currency", as_index=False).agg(**{"Total EAD": ("EAD", "sum"),
        "Expected Loss": ("Expected Loss", "sum"), "CVA Proxy": ("CVA Proxy", "sum"),
        "Counterparty Count": ("Counterparty", "nunique")})
    if not np.isfinite(currency[["Total EAD", "Expected Loss", "CVA Proxy"]].to_numpy(dtype=float)).all():
        raise ValueError("Currency-level CVA aggregation overflowed.")
    return {"detail": data.sort_values(["Currency", "CVA Proxy", "Counterparty"], ascending=[True, False, True]),
            "currency_summary": currency, "total_counterparties": int(data["Counterparty"].nunique()),
            "total_expected_loss": float(data["Expected Loss"].sum()), "total_cva_proxy": float(data["CVA Proxy"].sum()),
            "methodology": "Single-horizon expected loss = EAD × cumulative PD at stated horizon × LGD. CVA proxy discounts expected loss at supplied rate over stated maturity. No exposure profile, survival curve, recovery timing, wrong-way risk, netting set, collateral, CVA capital, market-implied PD or regulatory CVA model is included."}



def analyze_counterparty_portfolio_risk(default_risk: pd.DataFrame, simulations: int = 10000,
                                        seed: int = 42, confidence: float = 0.99) -> dict:
    """Currency-separated concentration and independent-default portfolio loss simulation."""
    cva = analyze_counterparty_cva(default_risk)
    if isinstance(simulations, (bool, np.bool_)) or not isinstance(simulations, (int, np.integer)) or not 100 <= simulations <= 500000:
        raise ValueError("Simulations must be an integer between 100 and 500000.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")
    if isinstance(confidence, (bool, np.bool_)) or not np.isfinite(confidence) or not 0.5 < float(confidence) < 1:
        raise ValueError("Confidence must be greater than 50% and less than 100%.")
    d = cva["detail"].copy()
    d["Expected Loss Contribution"] = d["Expected Loss"]
    d["Currency EAD"] = d.groupby("Currency")["EAD"].transform("sum")
    d["EAD Share %"] = np.where(d["Currency EAD"] > 0, d["EAD"] / d["Currency EAD"] * 100.0, 0.0)
    concentration = d.groupby("Currency", as_index=False).agg(
        **{"Total EAD": ("EAD", "sum"), "Counterparty Count": ("Counterparty", "nunique"),
           "Largest Counterparty Share %": ("EAD Share %", "max"),
           "HHI": ("EAD Share %", lambda x: float(np.square(x / 100.0).sum() * 10000.0))})
    if not np.isfinite(concentration[["Total EAD", "Largest Counterparty Share %", "HHI"]].to_numpy(dtype=float)).all():
        raise ValueError("Counterparty concentration aggregation overflowed.")
    rng = np.random.default_rng(int(seed))
    defaults = rng.random((int(simulations), len(d))) < (d["PD Decimal"].to_numpy(dtype=float)[None, :])
    losses = defaults @ (d["EAD"].to_numpy(dtype=float) * d["LGD Decimal"].to_numpy(dtype=float))
    if not np.isfinite(losses).all():
        raise ValueError("Portfolio default-loss simulation overflowed.")
    var = float(np.quantile(losses, float(confidence)))
    tail = losses[losses >= var]
    summary = {"simulations": int(simulations), "seed": int(seed), "confidence": float(confidence),
               "mean_loss": float(losses.mean()), "probability_any_default_pct": float((defaults.any(axis=1).mean()) * 100.0),
               "var": var, "expected_shortfall": float(tail.mean()) if len(tail) else var,
               "maximum_simulated_loss": float(losses.max())}
    return {"counterparty_detail": d.sort_values(["Currency", "EAD Share %"], ascending=[True, False]),
            "concentration": concentration, "simulation": summary,
            "loss_distribution": pd.DataFrame({"Simulated Portfolio Loss": losses}),
            "methodology": "Independent Bernoulli defaults using supplied cumulative PD at each counterparty horizon; loss = EAD × LGD on default. No default dependence, wrong-way adjustment, netting, collateral, recovery timing or cross-currency conversion. Results are scenario diagnostics, not regulatory capital or a calibrated portfolio model."}



def analyze_correlated_default_risk(default_risk: pd.DataFrame, simulations: int = 20000,
                                    seed: int = 42, confidence: float = 0.99,
                                    asset_correlation: float = 0.20,
                                    lgd_addon_pct: float = 0.0,
                                    systemic_stress_z: float = -2.0) -> dict:
    """One-factor Gaussian-copula credit loss simulation, reported separately by currency."""
    from scipy.stats import norm

    cva = analyze_counterparty_cva(default_risk)
    if isinstance(simulations, (bool, np.bool_)) or not isinstance(simulations, (int, np.integer)) or not 100 <= simulations <= 500000:
        raise ValueError("Simulations must be an integer between 100 and 500000.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")
    if isinstance(confidence, (bool, np.bool_)) or not np.isfinite(confidence) or not 0.5 < float(confidence) < 1:
        raise ValueError("Confidence must be greater than 50% and less than 100%.")
    if isinstance(asset_correlation, (bool, np.bool_)) or not np.isfinite(asset_correlation) or not 0 <= float(asset_correlation) < 1:
        raise ValueError("Asset correlation must be in [0, 1).")
    if isinstance(lgd_addon_pct, (bool, np.bool_)) or not np.isfinite(lgd_addon_pct) or not 0 <= float(lgd_addon_pct) <= 100:
        raise ValueError("LGD add-on must be between 0 and 100 percentage points.")
    if isinstance(systemic_stress_z, (bool, np.bool_)) or not np.isfinite(systemic_stress_z) or not -5 <= float(systemic_stress_z) <= 5:
        raise ValueError("Systemic stress Z must be between -5 and 5.")
    d = cva["detail"].copy().reset_index(drop=True)
    pd_values = d["PD Decimal"].to_numpy(dtype=float)
    lgd = np.minimum(1.0, d["LGD Decimal"].to_numpy(dtype=float) + float(lgd_addon_pct) / 100.0)
    loss_given_default = d["EAD"].to_numpy(dtype=float) * lgd
    rho = float(asset_correlation)
    root_rho, root_idio = np.sqrt(rho), np.sqrt(1.0-rho)
    rng = np.random.default_rng(int(seed))
    systemic = rng.standard_normal(int(simulations))
    idiosyncratic = rng.standard_normal((int(simulations), len(d)))
    latent = root_rho * systemic[:, None] + root_idio * idiosyncratic
    thresholds = norm.ppf(np.clip(pd_values, 1e-12, 1-1e-12))
    defaults = latent < thresholds[None, :]
    defaults[:, pd_values <= 0] = False
    defaults[:, pd_values >= 1] = True
    losses = defaults * loss_given_default[None, :]
    if not np.isfinite(losses).all():
        raise ValueError("Correlated portfolio default-loss simulation overflowed.")
    currency_rows, distribution = [], pd.DataFrame({"Simulation": np.arange(1, int(simulations)+1)})
    for currency in sorted(d["Currency"].unique()):
        mask = d["Currency"].eq(currency).to_numpy()
        currency_losses = losses[:, mask].sum(axis=1)
        if not np.isfinite(currency_losses).all():
            raise ValueError("Currency-level correlated loss aggregation overflowed.")
        var = float(np.quantile(currency_losses, float(confidence)))
        tail = currency_losses[currency_losses >= var]
        currency_rows.append({
            "Currency": currency, "Total EAD": float(d.loc[mask, "EAD"].sum()),
            "Expected Loss": float(np.mean(currency_losses)), "VaR": var,
            "Expected Shortfall": float(tail.mean()) if len(tail) else var,
            "Probability Any Default %": float((defaults[:, mask].any(axis=1).mean())*100.0),
            "Probability Multiple Defaults %": float(((defaults[:, mask].sum(axis=1) > 1).mean())*100.0),
            "Systemic Stress Expected Loss": float(np.sum(
                norm.cdf((thresholds[mask] - root_rho*float(systemic_stress_z))/root_idio)
                * loss_given_default[mask])),
        })
        distribution[f"{currency} Simulated Loss"] = currency_losses
    summary = pd.DataFrame(currency_rows)
    numeric = [c for c in summary.columns if c != "Currency"]
    if not np.isfinite(summary[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Correlated credit risk summary overflowed.")
    return {
        "summary": summary, "loss_distribution": distribution,
        "controls": {"simulations": int(simulations), "seed": int(seed),
                     "confidence": float(confidence), "asset_correlation": rho,
                     "lgd_addon_pct": float(lgd_addon_pct),
                     "systemic_stress_z": float(systemic_stress_z)},
        "methodology": "One-factor Gaussian copula: latent obligor score = sqrt(rho) × common systemic factor + sqrt(1-rho) × idiosyncratic shock; default occurs below the supplied cumulative-PD quantile. LGD add-on is applied in percentage points and capped at 100%. Loss statistics are reported separately by currency; no cross-currency aggregation or conversion is performed. Systemic stress expected loss uses the selected fixed systemic Z and conditional default probabilities. Equicorrelation is an assumption, not calibrated dependence; PD horizons must be comparable. No netting, collateral, wrong-way adjustment, multi-period migration or regulatory capital calibration."
    }


def analyze_credit_rating_migration(transitions: pd.DataFrame, portfolio: pd.DataFrame | None = None,
                                    rating_order: tuple[str, ...] = ("AAA","AA","A","BBB","BB","B","CCC","CC","C","D")) -> dict:
    """Build an observed one-period rating transition matrix and optional portfolio migration loss view."""
    transition_cols = ["From Rating", "To Rating", "Count"]
    if not isinstance(transitions, pd.DataFrame) or transitions.empty or not set(transition_cols).issubset(transitions.columns):
        raise ValueError("Transition history requires From Rating, To Rating and Count columns.")
    order = tuple(str(x).strip().upper() for x in rating_order)
    if len(order) < 2 or len(set(order)) != len(order) or any(not x for x in order):
        raise ValueError("Rating order must contain at least two unique non-blank rating grades.")
    d = transitions[transition_cols].copy()
    for col in ["From Rating", "To Rating"]:
        d[col] = d[col].astype("string").str.strip().str.upper()
        if d[col].isna().any() or d[col].eq("").any() or (~d[col].isin(order)).any():
            raise ValueError(f"{col} contains a blank or rating outside the configured rating order.")
    d["Count"] = pd.to_numeric(d["Count"], errors="coerce")
    if d["Count"].isna().any() or not np.isfinite(d["Count"].to_numpy(dtype=float)).all() or (d["Count"] < 0).any():
        raise ValueError("Transition counts must be finite and non-negative.")
    if d.duplicated(["From Rating", "To Rating"]).any():
        raise ValueError("Each From Rating × To Rating pair must be unique.")
    count_matrix = d.pivot(index="From Rating", columns="To Rating", values="Count").reindex(index=order, columns=order).fillna(0.0)
    row_totals = count_matrix.sum(axis=1)
    if (row_totals <= 0).any():
        missing = list(row_totals.index[row_totals <= 0])
        raise ValueError("Every source rating needs positive observed transitions; missing: " + ", ".join(missing))
    probability = count_matrix.div(row_totals, axis=0)
    if not np.isfinite(probability.to_numpy(dtype=float)).all():
        raise ValueError("Transition probability matrix contains invalid values.")
    idx = {rating: i for i, rating in enumerate(order)}
    downgrade = pd.Series({rating: float(probability.loc[rating, [x for x in order if idx[x] > idx[rating]]].sum()) for rating in order})
    default = probability["D"].astype(float) if "D" in probability.columns else pd.Series(0.0, index=order)
    upgrade = pd.Series({rating: float(probability.loc[rating, [x for x in order if idx[x] < idx[rating]]].sum()) for rating in order})
    metrics = pd.DataFrame({"Current Rating": order,
                            "Upgrade Probability %": upgrade.reindex(order).to_numpy()*100.0,
                            "Downgrade Probability %": downgrade.reindex(order).to_numpy()*100.0,
                            "Default Transition Probability %": default.reindex(order).to_numpy()*100.0,
                            "Observed Transitions": row_totals.reindex(order).to_numpy()})
    portfolio_detail = pd.DataFrame()
    portfolio_summary = pd.DataFrame()
    if portfolio is not None:
        cols = ["Counterparty", "Currency", "Current Rating", "EAD", "LGD (%)"]
        if not isinstance(portfolio, pd.DataFrame) or portfolio.empty or not set(cols).issubset(portfolio.columns):
            raise ValueError("Portfolio migration view requires: " + ", ".join(cols))
        p = portfolio[cols].copy()
        for col in ["Counterparty", "Currency", "Current Rating"]:
            p[col] = p[col].astype("string").str.strip().str.upper()
            if p[col].isna().any() or p[col].eq("").any():
                raise ValueError(f"{col} cannot be blank.")
        if (~p["Current Rating"].isin(order)).any():
            raise ValueError("Portfolio contains a rating outside the configured rating order.")
        for col in ["EAD", "LGD (%)"]:
            p[col] = pd.to_numeric(p[col], errors="coerce")
        if p[["EAD", "LGD (%)"]].isna().any().any() or not np.isfinite(p[["EAD", "LGD (%)"]].to_numpy(dtype=float)).all():
            raise ValueError("Portfolio EAD and LGD must be finite numeric values.")
        if (p["EAD"] < 0).any() or ((p["LGD (%)"] < 0) | (p["LGD (%)"] > 100)).any():
            raise ValueError("EAD must be non-negative and LGD must be 0–100%.")
        p["Downgrade Probability %"] = p["Current Rating"].map(downgrade)*100.0
        p["Default Transition Probability %"] = p["Current Rating"].map(default)*100.0
        p["Expected Default Loss"] = p["EAD"] * p["Default Transition Probability %"]/100.0 * p["LGD (%)"]/100.0
        p["Downgrade Exposure"] = p["EAD"] * p["Downgrade Probability %"]/100.0
        if not np.isfinite(p[["Expected Default Loss", "Downgrade Exposure"]].to_numpy(dtype=float)).all():
            raise ValueError("Portfolio migration loss aggregation overflowed.")
        portfolio_summary = p.groupby("Currency", as_index=False).agg(
            **{"Total EAD": ("EAD", "sum"), "Expected Default Loss": ("Expected Default Loss", "sum"),
               "Downgrade Exposure": ("Downgrade Exposure", "sum"),
               "Counterparty Count": ("Counterparty", "nunique")})
        if not np.isfinite(portfolio_summary[["Total EAD", "Expected Default Loss", "Downgrade Exposure"]].to_numpy(dtype=float)).all():
            raise ValueError("Currency migration summary overflowed.")
        portfolio_detail = p.sort_values(["Currency", "Expected Default Loss"], ascending=[True, False])
    return {"count_matrix": count_matrix, "transition_matrix": probability,
            "rating_metrics": metrics, "portfolio_detail": portfolio_detail,
            "portfolio_summary": portfolio_summary,
            "methodology": "Observed one-period transition frequencies normalized by source rating. Rating order is best-to-worst; downgrade means movement to a later grade and D is treated as default. Portfolio expected default loss = EAD × observed one-period transition probability to D × LGD. No multi-period matrix powers, rating calibration, external agency mapping, macro conditioning, recovery timing or regulatory capital model."}


def analyze_credit_portfolio_stress(portfolio: pd.DataFrame, transition_matrix: pd.DataFrame,
                                    default_stress_multiplier: float = 2.0,
                                    lgd_addon_pct: float = 0.0,
                                    confidence: float = 0.99) -> dict:
    """Deterministic rating-default stress and independent-obligor economic-capital proxy by currency."""
    cols = ["Counterparty", "Currency", "Current Rating", "EAD", "LGD (%)"]
    if not isinstance(portfolio, pd.DataFrame) or portfolio.empty or not set(cols).issubset(portfolio.columns):
        raise ValueError("Portfolio requires: " + ", ".join(cols))
    if not isinstance(transition_matrix, pd.DataFrame) or transition_matrix.empty or "D" not in transition_matrix.columns:
        raise ValueError("A transition probability matrix with a D default column is required.")
    if isinstance(default_stress_multiplier, (bool, np.bool_)) or not np.isfinite(default_stress_multiplier) or not 1 <= float(default_stress_multiplier) <= 20:
        raise ValueError("Default stress multiplier must be between 1 and 20.")
    if isinstance(lgd_addon_pct, (bool, np.bool_)) or not np.isfinite(lgd_addon_pct) or not 0 <= float(lgd_addon_pct) <= 100:
        raise ValueError("LGD add-on must be between 0 and 100 percentage points.")
    if isinstance(confidence, (bool, np.bool_)) or not np.isfinite(confidence) or not 0.5 < float(confidence) < 1:
        raise ValueError("Confidence must be greater than 50% and less than 100%.")
    p = portfolio[cols].copy()
    for col in ["Counterparty", "Currency", "Current Rating"]:
        p[col] = p[col].astype("string").str.strip().str.upper()
        if p[col].isna().any() or p[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    if p.duplicated(["Counterparty", "Currency"]).any():
        raise ValueError("Counterparty × Currency portfolio keys must be unique.")
    p["EAD"] = pd.to_numeric(p["EAD"], errors="coerce")
    p["LGD (%)"] = pd.to_numeric(p["LGD (%)"], errors="coerce")
    if p[["EAD", "LGD (%)"]].isna().any().any() or not np.isfinite(p[["EAD", "LGD (%)"]].to_numpy(dtype=float)).all():
        raise ValueError("EAD and LGD must be finite numeric values.")
    if (p["EAD"] < 0).any() or ((p["LGD (%)"] < 0) | (p["LGD (%)"] > 100)).any():
        raise ValueError("EAD must be non-negative and LGD must be 0–100%.")
    if (~p["Current Rating"].isin(transition_matrix.index)).any():
        raise ValueError("Portfolio contains a rating missing from the transition matrix.")
    base_pd = p["Current Rating"].map(transition_matrix["D"]).to_numpy(dtype=float)
    stress_pd = np.minimum(1.0, base_pd * float(default_stress_multiplier))
    lgd = np.minimum(100.0, p["LGD (%)"].to_numpy(dtype=float) + float(lgd_addon_pct))/100.0
    ead = p["EAD"].to_numpy(dtype=float)
    base_loss = ead * base_pd * lgd
    stress_loss = ead * stress_pd * lgd
    unexpected = np.sqrt(np.maximum(0.0, ead*ead*stress_pd*(1.0-stress_pd)*lgd*lgd))
    p["Base Default Probability %"] = base_pd*100.0
    p["Stressed Default Probability %"] = stress_pd*100.0
    p["Stressed LGD %"] = lgd*100.0
    p["Base Expected Loss"] = base_loss
    p["Stressed Expected Loss"] = stress_loss
    p["Incremental Stress Loss"] = stress_loss-base_loss
    p["Independent Credit Risk Capital Proxy"] = unexpected
    if not np.isfinite(p[["Base Expected Loss","Stressed Expected Loss","Incremental Stress Loss","Independent Credit Risk Capital Proxy"]].to_numpy(dtype=float)).all():
        raise ValueError("Credit stress calculation overflowed.")
    summary=p.groupby("Currency",as_index=False).agg(
        **{"Total EAD":("EAD","sum"),"Base Expected Loss":("Base Expected Loss","sum"),
           "Stressed Expected Loss":("Stressed Expected Loss","sum"),
           "Incremental Stress Loss":("Incremental Stress Loss","sum"),
           "Independent Credit Risk Capital Proxy":("Independent Credit Risk Capital Proxy",lambda x: float(np.sqrt(np.square(x).sum())))})
    if not np.isfinite(summary.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Credit stress currency aggregation overflowed.")
    return {"detail":p.sort_values(["Currency","Stressed Expected Loss"],ascending=[True,False]),
            "summary":summary,"controls":{"default_stress_multiplier":float(default_stress_multiplier),
            "lgd_addon_pct":float(lgd_addon_pct),"confidence":float(confidence)},
            "methodology":"Default probability stress = min(100%, observed one-period transition probability to D × stress multiplier); stressed LGD adds percentage points and is capped at 100%. Economic capital is an independent-obligor standard-deviation proxy sqrt(sum(EAD² × PD × (1−PD) × LGD²)); confidence is recorded for scenario governance but is not used to convert this proxy into a quantile. Currency buckets are kept separate. No default dependence, multi-period transition, diversification calibration, collateral, netting, macro calibration or regulatory capital methodology."}

def analyze_wrong_way_risk(history: pd.DataFrame, warning_threshold: float = 0.30) -> dict:
    """Measure exposure correlation with adverse market-factor moves by counterparty/currency."""
    fields = ["Date", "Counterparty", "Currency", "Exposure", "Market Factor", "Factor Return"]
    if not isinstance(history, pd.DataFrame) or not set(fields).issubset(history.columns) or history.empty:
        raise ValueError("Wrong-way history requires: " + ", ".join(fields))
    if isinstance(warning_threshold, (bool, np.bool_)) or not np.isfinite(warning_threshold) or not 0 <= float(warning_threshold) <= 1:
        raise ValueError("Warning threshold must be between 0 and 1.")
    d = history[fields].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce").dt.normalize()
    for col in ["Counterparty", "Currency", "Market Factor"]:
        d[col] = d[col].astype("string").str.strip().str.upper()
        if d[col].isna().any() or d[col].eq("").any():
            raise ValueError(f"{col} cannot be blank.")
    for col in ["Exposure", "Factor Return"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if d[["Date", "Exposure", "Factor Return"]].isna().any().any() or not np.isfinite(d[["Exposure", "Factor Return"]].to_numpy(dtype=float)).all():
        raise ValueError("Wrong-way history dates and numeric values must be finite and valid.")
    if (d["Exposure"] < 0).any():
        raise ValueError("Exposure must be non-negative.")
    keys = ["Date", "Counterparty", "Currency", "Market Factor"]
    if d.duplicated(keys).any():
        raise ValueError("Wrong-way history keys Date × Counterparty × Currency × Market Factor must be unique.")
    d["Adverse Factor Move"] = -d["Factor Return"]
    rows = []
    for (cp, currency, factor), g in d.groupby(["Counterparty", "Currency", "Market Factor"], sort=True):
        valid = g[["Exposure", "Adverse Factor Move"]].dropna()
        pearson = valid["Exposure"].corr(valid["Adverse Factor Move"]) if len(valid) >= 5 else np.nan
        spearman = valid["Exposure"].corr(valid["Adverse Factor Move"], method="spearman") if len(valid) >= 5 else np.nan
        status = "INSUFFICIENT_HISTORY" if len(valid) < 5 else ("POTENTIAL_WRONG_WAY" if pearson >= float(warning_threshold) else "NO_THRESHOLD_BREACH")
        rows.append({"Counterparty": cp, "Currency": currency, "Market Factor": factor,
                     "Observations": int(len(valid)), "Pearson Exposure vs Adverse Move": pearson,
                     "Spearman Exposure vs Adverse Move": spearman, "Diagnostic": status})
    result = pd.DataFrame(rows)
    return {"detail": result, "potential_wrong_way_count": int(result["Diagnostic"].eq("POTENTIAL_WRONG_WAY").sum()),
            "methodology": "Pearson/Spearman correlation of exposure with negative factor returns; positive correlation indicates exposure tends to rise during adverse factor moves. Correlation is not causality or a calibrated EAD/PD adjustment. At least five aligned observations are required."}


def analyze_prime_brokerage(accounts: pd.DataFrame) -> dict:
    cols=["Account","Currency","Gross Long Market Value","Gross Short Market Value",
          "Debit Balance","Credit Balance","Financing Rate %","Short Rebate %","Initial Margin %","Maintenance Margin %"]
    if not isinstance(accounts,pd.DataFrame) or not set(cols).issubset(accounts.columns):
        raise ValueError("Prime brokerage accounts require: "+", ".join(cols))
    if accounts.empty: raise ValueError("Prime brokerage account schedule cannot be empty.")
    d=accounts[cols].copy()
    for col in ["Account","Currency"]:
        d[col]=d[col].astype(str).str.strip().str.upper()
        if d[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    if d["Account"].duplicated().any(): raise ValueError("Account must be unique per currency; split multi-currency accounts.")
    numeric=cols[2:]
    for col in numeric: d[col]=pd.to_numeric(d[col],errors="coerce")
    if not np.isfinite(d[numeric].to_numpy(dtype=float)).all(): raise ValueError("Prime brokerage numeric inputs must be finite.")
    if (d[["Gross Long Market Value","Gross Short Market Value","Debit Balance","Credit Balance"]] < 0).any().any():
        raise ValueError("Exposure and balances cannot be negative.")
    if ((d[["Financing Rate %","Short Rebate %","Initial Margin %","Maintenance Margin %"]] < 0) |
        (d[["Financing Rate %","Short Rebate %","Initial Margin %","Maintenance Margin %"]] > 100)).any().any():
        raise ValueError("Rates and margin percentages must be 0–100%.")
    if (d["Maintenance Margin %"]>d["Initial Margin %"]).any(): raise ValueError("Maintenance margin cannot exceed initial margin.")
    d["Net Market Exposure"]=d["Gross Long Market Value"]-d["Gross Short Market Value"]
    d["Gross Exposure"]=d["Gross Long Market Value"]+d["Gross Short Market Value"]
    d["Net Debit Funding"]=d["Debit Balance"]-d["Credit Balance"]
    d["Annual Debit Financing Cost"]=d["Debit Balance"]*d["Financing Rate %"]/100
    d["Annual Short Rebate"]=d["Gross Short Market Value"]*d["Short Rebate %"]/100
    d["Annual Net Financing Cost"]=d["Annual Debit Financing Cost"]-d["Annual Short Rebate"]
    d["Initial Margin Requirement"]=d["Gross Exposure"]*d["Initial Margin %"]/100
    d["Maintenance Margin Requirement"]=d["Gross Exposure"]*d["Maintenance Margin %"]/100
    d["Margin Headroom Proxy"]=d["Credit Balance"]-d["Maintenance Margin Requirement"]
    return {"accounts":d,"gross_exposure":float(d["Gross Exposure"].sum()),
            "net_exposure":float(d["Net Market Exposure"].sum()),
            "annual_net_financing_cost":float(d["Annual Net Financing Cost"].sum()),
            "initial_margin":float(d["Initial Margin Requirement"].sum()),
            "maintenance_margin":float(d["Maintenance Margin Requirement"].sum()),
            "negative_headroom_accounts":int(d["Margin Headroom Proxy"].lt(0).sum())}


def analyze_settlement_fails(fails: pd.DataFrame, annual_penalty_rate: float = 0.0,
                             day_count: int = 360, aging_thresholds: tuple[int,int] = (2,5)) -> dict:
    cols=["Fail Ref","Trade Ref","Account","Currency","Fail Date","Expected Settle Date",
          "Open Quantity","Reference Price","Fail Reason","Status"]
    if not isinstance(fails,pd.DataFrame) or not set(cols).issubset(fails.columns):
        raise ValueError("Settlement fails require: "+", ".join(cols))
    if fails.empty: raise ValueError("Settlement fails schedule cannot be empty.")
    d=fails[cols].copy()
    for col in ["Fail Ref","Trade Ref","Account","Currency","Fail Reason","Status"]:
        d[col]=d[col].astype(str).str.strip().str.upper()
        if d[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    if d["Fail Ref"].duplicated().any(): raise ValueError("Fail Ref must be unique.")
    for col in ["Fail Date","Expected Settle Date"]: d[col]=pd.to_datetime(d[col],errors="coerce").dt.normalize()
    for col in ["Open Quantity","Reference Price"]: d[col]=pd.to_numeric(d[col],errors="coerce")
    if d[["Fail Date","Expected Settle Date","Open Quantity","Reference Price"]].isna().any().any() or not np.isfinite(d[["Open Quantity","Reference Price"]].to_numpy(dtype=float)).all():
        raise ValueError("Fail dates and numeric exposure must be valid.")
    if (d[["Open Quantity","Reference Price"]] < 0).any().any() or annual_penalty_rate<0 or day_count<=0:
        raise ValueError("Fail exposure/rate/day-count cannot be negative or zero.")
    if (d["Expected Settle Date"]<d["Fail Date"]).any(): raise ValueError("Expected settle date cannot precede fail date.")
    d["Aging Days"]=(pd.Timestamp.today().normalize()-d["Fail Date"]).dt.days.clip(lower=0)
    d["Fail Market Value"]=d["Open Quantity"]*d["Reference Price"]
    d["Estimated Penalty"]=d["Fail Market Value"]*annual_penalty_rate/100*d["Aging Days"]/day_count
    d["Aging Bucket"]=np.select([d["Aging Days"]<=aging_thresholds[0],d["Aging Days"]<=aging_thresholds[1]],["0–2D","3–5D"],default=">5D")
    d["Escalation Flag"]=np.where(d["Aging Days"]>aging_thresholds[1],"ESCALATE","MONITOR")
    summary=d.groupby(["Currency","Aging Bucket"],as_index=False).agg(**{"Fail Market Value":("Fail Market Value","sum"),"Estimated Penalty":("Estimated Penalty","sum"),"Fail Count":("Fail Ref","count")})
    return {"fails":d,"summary":summary,"total_fail_market_value":float(d["Fail Market Value"].sum()),
            "estimated_penalty":float(d["Estimated Penalty"].sum()),
            "escalations":int(d["Escalation Flag"].eq("ESCALATE").sum())}


def analyze_ccp_margin(exposures: pd.DataFrame, concentration_addon_pct: float = 0.0,
                       stress_shock_pct: float = 0.0) -> dict:
    cols=["Clearing Member","Currency","Net Exposure","Initial Margin Posted","Eligible Collateral","Haircut %","Default Fund Contribution"]
    if not isinstance(exposures,pd.DataFrame) or not set(cols).issubset(exposures.columns):
        raise ValueError("CCP exposures require: "+", ".join(cols))
    if exposures.empty: raise ValueError("CCP exposure schedule cannot be empty.")
    d=exposures[cols].copy()
    for col in ["Clearing Member","Currency"]:
        d[col]=d[col].astype(str).str.strip().str.upper()
        if d[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    numeric=cols[2:]
    for col in numeric: d[col]=pd.to_numeric(d[col],errors="coerce")
    if not np.isfinite(d[numeric].to_numpy(dtype=float)).all(): raise ValueError("CCP numeric inputs must be finite.")
    if (d[["Initial Margin Posted","Eligible Collateral","Default Fund Contribution"]]<0).any().any() or ((d["Haircut %"]<0)|(d["Haircut %"]>100)).any():
        raise ValueError("Margin, collateral and default-fund values must be non-negative; haircut 0–100%.")
    if concentration_addon_pct<0 or stress_shock_pct<0: raise ValueError("CCP add-ons cannot be negative.")
    d["Net Eligible Collateral"]=d["Eligible Collateral"]*(1-d["Haircut %"]/100)
    d["Exposure Stress Loss"]=d["Net Exposure"].abs()*stress_shock_pct/100
    d["Concentration Add-on"]=d["Net Exposure"].abs()*concentration_addon_pct/100
    d["Indicative Margin Requirement"]=d["Exposure Stress Loss"]+d["Concentration Add-on"]
    d["Margin Coverage"]=d["Initial Margin Posted"]+d["Net Eligible Collateral"]-d["Indicative Margin Requirement"]
    d["Margin Status"]=np.where(d["Margin Coverage"]<0,"SHORTFALL","COVERED")
    summary=d.groupby("Currency",as_index=False).agg(**{"Stress Loss":("Exposure Stress Loss","sum"),"Concentration Add-on":("Concentration Add-on","sum"),"Margin Requirement":("Indicative Margin Requirement","sum"),"Margin Coverage":("Margin Coverage","sum")})
    return {"members":d,"summary":summary,"total_margin_shortfall":float((-d["Margin Coverage"]).clip(lower=0).sum()),
            "members_in_shortfall":int(d["Margin Status"].eq("SHORTFALL").sum())}


def evaluate_stock_borrow_locates(inventory: pd.DataFrame, requests: pd.DataFrame) -> pd.DataFrame:
    icols=["Lender","Symbol","Currency","Available Quantity","Borrow Fee %","Recallable"]
    rcols=["Locate Ref","Account","Symbol","Currency","Requested Quantity","Max Fee %"]
    if not isinstance(inventory,pd.DataFrame) or not set(icols).issubset(inventory.columns): raise ValueError("Borrow inventory requires: "+", ".join(icols))
    if not isinstance(requests,pd.DataFrame) or not set(rcols).issubset(requests.columns): raise ValueError("Locate requests require: "+", ".join(rcols))
    i,r=inventory[icols].copy(),requests[rcols].copy()
    for frame,cols in [(i,["Available Quantity","Borrow Fee %"]),(r,["Requested Quantity","Max Fee %"])]:
        for col in cols: frame[col]=pd.to_numeric(frame[col],errors="coerce")
        if not np.isfinite(frame[cols].to_numpy(dtype=float)).all(): raise ValueError("Locate quantities and rates must be finite.")
    for frame,cols in [(i,["Lender","Symbol","Currency","Recallable"]),(r,["Locate Ref","Account","Symbol","Currency"])]:
        for col in cols:
            frame[col]=frame[col].astype(str).str.strip().str.upper()
            if frame[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    if i[["Lender","Symbol","Currency"]].duplicated().any() or r["Locate Ref"].duplicated().any(): raise ValueError("Inventory key and Locate Ref must be unique.")
    if (i["Available Quantity"]<0).any() or (i["Borrow Fee %"]<0).any() or (r["Requested Quantity"]<=0).any() or (r["Max Fee %"]<0).any(): raise ValueError("Borrow quantities and fees are invalid.")
    i=i.reset_index(drop=True)
    rows=[]
    for _,req in r.iterrows():
        candidates=i[(i["Symbol"]==req["Symbol"])&(i["Currency"]==req["Currency"])&(i["Borrow Fee %"]<=req["Max Fee %"])&(i["Available Quantity"]>0)].sort_values(["Borrow Fee %","Available Quantity"],ascending=[True,False])
        remaining=float(req["Requested Quantity"])
        selected=[]
        for idx,lot in candidates.iterrows():
            take=min(remaining,float(i.at[idx,"Available Quantity"]))
            if take>0:
                selected.append(f"{lot['Lender']}:{take:g}@{lot['Borrow Fee %']:g}%")
                i.at[idx,"Available Quantity"]-=take
            remaining-=take
            if remaining<=1e-9: break
        filled=float(req["Requested Quantity"])-max(remaining,0)
        rows.append({"Locate Ref":req["Locate Ref"],"Account":req["Account"],"Symbol":req["Symbol"],"Currency":req["Currency"],"Requested Quantity":req["Requested Quantity"],"Located Quantity":filled,"Unfilled Quantity":max(remaining,0),"Locate Status":"LOCATED" if remaining<=1e-9 else ("PARTIAL" if filled>0 else "UNAVAILABLE"),"Allocation":" | ".join(selected)})
    return pd.DataFrame(rows)


def reconcile_corporate_action_custody(internal: pd.DataFrame, custodian: pd.DataFrame,
                                       quantity_tolerance: float = 1e-6,
                                       cash_tolerance: float = 1.0) -> pd.DataFrame:
    keys=["Event ID","Account","Symbol","Currency","Event Type"]
    fields=keys+["Entitled Quantity","Cash Entitlement","Status"]
    for frame,label in [(internal,"Internal CA entitlement"),(custodian,"Custodian CA statement")]:
        if not isinstance(frame,pd.DataFrame) or not set(fields).issubset(frame.columns): raise ValueError(f"{label} requires: "+", ".join(fields))
    left,right=internal[fields].copy(),custodian[fields].copy()
    for frame in [left,right]:
        for col in keys+["Status"]: frame[col]=frame[col].astype(str).str.strip().str.upper()
        for col in ["Entitled Quantity","Cash Entitlement"]: frame[col]=pd.to_numeric(frame[col],errors="coerce")
        if frame.isna().any().any() or not np.isfinite(frame[["Entitled Quantity","Cash Entitlement"]].to_numpy(dtype=float)).all(): raise ValueError("Corporate action records contain invalid values.")
    if left.duplicated(keys).any() or right.duplicated(keys).any(): raise ValueError("Corporate action keys must be unique.")
    m=left.merge(right,on=keys,how="outer",suffixes=("_Internal","_Custodian"),indicator=True)
    rows=[]
    for _,x in m.iterrows():
        if x["_merge"]=="left_only": status="MISSING_AT_CUSTODIAN"; reason="Entitlement not present at custodian."
        elif x["_merge"]=="right_only": status="UNEXPECTED_CUSTODIAN_ENTITLEMENT"; reason="Custodian entitlement not present internally."
        else:
            checks=[]
            if abs(x["Entitled Quantity_Internal"]-x["Entitled Quantity_Custodian"])>quantity_tolerance: checks.append("Entitled Quantity")
            if abs(x["Cash Entitlement_Internal"]-x["Cash Entitlement_Custodian"])>cash_tolerance: checks.append("Cash Entitlement")
            if x["Status_Internal"]!=x["Status_Custodian"]: checks.append("Status")
            status="BREAK" if checks else "MATCHED"
            reason="Mismatch: "+", ".join(checks) if checks else "Entitlement and status matched."
        rows.append({"Event ID":x["Event ID"],"Account":x["Account"],"Symbol":x["Symbol"],"Event Type":x["Event Type"],"Reconciliation Status":status,"Exception":reason,"Internal Quantity":x.get("Entitled Quantity_Internal"),"Custodian Quantity":x.get("Entitled Quantity_Custodian"),"Internal Cash":x.get("Cash Entitlement_Internal"),"Custodian Cash":x.get("Cash Entitlement_Custodian")})
    return pd.DataFrame(rows)


def analyze_sector_credit_contagion(portfolio: pd.DataFrame, transition_matrix: pd.DataFrame,
                                    sector_shock_pp: float = 5.0,
                                    spillovers: pd.DataFrame | None = None) -> dict:
    """Sector concentration and transparent one-step sector-to-sector PD spillover stress."""
    cols=["Counterparty","Currency","Sector","Current Rating","EAD","LGD (%)"]
    if not isinstance(portfolio,pd.DataFrame) or portfolio.empty or not set(cols).issubset(portfolio.columns):
        raise ValueError("Sector credit portfolio requires: "+", ".join(cols))
    if not isinstance(transition_matrix,pd.DataFrame) or "D" not in transition_matrix.columns:
        raise ValueError("Transition matrix must include D default probability.")
    if isinstance(sector_shock_pp,(bool,np.bool_)) or not np.isfinite(sector_shock_pp) or not 0<=float(sector_shock_pp)<=100:
        raise ValueError("Sector PD shock must be between 0 and 100 percentage points.")
    p=portfolio[cols].copy()
    for col in ["Counterparty","Currency","Sector","Current Rating"]:
        p[col]=p[col].astype("string").str.strip().str.upper()
        if p[col].isna().any() or p[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    if p.duplicated(["Counterparty","Currency"]).any(): raise ValueError("Counterparty × Currency keys must be unique.")
    for col in ["EAD","LGD (%)"]: p[col]=pd.to_numeric(p[col],errors="coerce")
    if p[["EAD","LGD (%)"]].isna().any().any() or not np.isfinite(p[["EAD","LGD (%)"]].to_numpy(dtype=float)).all():
        raise ValueError("EAD and LGD must be finite numeric values.")
    if (p["EAD"]<0).any() or ((p["LGD (%)"]<0)|(p["LGD (%)"]>100)).any(): raise ValueError("EAD must be non-negative and LGD 0–100%.")
    if (~p["Current Rating"].isin(transition_matrix.index)).any(): raise ValueError("Portfolio rating missing from transition matrix.")
    active=set(p["Sector"])
    links=pd.DataFrame(columns=["Source Sector","Affected Sector","PD Uplift (pp)"])
    if spillovers is not None:
        req=["Source Sector","Affected Sector","PD Uplift (pp)"]
        if not isinstance(spillovers,pd.DataFrame) or not set(req).issubset(spillovers.columns):
            raise ValueError("Spillover map requires: "+", ".join(req))
        links=spillovers[req].copy()
        for col in ["Source Sector","Affected Sector"]:
            links[col]=links[col].astype("string").str.strip().str.upper()
            if links[col].isna().any() or links[col].eq("").any(): raise ValueError("Spillover sector names cannot be blank.")
        links["PD Uplift (pp)"]=pd.to_numeric(links["PD Uplift (pp)"],errors="coerce")
        if links["PD Uplift (pp)"].isna().any() or not np.isfinite(links["PD Uplift (pp)"].to_numpy(dtype=float)).all():
            raise ValueError("Spillover uplift must be finite.")
        if (links["PD Uplift (pp)"]<0).any(): raise ValueError("Spillover uplift must be non-negative.")
        if links.duplicated(["Source Sector","Affected Sector"]).any(): raise ValueError("Duplicate sector spillover edges are not allowed.")
        if (~links["Source Sector"].isin(active)).any() or (~links["Affected Sector"].isin(active)).any():
            raise ValueError("Spillover edges must connect sectors present in the portfolio.")
    incoming=links.loc[links["Source Sector"].isin(active)].groupby("Affected Sector")["PD Uplift (pp)"].sum().to_dict()
    p["Base PD %"]=p["Current Rating"].map(transition_matrix["D"]).to_numpy(dtype=float)*100.0
    p["Contagion Uplift (pp)"]=p["Sector"].map(incoming).fillna(0.0)
    p["Total PD Shock (pp)"]=float(sector_shock_pp)+p["Contagion Uplift (pp)"]
    p["Stressed PD %"]=np.minimum(100.0,p["Base PD %"]+p["Total PD Shock (pp)"])
    p["Base Expected Loss"]=p["EAD"]*p["Base PD %"]/100.0*p["LGD (%)"]/100.0
    p["Stressed Expected Loss"]=p["EAD"]*p["Stressed PD %"]/100.0*p["LGD (%)"]/100.0
    p["Incremental Stress Loss"]=p["Stressed Expected Loss"]-p["Base Expected Loss"]
    if not np.isfinite(p[["Base Expected Loss","Stressed Expected Loss","Incremental Stress Loss"]].to_numpy(dtype=float)).all():
        raise ValueError("Sector credit stress calculation overflowed.")
    sector=p.groupby(["Currency","Sector"],as_index=False).agg(
        **{"Total EAD":("EAD","sum"),"Base Expected Loss":("Base Expected Loss","sum"),
           "Stressed Expected Loss":("Stressed Expected Loss","sum"),
           "Incremental Stress Loss":("Incremental Stress Loss","sum"),
           "Contagion Uplift (pp)":("Contagion Uplift (pp)","max"),
           "Stressed PD %":("Stressed PD %","mean"),"Counterparty Count":("Counterparty","nunique")})
    sector["Currency EAD Share %"]=sector["Total EAD"]/sector.groupby("Currency")["Total EAD"].transform("sum")*100.0
    concentration=sector.groupby("Currency",as_index=False).agg(
        **{"Total EAD":("Total EAD","sum"),"Sector HHI":("Currency EAD Share %",lambda z:float(np.square(z/100.0).sum()*10000)),
           "Largest Sector Share %":("Currency EAD Share %","max"),"Sector Count":("Sector","nunique")})
    if not np.isfinite(sector.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all() or not np.isfinite(concentration.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Sector aggregation overflowed.")
    return {"detail":p.sort_values(["Currency","Sector","Stressed Expected Loss"],ascending=[True,True,False]),
            "sector_summary":sector.sort_values(["Currency","Stressed Expected Loss"],ascending=[True,False]),
            "concentration":concentration,"spillovers":links,
            "methodology":"One-step sector stress: stressed PD = min(100%, base one-period rating transition PD + common sector shock + sum of explicitly supplied incoming spillover uplifts). Sector HHI is calculated from EAD shares within each currency. No iterative contagion cascade, endogenous default feedback, cross-currency conversion, macro calibration, collateral/netting or regulatory capital interpretation."}


def analyze_credit_early_warning(history: pd.DataFrame, transition_matrix: pd.DataFrame,
                                 pd_increase_threshold_pp: float = 1.0,
                                 sector_limit_pct: float = 30.0) -> dict:
    """Compare latest two portfolio snapshots and produce transparent rating/exposure watchlist alerts."""
    cols=["Snapshot Date","Counterparty","Currency","Sector","Rating","EAD"]
    if not isinstance(history,pd.DataFrame) or history.empty or not set(cols).issubset(history.columns):
        raise ValueError("Credit history requires: "+", ".join(cols))
    if not isinstance(transition_matrix,pd.DataFrame) or "D" not in transition_matrix.columns:
        raise ValueError("A rating transition matrix with D default probability is required.")
    for name,value,low,high in [("PD increase threshold",pd_increase_threshold_pp,0,100),("Sector limit",sector_limit_pct,0,100)]:
        if isinstance(value,(bool,np.bool_)) or not np.isfinite(value) or not low<=float(value)<=high:
            raise ValueError(f"{name} must be between {low} and {high}.")
    d=history[cols].copy()
    d["Snapshot Date"]=pd.to_datetime(d["Snapshot Date"],errors="coerce").dt.normalize()
    for col in ["Counterparty","Currency","Sector","Rating"]:
        d[col]=d[col].astype("string").str.strip().str.upper()
        if d[col].isna().any() or d[col].eq("").any(): raise ValueError(f"{col} cannot be blank.")
    d["EAD"]=pd.to_numeric(d["EAD"],errors="coerce")
    if d["Snapshot Date"].isna().any() or d["EAD"].isna().any() or not np.isfinite(d["EAD"].to_numpy(dtype=float)).all() or (d["EAD"]<0).any():
        raise ValueError("Snapshot dates and EAD must be valid; EAD must be finite and non-negative.")
    if d.duplicated(["Snapshot Date","Counterparty","Currency"]).any():
        raise ValueError("Duplicate snapshot/counterparty/currency observations.")
    if (~d["Rating"].isin(transition_matrix.index)).any():
        raise ValueError("History contains a rating absent from the transition matrix.")
    dates=sorted(d["Snapshot Date"].unique())
    if len(dates)<2: raise ValueError("At least two distinct snapshot dates are required.")
    previous=d.loc[d["Snapshot Date"].eq(dates[-2])].drop(columns="Snapshot Date")
    latest=d.loc[d["Snapshot Date"].eq(dates[-1])].drop(columns="Snapshot Date")
    keys=["Counterparty","Currency"]
    merged=latest.merge(previous[keys+["Rating","EAD"]],on=keys,how="left",suffixes=("_Current","_Previous"),indicator=True)
    order=list(transition_matrix.index); rank={rating:i for i,rating in enumerate(order)}
    merged["Previous Rating"]=merged["Rating_Previous"].fillna("NEW")
    merged["Rating Downgrade"]=merged.apply(lambda z: bool(z["_merge"]=="both" and rank[z["Rating_Current"]]>rank[z["Rating_Previous"]]),axis=1)
    pd_map=transition_matrix["D"].astype(float)*100.0
    merged["Current Default Transition PD %"]=merged["Rating_Current"].map(pd_map)
    merged["Previous Default Transition PD %"]=merged["Rating_Previous"].map(pd_map)
    merged["PD Increase (pp)"]=(merged["Current Default Transition PD %"]-merged["Previous Default Transition PD %"]).fillna(merged["Current Default Transition PD %"])
    merged["EAD Change"]=merged["EAD_Current"]-merged["EAD_Previous"].fillna(0.0)
    merged["New Exposure"]=merged["_merge"].eq("left_only")
    merged["Alert Reasons"]=merged.apply(lambda z:"; ".join([reason for reason,hit in [
        ("RATING_DOWNGRADE",z["Rating Downgrade"]),("PD_INCREASE",z["PD Increase (pp)"]>=float(pd_increase_threshold_pp)),
        ("NEW_EXPOSURE",z["New Exposure"]),("EAD_INCREASE",z["EAD Change"]>0)] if hit]),axis=1)
    merged["Alert Status"]=np.where(merged["Alert Reasons"].eq(""),"NORMAL","REVIEW")
    sector=latest.groupby(["Currency","Sector"],as_index=False).agg(**{"Sector EAD":("EAD","sum"),"Counterparty Count":("Counterparty","nunique")})
    sector["Sector Share %"]=sector["Sector EAD"]/sector.groupby("Currency")["Sector EAD"].transform("sum")*100.0
    sector["Sector Limit %"]=float(sector_limit_pct)
    sector["Limit Status"]=np.where(sector["Sector Share %"]>float(sector_limit_pct),"LIMIT_BREACH","WITHIN_LIMIT")
    breach=sector.loc[sector["Limit Status"].eq("LIMIT_BREACH"),["Currency","Sector","Sector Share %"]]
    if not breach.empty:
        breached=set(zip(breach["Currency"],breach["Sector"]))
        mask=merged.apply(lambda z:(z["Currency"],z["Sector"]) in breached,axis=1)
        merged.loc[mask,"Alert Reasons"]=merged.loc[mask,"Alert Reasons"].map(lambda s:(s+"; " if s else "")+"SECTOR_CONCENTRATION_BREACH")
        merged.loc[mask,"Alert Status"]="REVIEW"
    alerts=merged.loc[merged["Alert Status"].eq("REVIEW")].copy()
    return {"watchlist":alerts.sort_values(["Alert Status","PD Increase (pp)","EAD_Current"],ascending=[True,False,False]),
            "snapshot_comparison":merged.drop(columns="_merge"),"sector_limits":sector.sort_values(["Currency","Sector Share %"],ascending=[True,False]),
            "snapshot_dates":[str(pd.Timestamp(dates[-2]).date()),str(pd.Timestamp(dates[-1]).date())],
            "methodology":"Latest two supplied snapshots are compared by Counterparty × Currency. Downgrade uses the supplied transition-matrix index order; PD change is the difference in one-period transition probability to D. Sector share uses latest-snapshot EAD within each currency. Alerts are deterministic review triggers, not predicted defaults or calibrated credit events. Missing counterparties in the latest snapshot are not interpreted as defaults."}


def analyze_institutional_credit_dashboard(portfolio: pd.DataFrame, transition_matrix: pd.DataFrame,
                                           spillovers: pd.DataFrame | None = None,
                                           history: pd.DataFrame | None = None,
                                           sector_shock_pp: float = 5.0,
                                           default_stress_multiplier: float = 2.0,
                                           lgd_addon_pct: float = 0.0,
                                           pd_increase_threshold_pp: float = 1.0,
                                           sector_limit_pct: float = 30.0) -> dict:
    """Consolidate credit stress, sector contagion, concentration and optional snapshot alerts."""
    required={"Counterparty","Currency","Sector","Current Rating","EAD","LGD (%)"}
    if not isinstance(portfolio,pd.DataFrame) or portfolio.empty or not required.issubset(portfolio.columns):
        raise ValueError("Institutional credit dashboard requires: "+", ".join(sorted(required)))
    stress=analyze_credit_portfolio_stress(portfolio,transition_matrix,default_stress_multiplier,lgd_addon_pct)
    sector=analyze_sector_credit_contagion(portfolio,transition_matrix,sector_shock_pp,spillovers)
    detail=stress["detail"].copy()
    detail["Sector"]=portfolio.set_index(["Counterparty","Currency"])["Sector"].reindex(
        pd.MultiIndex.from_frame(detail[["Counterparty","Currency"]])).to_numpy()
    concentration=detail.groupby(["Currency","Counterparty"],as_index=False).agg(**{"Counterparty EAD":("EAD","sum")})
    concentration["Currency EAD Share %"]=concentration["Counterparty EAD"]/concentration.groupby("Currency")["Counterparty EAD"].transform("sum")*100.0
    cp_summary=concentration.groupby("Currency",as_index=False).agg(
        **{"Counterparty HHI":("Currency EAD Share %",lambda z:float(np.square(z/100.0).sum()*10000)),
           "Largest Counterparty Share %":("Currency EAD Share %","max"),
           "Counterparty Count":("Counterparty","nunique")})
    dashboard=stress["summary"].merge(sector["concentration"][["Currency","Sector HHI","Largest Sector Share %","Sector Count"]],on="Currency",how="left").merge(cp_summary,on="Currency",how="left")
    dashboard["Stressed EL / EAD %"]=np.where(dashboard["Total EAD"]>0,dashboard["Stressed Expected Loss"]/dashboard["Total EAD"]*100.0,0.0)
    watchlist=None
    if history is not None:
        watchlist=analyze_credit_early_warning(history,transition_matrix,pd_increase_threshold_pp,sector_limit_pct)
    if not np.isfinite(dashboard.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Institutional credit dashboard aggregation overflowed.")
    return {"currency_dashboard":dashboard.sort_values("Currency"),
            "counterparty_concentration":concentration.sort_values(["Currency","Counterparty EAD"],ascending=[True,False]),
            "credit_stress":stress,"sector_contagion":sector,"early_warning":watchlist,
            "methodology":"Consolidates deterministic one-period rating-transition expected-loss stress, one-step sector PD spillover stress, currency-separated counterparty and sector EAD HHI, and optional latest-two-snapshot rule-based watchlist. Metrics are scenario diagnostics, not calibrated default forecasts, regulatory capital, or investment recommendations. No cross-currency aggregation, legal netting, collateral, iterative contagion or default dependence."}

def settlement_custody_page() -> None:
    st.title("Settlement & Custody Operations")
    st.caption("Trade settlement matching, failed-settlement monitoring and independent custody position reconciliation.")
    st.info("Upload internal and custodian records. This is a read-only control workflow: it does not send settlement instructions, move cash/securities or amend the portfolio ledger.")
    st.subheader("1 · Trade settlement reconciliation")
    a,b=st.columns(2)
    with a:
        internal_file=st.file_uploader("Internal trade blotter CSV",type=["csv"],key="settle_internal")
    with b:
        custodian_file=st.file_uploader("Custodian settlement status CSV",type=["csv"],key="settle_custodian")
    internal_template=pd.DataFrame(columns=TRADE_FIELDS + ["Counterparty"])
    custodian_template=pd.DataFrame(columns=CUSTODY_FIELDS)
    st.download_button("Internal trade template",internal_template.to_csv(index=False).encode(),"ulil_internal_settlement_template.csv","text/csv")
    st.download_button("Custodian status template",custodian_template.to_csv(index=False).encode(),"ulil_custodian_settlement_template.csv","text/csv")
    if internal_file and custodian_file:
        try:
            result=reconcile_settlements(pd.read_csv(internal_file),pd.read_csv(custodian_file))
            metrics=st.columns(4)
            metrics[0].metric("TOTAL TRADES",len(result))
            metrics[1].metric("MATCHED & SETTLED",int(result["Reconciliation Status"].eq("MATCHED_SETTLED").sum()))
            metrics[2].metric("PENDING / FAILED",int(result["Reconciliation Status"].eq("PENDING_OR_FAILED").sum()))
            metrics[3].metric("BREAKS / MISSING",int((~result["Reconciliation Status"].isin(["MATCHED_SETTLED","PENDING_OR_FAILED"])).sum()))
            st.dataframe(result,use_container_width=True,hide_index=True)
            st.download_button("Export settlement exceptions",result.to_csv(index=False).encode(),"ulil_settlement_reconciliation.csv","text/csv")
            st.markdown("**Settlement obligation aging**")
            aging_as_of = st.date_input("Aging as-of date", value=pd.Timestamp.today().date(), key="settle_aging_asof")
            aging = build_settlement_obligation_aging(result, aging_as_of)
            a1,a2,a3,a4 = st.columns(4)
            a1.metric("Unsettled obligations", aging["unsettled_count"])
            a2.metric("Overdue", aging["overdue_count"])
            a3.metric("Due today", aging["due_today_count"])
            a4.metric("Future due", aging["future_due_count"])
            st.caption("Amounts are grouped by currency; different currencies are never added together.")
            st.dataframe(aging["summary"],use_container_width=True,hide_index=True)
            st.dataframe(aging["obligations"],use_container_width=True,hide_index=True)
            st.download_button("Export settlement aging",aging["obligations"].to_csv(index=False).encode(),"ulil_settlement_obligation_aging.csv","text/csv")
            st.markdown("**Settlement funding & liquidity exposure**")
            liquidity = build_settlement_liquidity_exposure(pd.read_csv(internal_file), pd.read_csv(custodian_file))
            st.caption(liquidity["netting_scope"])
            st.dataframe(liquidity["currency_summary"],use_container_width=True,hide_index=True)
            st.dataframe(liquidity["exposure"],use_container_width=True,hide_index=True)
            st.download_button("Export account/date funding exposure",liquidity["exposure"].to_csv(index=False).encode(),"ulil_settlement_funding_exposure.csv","text/csv")
            st.markdown("**Counterparty exposure & settlement risk**")
            if "Counterparty" in pd.read_csv(internal_file, nrows=0).columns:
                cp = analyze_counterparty_settlement_exposure(pd.read_csv(internal_file), pd.read_csv(custodian_file))
                c1,c2=st.columns(2)
                c1.metric("Explicit counterparties",cp["counterparty_count"])
                c2.metric("Unsettled trades",cp["unsettled_trade_count"])
                st.caption(cp["netting_scope"])
                st.dataframe(cp["by_counterparty"],use_container_width=True,hide_index=True)
                st.dataframe(cp["by_settlement_date"],use_container_width=True,hide_index=True)
                st.download_button("Export counterparty exposure",cp["by_counterparty"].to_csv(index=False).encode(),"ulil_counterparty_settlement_exposure.csv","text/csv")
                st.download_button("Export counterparty settlement detail",cp["trade_detail"].to_csv(index=False).encode(),"ulil_counterparty_settlement_detail.csv","text/csv")
                st.markdown("**Counterparty credit limits & settlement stress**")
                limit_file=st.file_uploader("Counterparty credit limit CSV",type=["csv"],key="counterparty_credit_limits")
                limit_template=pd.DataFrame(columns=["Counterparty","Currency","Credit Limit"])
                st.download_button("Credit limit template",limit_template.to_csv(index=False).encode(),"ulil_counterparty_credit_limits_template.csv","text/csv")
                s1,s2,s3=st.columns(3)
                credit_shock=s1.number_input("Credit exposure stress (%)",min_value=0.0,max_value=1000.0,value=20.0,step=5.0,key="cp_credit_shock")
                funding_shock=s2.number_input("Gross funding stress (%)",min_value=0.0,max_value=1000.0,value=15.0,step=5.0,key="cp_funding_shock")
                delay_days=s3.number_input("Settlement delay (days)",min_value=0,max_value=365,value=2,step=1,key="cp_delay_days")
                if limit_file is not None:
                    stress=analyze_counterparty_credit_stress(cp["by_counterparty"],pd.read_csv(limit_file),
                        credit_stress_pct=credit_shock,funding_stress_pct=funding_shock,delay_days=delay_days)
                    q1,q2,q3=st.columns(3)
                    q1.metric("Base limit breaches",stress["base_breaches"])
                    q2.metric("Stress limit breaches",stress["stress_breaches"])
                    q3.metric("Counterparties without limits",stress["missing_limits"])
                    st.caption(stress["assumptions"])
                    st.dataframe(stress["stressed_funding_total_by_currency"],use_container_width=True,hide_index=True)
                    st.dataframe(stress["detail"],use_container_width=True,hide_index=True)
                    st.download_button("Export counterparty credit stress",stress["detail"].to_csv(index=False).encode(),"ulil_counterparty_credit_stress.csv","text/csv")
                else:
                    st.info("Upload a Counterparty × Currency credit-limit file to calculate utilization and breach alerts.")
                st.markdown("**Counterparty default risk & CVA**")
                cva_file=st.file_uploader("Counterparty PD / LGD / EAD CSV",type=["csv"],key="counterparty_cva_input")
                cva_template=pd.DataFrame(columns=["Counterparty","Currency","EAD","PD (%)","LGD (%)","Maturity (Years)","Discount Rate (%)"])
                st.download_button("Default risk / CVA template",cva_template.to_csv(index=False).encode(),"ulil_counterparty_cva_template.csv","text/csv")
                if cva_file is not None:
                    default_risk_data=pd.read_csv(cva_file)
                    cva=analyze_counterparty_cva(default_risk_data)
                    r1,r2,r3=st.columns(3)
                    r1.metric("Counterparties",cva["total_counterparties"])
                    r2.metric("Expected loss",format(cva["total_expected_loss"],",.2f"))
                    r3.metric("CVA proxy",format(cva["total_cva_proxy"],",.2f"))
                    st.caption(cva["methodology"])
                    st.dataframe(cva["currency_summary"],use_container_width=True,hide_index=True)
                    st.dataframe(cva["detail"],use_container_width=True,hide_index=True)
                    st.download_button("Export counterparty CVA",cva["detail"].to_csv(index=False).encode(),"ulil_counterparty_cva.csv","text/csv")
                    st.markdown("**Counterparty portfolio concentration & default simulation**")
                    sim_a,sim_b,sim_c=st.columns(3)
                    simulations=sim_a.number_input("Monte Carlo simulations",min_value=100,max_value=500000,value=10000,step=1000,key="cp_mc_sims")
                    seed=sim_b.number_input("Simulation seed",min_value=0,max_value=2147483647,value=42,step=1,key="cp_mc_seed")
                    confidence=sim_c.selectbox("Loss confidence level",[0.95,0.99,0.995],index=1,key="cp_mc_conf")
                    portfolio=analyze_counterparty_portfolio_risk(default_risk_data,int(simulations),int(seed),float(confidence))
                    st.caption(portfolio["methodology"])
                    p1,p2,p3,p4=st.columns(4)
                    p1.metric("Mean simulated loss",f"{portfolio['simulation']['mean_loss']:,.2f}")
                    p2.metric(f"VaR {confidence:.1%}",f"{portfolio['simulation']['var']:,.2f}")
                    p3.metric(f"ES {confidence:.1%}",f"{portfolio['simulation']['expected_shortfall']:,.2f}")
                    p4.metric("Probability any default",f"{portfolio['simulation']['probability_any_default_pct']:.2f}%")
                    st.dataframe(portfolio["concentration"],use_container_width=True,hide_index=True)
                    st.dataframe(portfolio["counterparty_detail"],use_container_width=True,hide_index=True)
                    st.download_button("Export counterparty concentration",portfolio["concentration"].to_csv(index=False).encode(),"ulil_counterparty_concentration.csv","text/csv")
                    st.download_button("Export simulated portfolio losses",portfolio["loss_distribution"].to_csv(index=False).encode(),"ulil_counterparty_default_simulation.csv","text/csv")
                    st.markdown("**Correlated default dependence & recovery stress (Gaussian Copula)**")
                    cop_a,cop_b,cop_c,cop_d=st.columns(4)
                    copula_rho=cop_a.slider("Asset default correlation",min_value=0.0,max_value=0.95,value=0.20,step=0.05,key="cp_copula_rho")
                    copula_lgd_addon=cop_b.slider("LGD stress add-on (pp)",min_value=0.0,max_value=100.0,value=0.0,step=5.0,key="cp_copula_lgd")
                    copula_stress_z=cop_c.slider("Systemic stress Z",min_value=-5.0,max_value=0.0,value=-2.0,step=0.25,key="cp_copula_z")
                    copula_sims=cop_d.number_input("Copula simulations",min_value=100,max_value=500000,value=20000,step=1000,key="cp_copula_sims")
                    copula=analyze_correlated_default_risk(default_risk_data,int(copula_sims),int(seed),float(confidence),float(copula_rho),float(copula_lgd_addon),float(copula_stress_z))
                    st.caption(copula["methodology"])
                    st.dataframe(copula["summary"],use_container_width=True,hide_index=True)
                    st.download_button("Export correlated credit risk summary",copula["summary"].to_csv(index=False).encode(),"ulil_correlated_credit_risk.csv","text/csv")
                    st.download_button("Export correlated loss scenarios",copula["loss_distribution"].to_csv(index=False).encode(),"ulil_correlated_credit_loss_scenarios.csv","text/csv")
                    st.markdown("**Credit rating migration & transition analysis**")
                    migration_file=st.file_uploader("Observed rating transitions CSV",type=["csv"],key="cp_rating_transitions")
                    migration_template=pd.DataFrame(columns=["From Rating","To Rating","Count"])
                    st.download_button("Rating transition template",migration_template.to_csv(index=False).encode(),"ulil_rating_transition_template.csv","text/csv")
                    migration_portfolio_file=st.file_uploader("Optional rated counterparty portfolio CSV",type=["csv"],key="cp_rating_portfolio")
                    migration_portfolio_template=pd.DataFrame(columns=["Counterparty","Currency","Current Rating","EAD","LGD (%)"])
                    st.download_button("Rated portfolio template",migration_portfolio_template.to_csv(index=False).encode(),"ulil_rated_counterparty_portfolio_template.csv","text/csv")
                    if migration_file is not None:
                        migration_portfolio=pd.read_csv(migration_portfolio_file) if migration_portfolio_file is not None else None
                        migration=analyze_credit_rating_migration(pd.read_csv(migration_file),migration_portfolio)
                        st.caption(migration["methodology"])
                        st.markdown("Observed transition probability matrix")
                        st.dataframe(migration["transition_matrix"].style.format("{:.2%}"),use_container_width=True)
                        st.dataframe(migration["rating_metrics"],use_container_width=True,hide_index=True)
                        if not migration["portfolio_summary"].empty:
                            st.dataframe(migration["portfolio_summary"],use_container_width=True,hide_index=True)
                            st.download_button("Export rating migration portfolio",migration["portfolio_detail"].to_csv(index=False).encode(),"ulil_rating_migration_portfolio.csv","text/csv")
                            st.markdown("**Credit portfolio stress & economic capital proxy**")
                            stress_a,stress_b=st.columns(2)
                            default_stress=stress_a.slider("Default transition stress multiplier",min_value=1.0,max_value=20.0,value=2.0,step=0.5,key="cp_rating_stress")
                            lgd_stress=stress_b.slider("Stressed LGD add-on (pp)",min_value=0.0,max_value=100.0,value=0.0,step=5.0,key="cp_rating_lgd_stress")
                            stress_result=analyze_credit_portfolio_stress(migration_portfolio,migration["transition_matrix"],float(default_stress),float(lgd_stress),float(confidence))
                            st.dataframe(stress_result["summary"],use_container_width=True,hide_index=True)
                            st.caption(stress_result["methodology"])
                            st.download_button("Export credit portfolio stress",stress_result["detail"].to_csv(index=False).encode(),"ulil_credit_portfolio_stress.csv","text/csv")
                        st.markdown("**Sector concentration & contagion stress**")
                        sector_file=st.file_uploader("Sector-tagged credit portfolio CSV",type=["csv"],key="cp_sector_portfolio")
                        sector_template=pd.DataFrame(columns=["Counterparty","Currency","Sector","Current Rating","EAD","LGD (%)"])
                        st.download_button("Sector portfolio template",sector_template.to_csv(index=False).encode(),"ulil_sector_credit_portfolio_template.csv","text/csv")
                        spillover_file=st.file_uploader("Sector contagion links CSV (optional)",type=["csv"],key="cp_sector_spillovers")
                        spillover_template=pd.DataFrame(columns=["Source Sector","Affected Sector","PD Uplift (pp)"])
                        st.download_button("Sector contagion template",spillover_template.to_csv(index=False).encode(),"ulil_sector_contagion_template.csv","text/csv")
                        if sector_file is not None:
                            sector_portfolio=pd.read_csv(sector_file)
                            spillover_data=pd.read_csv(spillover_file) if spillover_file is not None else None
                            sector_result=analyze_sector_credit_contagion(sector_portfolio,migration["transition_matrix"],sector_shock_pp=5.0,spillovers=spillover_data)
                            st.markdown("Sector credit loss & concentration")
                            st.dataframe(sector_result["sector_summary"],use_container_width=True,hide_index=True)
                            st.dataframe(sector_result["concentration"],use_container_width=True,hide_index=True)
                            st.caption(sector_result["methodology"])
                            st.download_button("Export sector credit stress",sector_result["detail"].to_csv(index=False).encode(),"ulil_sector_credit_stress.csv","text/csv")
                            dashboard=analyze_institutional_credit_dashboard(sector_portfolio,migration["transition_matrix"],spillover_data,sector_shock_pp=5.0,default_stress_multiplier=float(default_stress),lgd_addon_pct=float(lgd_stress))
                            st.markdown("### Institutional Credit Risk Dashboard")
                            st.dataframe(dashboard["currency_dashboard"],use_container_width=True,hide_index=True)
                            st.markdown("Counterparty EAD concentration")
                            st.dataframe(dashboard["counterparty_concentration"],use_container_width=True,hide_index=True)
                            st.caption(dashboard["methodology"])
                            st.download_button("Export institutional credit dashboard",dashboard["currency_dashboard"].to_csv(index=False).encode(),"ulil_institutional_credit_dashboard.csv","text/csv")
                            st.download_button("Export counterparty concentration",dashboard["counterparty_concentration"].to_csv(index=False).encode(),"ulil_counterparty_credit_concentration.csv","text/csv")
                        st.markdown("**Credit early warning & sector exposure limits**")
                        history_file=st.file_uploader("Credit portfolio snapshots CSV (minimum two dates)",type=["csv"],key="cp_early_warning_history")
                        history_template=pd.DataFrame(columns=["Snapshot Date","Counterparty","Currency","Sector","Rating","EAD"])
                        st.download_button("Credit snapshot history template",history_template.to_csv(index=False).encode(),"ulil_credit_early_warning_template.csv","text/csv")
                        warn_a,warn_b=st.columns(2)
                        pd_trigger=warn_a.number_input("PD increase alert threshold (pp)",min_value=0.0,max_value=100.0,value=1.0,step=0.25,key="cp_ew_pd_trigger")
                        sector_limit=warn_b.number_input("Sector EAD limit (%)",min_value=0.0,max_value=100.0,value=30.0,step=1.0,key="cp_ew_sector_limit")
                        if history_file is not None:
                            ew=analyze_credit_early_warning(pd.read_csv(history_file),migration["transition_matrix"],float(pd_trigger),float(sector_limit))
                            st.caption("Compared snapshots: "+ " → ".join(ew["snapshot_dates"]))
                            st.metric("Counterparty review alerts",len(ew["watchlist"]))
                            st.dataframe(ew["watchlist"],use_container_width=True,hide_index=True)
                            st.markdown("Sector exposure limit monitoring")
                            st.dataframe(ew["sector_limits"],use_container_width=True,hide_index=True)
                            st.caption(ew["methodology"])
                            st.download_button("Export credit early warning watchlist",ew["watchlist"].to_csv(index=False).encode(),"ulil_credit_early_warning_watchlist.csv","text/csv")
                            st.download_button("Export sector limit monitoring",ew["sector_limits"].to_csv(index=False).encode(),"ulil_credit_sector_limits.csv","text/csv")
                        st.download_button("Export rating transition matrix",migration["transition_matrix"].to_csv().encode(),"ulil_rating_transition_matrix.csv","text/csv")
                    st.markdown("**Historical wrong-way risk diagnostic**")
                    wwr_file=st.file_uploader("Exposure and market-factor history CSV",type=["csv"],key="counterparty_wwr_history")
                    wwr_template=pd.DataFrame(columns=["Date","Counterparty","Currency","Exposure","Market Factor","Factor Return"])
                    st.download_button("Wrong-way risk history template",wwr_template.to_csv(index=False).encode(),"ulil_wrong_way_risk_template.csv","text/csv")
                    if wwr_file is not None:
                        wwr=analyze_wrong_way_risk(pd.read_csv(wwr_file))
                        st.metric("Potential wrong-way flags",wwr["potential_wrong_way_count"])
                        st.caption(wwr["methodology"])
                        st.dataframe(wwr["detail"],use_container_width=True,hide_index=True)
                        st.download_button("Export wrong-way diagnostics",wwr["detail"].to_csv(index=False).encode(),"ulil_wrong_way_risk.csv","text/csv")
            else:
                st.warning("Counterparty analytics require an explicit Counterparty column in the internal trade blotter. Account names are not used as substitutes.")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
    st.divider()
    st.subheader("2 · Custody position reconciliation")
    c,d=st.columns(2)
    with c:
        ledger_file=st.file_uploader("Internal positions CSV",type=["csv"],key="custody_internal")
    with d:
        statement_file=st.file_uploader("Custodian holdings statement CSV",type=["csv"],key="custody_statement")
    position_template=pd.DataFrame(columns=POSITION_FIELDS)
    st.download_button("Custody positions template",position_template.to_csv(index=False).encode(),"ulil_custody_positions_template.csv","text/csv")
    if ledger_file and statement_file:
        try:
            positions=reconcile_custody_positions(pd.read_csv(ledger_file),pd.read_csv(statement_file))
            st.dataframe(positions,use_container_width=True,hide_index=True)
            st.download_button("Export custody reconciliation",positions.to_csv(index=False).encode(),"ulil_custody_reconciliation.csv","text/csv")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
    st.caption("Settlement calendars, market cut-offs, local holidays, CSD/CCP connectivity, corporate-action entitlement and actual cash/securities movement are outside this module. Confirm contractual settlement date and custodian status with authoritative sources.")


    st.divider()
    st.header("3 · Settlement liquidity exposure")
    st.caption("Projects net settlement cash by contractual date and currency from the internal blotter; matched custodian status remains an exception control.")
    if internal_file and custodian_file:
        try:
            liquidity=build_settlement_liquidity_exposure(pd.read_csv(internal_file),pd.read_csv(custodian_file))
            x,y,z=st.columns(3)
            x.metric("Buy-side funding",f"{liquidity['total_buy_funding']:,.2f}")
            y.metric("Sell-side receipts",f"{liquidity['total_sell_receipts']:,.2f}")
            z.metric("Unmatched / not settled",liquidity["failed_or_unmatched"])
            st.dataframe(liquidity["exposure"],use_container_width=True,hide_index=True)
            st.download_button("Export settlement liquidity",liquidity["exposure"].to_csv(index=False).encode(),"ulil_settlement_liquidity.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("4 · Securities lending & borrowing")
    st.caption("Loan-book and lendable inventory analytics. Fee and collateral inputs are supplied assumptions; no agent-lender or triparty connectivity.")
    lend_positions=pd.DataFrame([
        {"Account":"FUND-A","Symbol":"BBCA","Currency":"IDR","Custody Quantity":100000,"Lendable %":70},
        {"Account":"FUND-A","Symbol":"TLKM","Currency":"IDR","Custody Quantity":80000,"Lendable %":60},
    ])
    loan_book=pd.DataFrame([
        {"Loan Ref":"SL-001","Account":"FUND-A","Symbol":"BBCA","Currency":"IDR","Quantity":40000,"Loan Market Value":400000000,"Direction":"LEND","Fee Rate %":2.5,"Start Date":"2026-12-01","Due Date":"2026-12-15","Collateral Value":420000000,"Collateral Haircut %":5},
        {"Loan Ref":"SB-001","Account":"FUND-A","Symbol":"TLKM","Currency":"IDR","Quantity":10000,"Loan Market Value":100000000,"Direction":"BORROW","Fee Rate %":3.0,"Start Date":"2026-12-05","Due Date":"2026-12-20","Collateral Value":110000000,"Collateral Haircut %":5},
    ])
    lend_in=st.data_editor(lend_positions,num_rows="dynamic",use_container_width=True,key="ulil_lend_positions")
    loans_in=st.data_editor(loan_book,num_rows="dynamic",use_container_width=True,key="ulil_lending_book")
    if st.button("ANALYZE SECURITIES LENDING",key="run_ulil_lending"):
        try:
            lending=calculate_securities_lending(lend_in,loans_in)
            a,b,c,d=st.columns(4)
            a.metric("On loan",f"{lending['total_on_loan']:,.2f}")
            b.metric("Borrowed",f"{lending['total_borrowed']:,.2f}")
            c.metric("Annualized lending fees",f"{lending['annualized_lending_fee']:,.2f}")
            d.metric("Collateral shortfall",f"{lending['collateral_shortfall']:,.2f}")
            st.dataframe(lending["positions"],use_container_width=True,hide_index=True)
            st.dataframe(lending["loans"],use_container_width=True,hide_index=True)
            st.download_button("Export securities lending",lending["loans"].to_csv(index=False).encode(),"ulil_securities_lending.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("5 · Repo & reverse-repo financing")
    repo_template=pd.DataFrame([
        {"Repo Ref":"REPO-001","Counterparty":"BANK-A","Currency":"IDR","Direction":"REPO","Start Date":"2026-12-12","Maturity Date":"2026-12-19","Cash Principal":1000000000,"Collateral Market Value":1100000000,"Haircut %":5,"Annual Repo Rate %":6.5},
        {"Repo Ref":"RRP-001","Counterparty":"BANK-B","Currency":"USD","Direction":"REVERSE REPO","Start Date":"2026-12-12","Maturity Date":"2027-01-12","Cash Principal":500000,"Collateral Market Value":550000,"Haircut %":8,"Annual Repo Rate %":5.2},
    ])
    repo_in=st.data_editor(repo_template,num_rows="dynamic",use_container_width=True,key="ulil_repo_schedule")
    if st.button("ANALYZE REPO FINANCING",key="run_ulil_repo"):
        try:
            repo=analyze_repo_financing(repo_in)
            a,b,c=st.columns(3)
            a.metric("Cash principal",f"{repo['total_cash_principal']:,.2f}")
            b.metric("Financing cost",f"{repo['total_financing_cost']:,.2f}")
            c.metric("Collateral deficit",f"{repo['collateral_deficit']:,.2f}")
            st.dataframe(repo["summary"],use_container_width=True,hide_index=True)
            st.dataframe(repo["trades"],use_container_width=True,hide_index=True)
            st.download_button("Export repo financing",repo["trades"].to_csv(index=False).encode(),"ulil_repo_financing.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))


    st.divider()
    st.header("6 · Prime brokerage financing & margin")
    st.caption("Account-level gross/net exposure, debit financing, short rebate and indicative margin headroom. This is a planning proxy, not a broker statement or contractual margin calculation.")
    prime_template=pd.DataFrame([
        {"Account":"PB-FUND-A","Currency":"USD","Gross Long Market Value":5000000,"Gross Short Market Value":1500000,"Debit Balance":1000000,"Credit Balance":250000,"Financing Rate %":7.0,"Short Rebate %":1.0,"Initial Margin %":50,"Maintenance Margin %":30},
        {"Account":"PB-FUND-B","Currency":"IDR","Gross Long Market Value":20000000000,"Gross Short Market Value":3000000000,"Debit Balance":4000000000,"Credit Balance":500000000,"Financing Rate %":9.0,"Short Rebate %":2.0,"Initial Margin %":45,"Maintenance Margin %":30},
    ])
    prime_in=st.data_editor(prime_template,num_rows="dynamic",use_container_width=True,key="ulil_prime_brokerage")
    if st.button("ANALYZE PRIME BROKERAGE",key="run_ulil_prime"):
        try:
            pb=analyze_prime_brokerage(prime_in)
            a,b,c,d=st.columns(4)
            a.metric("Gross exposure",f"{pb['gross_exposure']:,.2f}")
            b.metric("Net exposure",f"{pb['net_exposure']:,.2f}")
            c.metric("Annual net financing cost",f"{pb['annual_net_financing_cost']:,.2f}")
            d.metric("Negative margin headroom",pb["negative_headroom_accounts"])
            st.dataframe(pb["accounts"],use_container_width=True,hide_index=True)
            st.download_button("Export prime brokerage analysis",pb["accounts"].to_csv(index=False).encode(),"ulil_prime_brokerage.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))


    st.divider()
    st.header("7 · Settlement fails & penalty aging")
    st.caption("Ageing, exposure and indicative fail penalties based on a user-entered annual rate.")
    fail_template=pd.DataFrame([{"Fail Ref":"FAIL-001","Trade Ref":"T-001","Account":"FUND-A","Currency":"USD","Fail Date":"2026-12-05","Expected Settle Date":"2026-12-15","Open Quantity":1000,"Reference Price":25,"Fail Reason":"SECURITIES_NOT_DELIVERED","Status":"OPEN"}])
    fail_in=st.data_editor(fail_template,num_rows="dynamic",use_container_width=True,key="ulil_fails")
    fail_rate=st.number_input("Indicative annual fail penalty (%)",min_value=0.0,value=0.0,step=0.1,key="ulil_fail_rate")
    if st.button("ANALYZE SETTLEMENT FAILS",key="run_ulil_fails"):
        try:
            fr=analyze_settlement_fails(fail_in,fail_rate)
            a,b,c=st.columns(3)
            a.metric("Fail market value",f"{fr['total_fail_market_value']:,.2f}")
            b.metric("Indicative penalty",f"{fr['estimated_penalty']:,.2f}")
            c.metric("Escalations",fr["escalations"])
            st.dataframe(fr["fails"],use_container_width=True,hide_index=True)
            st.download_button("Export fail aging",fr["fails"].to_csv(index=False).encode(),"ulil_settlement_fails.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("8 · CCP clearing member margin stress")
    ccp_template=pd.DataFrame([{"Clearing Member":"CM-001","Currency":"USD","Net Exposure":2500000,"Initial Margin Posted":300000,"Eligible Collateral":100000,"Haircut %":5,"Default Fund Contribution":50000}])
    ccp_in=st.data_editor(ccp_template,num_rows="dynamic",use_container_width=True,key="ulil_ccp")
    x,y=st.columns(2)
    with x: ccp_shock=st.number_input("Exposure stress shock (%)",min_value=0.0,value=10.0,step=1.0,key="ulil_ccp_shock")
    with y: ccp_addon=st.number_input("Concentration add-on (%)",min_value=0.0,value=2.0,step=0.5,key="ulil_ccp_addon")
    if st.button("RUN CCP MARGIN STRESS",key="run_ulil_ccp"):
        try:
            cr=analyze_ccp_margin(ccp_in,ccp_addon,ccp_shock)
            a,b,c=st.columns(3)
            a.metric("Margin shortfall",f"{cr['total_margin_shortfall']:,.2f}")
            b.metric("Members in shortfall",cr["members_in_shortfall"])
            c.metric("Stress requirement",f"{cr['members']['Indicative Margin Requirement'].sum():,.2f}")
            st.dataframe(cr["members"],use_container_width=True,hide_index=True)
            st.download_button("Export CCP stress",cr["members"].to_csv(index=False).encode(),"ulil_ccp_margin_stress.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("9 · Stock borrow availability & locate")
    inv=pd.DataFrame([{"Lender":"LENDER-A","Symbol":"BBCA","Currency":"IDR","Available Quantity":50000,"Borrow Fee %":1.5,"Recallable":"YES"},{"Lender":"LENDER-B","Symbol":"BBCA","Currency":"IDR","Available Quantity":30000,"Borrow Fee %":2.0,"Recallable":"YES"}])
    req=pd.DataFrame([{"Locate Ref":"LOC-001","Account":"FUND-A","Symbol":"BBCA","Currency":"IDR","Requested Quantity":60000,"Max Fee %":2.5}])
    inv_in=st.data_editor(inv,num_rows="dynamic",use_container_width=True,key="ulil_borrow_inventory")
    req_in=st.data_editor(req,num_rows="dynamic",use_container_width=True,key="ulil_borrow_requests")
    if st.button("ALLOCATE STOCK BORROW LOCATES",key="run_ulil_locates"):
        try:
            lr=evaluate_stock_borrow_locates(inv_in,req_in)
            st.dataframe(lr,use_container_width=True,hide_index=True)
            st.download_button("Export borrow locates",lr.to_csv(index=False).encode(),"ulil_stock_borrow_locates.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("10 · Corporate action custody reconciliation")
    ca_fields=["Event ID","Account","Symbol","Currency","Event Type","Entitled Quantity","Cash Entitlement","Status"]
    ca_i=st.file_uploader("Internal corporate-action entitlement CSV",type=["csv"],key="ulil_ca_internal")
    ca_c=st.file_uploader("Custodian corporate-action statement CSV",type=["csv"],key="ulil_ca_custodian")
    st.download_button("Corporate action template",pd.DataFrame(columns=ca_fields).to_csv(index=False).encode(),"ulil_corporate_action_custody_template.csv","text/csv")
    if ca_i and ca_c:
        try:
            ca_result=reconcile_corporate_action_custody(pd.read_csv(ca_i),pd.read_csv(ca_c))
            st.dataframe(ca_result,use_container_width=True,hide_index=True)
            st.download_button("Export corporate action breaks",ca_result.to_csv(index=False).encode(),"ulil_corporate_action_custody_breaks.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))


    st.divider()
    st.header("11 · Triparty collateral allocation")
    tri=pd.DataFrame([{"Account":"FUND-A","Currency":"USD","Asset ID":"UST-01","Market Value":600000,"Haircut %":2,"Eligible":"YES","Liquidity Rank":1},{"Account":"FUND-A","Currency":"USD","Asset ID":"CORP-01","Market Value":500000,"Haircut %":8,"Eligible":"YES","Liquidity Rank":2}])
    tri_in=st.data_editor(tri,num_rows="dynamic",use_container_width=True,key="ulil_triparty_assets")
    tri_req=st.number_input("Required collateral credit",min_value=0.0,value=750000.0,key="ulil_triparty_req")
    if st.button("ALLOCATE TRIPARTY COLLATERAL",key="run_ulil_triparty"):
        try:
            x=allocate_triparty_collateral(tri_in,tri_req); st.metric("Uncovered requirement",f"{x['shortfall']:,.2f}"); st.dataframe(x["allocation"],use_container_width=True)
            st.download_button("Export triparty allocation",x["allocation"].to_csv(index=False).encode(),"ulil_triparty_allocation.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("12 · Margin call dispute workflow")
    md=pd.DataFrame([{"Call ID":"MC-001","Counterparty":"BANK-A","Currency":"USD","Call Amount":250000,"Disputed Amount":50000,"Status":"DISPUTED","Reason":"VALUATION_DIFFERENCE","Resolution Amount":0}])
    md_in=st.data_editor(md,num_rows="dynamic",use_container_width=True,key="ulil_margin_disputes")
    if st.button("PROCESS MARGIN DISPUTES",key="run_ulil_margin_disputes"):
        try:
            x=process_margin_call_disputes(md_in); st.dataframe(x,use_container_width=True)
            st.download_button("Export dispute register",x.to_csv(index=False).encode(),"ulil_margin_disputes.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("13 · Settlement netting")
    net=pd.DataFrame([{"Settlement ID":"S-001","Counterparty":"BANK-A","Currency":"USD","Settle Date":"2026-12-15","Direction":"PAY","Amount":150000},{"Settlement ID":"S-002","Counterparty":"BANK-A","Currency":"USD","Settle Date":"2026-12-15","Direction":"RECEIVE","Amount":110000}])
    net_in=st.data_editor(net,num_rows="dynamic",use_container_width=True,key="ulil_netting")
    if st.button("CALCULATE SETTLEMENT NETTING",key="run_ulil_netting"):
        try:
            x=calculate_settlement_netting(net_in); a,b,c=st.columns(3); a.metric("Gross",f"{x['gross_amount']:,.2f}"); b.metric("Net funding",f"{x['net_funding']:,.2f}"); c.metric("Netting benefit",f"{x['netting_benefit']:,.2f}")
            st.dataframe(x["netting"],use_container_width=True)
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("14 · Custody cash reconciliation")
    cashcols=["Account","Custodian","Currency","Value Date","Opening Balance","Receipts","Payments","Closing Balance"]
    ci=st.file_uploader("Internal cash ledger CSV",type=["csv"],key="ulil_cash_i"); cc=st.file_uploader("Custodian cash statement CSV",type=["csv"],key="ulil_cash_c")
    st.download_button("Cash reconciliation template",pd.DataFrame(columns=cashcols).to_csv(index=False).encode(),"ulil_cash_template.csv","text/csv")
    if ci and cc:
        try:
            x=reconcile_custody_cash(pd.read_csv(ci),pd.read_csv(cc)); st.dataframe(x,use_container_width=True)
            st.download_button("Export cash breaks",x.to_csv(index=False).encode(),"ulil_custody_cash_breaks.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))

    st.divider()
    st.header("15 · Settlement fails risk triage")
    st.caption("Rules-based operational priority, not a statistically calibrated probability.")
    if fail_in is not None and not fail_in.empty:
        try:
            x=predict_settlement_fail_risk(fail_in); st.dataframe(x,use_container_width=True)
            st.download_button("Export fail-risk triage",x.to_csv(index=False).encode(),"ulil_fail_risk.csv","text/csv")
        except (ValueError,TypeError) as exc: st.error(str(exc))


def allocate_triparty_collateral(assets: pd.DataFrame, required_credit: float) -> dict:
    cols=["Account","Currency","Asset ID","Market Value","Haircut %","Eligible","Liquidity Rank"]
    if not isinstance(assets,pd.DataFrame) or not set(cols).issubset(assets.columns) or assets.empty:
        raise ValueError("Triparty assets require: "+", ".join(cols))
    if not np.isfinite(float(required_credit)) or required_credit<0: raise ValueError("Required credit must be finite and non-negative.")
    d=assets[cols].copy()
    for c in ["Account","Currency","Asset ID","Eligible"]: d[c]=d[c].astype(str).str.strip().str.upper()
    for c in ["Market Value","Haircut %","Liquidity Rank"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    n=["Market Value","Haircut %","Liquidity Rank"]
    if d[n].isna().any().any() or not np.isfinite(d[n].to_numpy(dtype=float)).all(): raise ValueError("Triparty numeric inputs must be finite.")
    if (d["Market Value"]<0).any() or ((d["Haircut %"]<0)|(d["Haircut %"]>=100)).any() or (d["Liquidity Rank"]<0).any(): raise ValueError("Invalid collateral value, haircut or rank.")
    if not d["Eligible"].isin(["YES","NO"]).all() or d["Asset ID"].duplicated().any(): raise ValueError("Eligible must be YES/NO and Asset ID unique.")
    d["Eligible Credit"]=np.where(d["Eligible"].eq("YES"),d["Market Value"]*(1-d["Haircut %"]/100),0.0)
    d=d.sort_values(["Eligible","Liquidity Rank","Haircut %"],ascending=[False,True,True]).reset_index(drop=True)
    remaining=float(required_credit); alloc=[]
    for _,r in d.iterrows():
        used=min(float(r["Eligible Credit"]),remaining) if r["Eligible"]=="YES" else 0.0
        alloc.append(used); remaining=max(0.0,remaining-used)
    d["Allocated Credit"]=alloc; d["Unallocated Eligible Credit"]=d["Eligible Credit"]-d["Allocated Credit"]
    total=float(d["Allocated Credit"].sum())
    return {"allocation":d,"allocated_credit":total,"shortfall":max(0.0,float(required_credit)-total)}


def process_margin_call_disputes(calls: pd.DataFrame) -> pd.DataFrame:
    cols=["Call ID","Counterparty","Currency","Call Amount","Disputed Amount","Status","Reason","Resolution Amount"]
    if not isinstance(calls,pd.DataFrame) or not set(cols).issubset(calls.columns) or calls.empty: raise ValueError("Margin dispute register requires: "+", ".join(cols))
    d=calls[cols].copy()
    for c in ["Call ID","Counterparty","Currency","Status","Reason"]: d[c]=d[c].astype(str).str.strip().str.upper()
    if d["Call ID"].eq("").any() or d["Call ID"].duplicated().any(): raise ValueError("Call ID must be nonblank and unique.")
    n=["Call Amount","Disputed Amount","Resolution Amount"]
    for c in n: d[c]=pd.to_numeric(d[c],errors="coerce")
    if d[n].isna().any().any() or not np.isfinite(d[n].to_numpy(dtype=float)).all() or (d[n]<0).any().any(): raise ValueError("Margin amounts must be finite and non-negative.")
    if (d["Disputed Amount"]>d["Call Amount"]).any() or (d["Resolution Amount"]>d["Disputed Amount"]).any(): raise ValueError("Dispute/resolution amount exceeds allowed amount.")
    if not d["Status"].isin(["OPEN","DISPUTED","RESOLVED","REJECTED"]).all(): raise ValueError("Invalid dispute status.")
    d["Outstanding Dispute"]=d["Disputed Amount"]-d["Resolution Amount"]
    d["Undisputed Payable"]=d["Call Amount"]-d["Disputed Amount"]
    d["Workflow Status"]=np.select([d["Status"].eq("REJECTED"),d["Outstanding Dispute"].eq(0),d["Disputed Amount"].gt(0)],["REJECTED","RESOLVED","UNDER_DISPUTE"],default="OPEN")
    return d


def calculate_settlement_netting(settlements: pd.DataFrame) -> dict:
    cols=["Settlement ID","Counterparty","Currency","Settle Date","Direction","Amount"]
    if not isinstance(settlements,pd.DataFrame) or not set(cols).issubset(settlements.columns) or settlements.empty: raise ValueError("Settlement netting requires: "+", ".join(cols))
    d=settlements[cols].copy()
    for c in ["Settlement ID","Counterparty","Currency","Direction"]: d[c]=d[c].astype(str).str.strip().str.upper()
    if d["Settlement ID"].eq("").any() or d["Settlement ID"].duplicated().any(): raise ValueError("Settlement IDs must be nonblank and unique.")
    d["Settle Date"]=pd.to_datetime(d["Settle Date"],errors="coerce").dt.normalize(); d["Amount"]=pd.to_numeric(d["Amount"],errors="coerce")
    if d[["Settle Date","Amount"]].isna().any().any() or not np.isfinite(d["Amount"].to_numpy(dtype=float)).all() or (d["Amount"]<0).any(): raise ValueError("Invalid settlement date or amount.")
    if not d["Direction"].isin(["PAY","RECEIVE"]).all(): raise ValueError("Direction must be PAY or RECEIVE.")
    d["Signed Amount"]=np.where(d["Direction"].eq("PAY"),d["Amount"],-d["Amount"])
    d["Pay"]=np.where(d["Direction"].eq("PAY"),d["Amount"],0.0); d["Receive"]=np.where(d["Direction"].eq("RECEIVE"),d["Amount"],0.0)
    g=d.groupby(["Counterparty","Currency","Settle Date"],as_index=False).agg(**{"Gross Pay":("Pay","sum"),"Gross Receive":("Receive","sum"),"Net Payable":("Signed Amount","sum"),"Instruction Count":("Settlement ID","count")})
    g["Net Funding"]=g["Net Payable"].abs()
    gross=float(d["Amount"].sum()); net=float(g["Net Funding"].sum())
    return {"instructions":d,"netting":g,"gross_amount":gross,"net_funding":net,"netting_benefit":max(0.0,gross-net)}


def reconcile_custody_cash(internal: pd.DataFrame, statement: pd.DataFrame, amount_tolerance: float=1.0) -> pd.DataFrame:
    cols=["Account","Custodian","Currency","Value Date","Opening Balance","Receipts","Payments","Closing Balance"]
    if amount_tolerance<0: raise ValueError("Tolerance cannot be negative.")
    def prep(frame,label):
        if not isinstance(frame,pd.DataFrame) or not set(cols).issubset(frame.columns): raise ValueError(label+" requires: "+", ".join(cols))
        d=frame[cols].copy()
        for c in ["Account","Custodian","Currency"]: d[c]=d[c].astype(str).str.strip().str.upper()
        d["Value Date"]=pd.to_datetime(d["Value Date"],errors="coerce").dt.normalize()
        n=cols[4:]
        for c in n: d[c]=pd.to_numeric(d[c],errors="coerce")
        if d[["Value Date"]+n].isna().any().any() or not np.isfinite(d[n].to_numpy(dtype=float)).all(): raise ValueError(label+" has invalid/non-finite values.")
        if d.duplicated(cols[:4]).any() or (d[["Receipts","Payments"]]<0).any().any(): raise ValueError(label+" has duplicate keys or negative receipts/payments.")
        d["Calculated Closing"]=d["Opening Balance"]+d["Receipts"]-d["Payments"]
        d["Ledger Integrity Difference"]=d["Calculated Closing"]-d["Closing Balance"]
        return d
    a=prep(internal,"Internal cash ledger"); b=prep(statement,"Custodian statement"); keys=cols[:4]
    m=a.merge(b,on=keys,how="outer",suffixes=("_Internal","_Custodian"),indicator=True); rows=[]
    for _,r in m.iterrows():
        if r["_merge"]=="left_only": status,reason="MISSING_AT_CUSTODIAN","Internal cash record missing at custodian."
        elif r["_merge"]=="right_only": status,reason="UNRECOGNIZED_CUSTODIAN_CASH","Custodian cash record missing internally."
        else:
            breaks=[c for c in cols[4:] if abs(float(r[c+"_Internal"])-float(r[c+"_Custodian"]))>amount_tolerance]
            if abs(float(r["Ledger Integrity Difference_Internal"]))>amount_tolerance: breaks.append("Internal closing arithmetic")
            if abs(float(r["Ledger Integrity Difference_Custodian"]))>amount_tolerance: breaks.append("Custodian closing arithmetic")
            status="BREAK" if breaks else "MATCHED"; reason="Mismatch: "+", ".join(breaks) if breaks else "Cash balances and movements matched."
        rows.append({"Account":r["Account"],"Custodian":r["Custodian"],"Currency":r["Currency"],"Value Date":r["Value Date"],"Reconciliation Status":status,"Exception":reason,"Internal Closing":r.get("Closing Balance_Internal"),"Custodian Closing":r.get("Closing Balance_Custodian")})
    return pd.DataFrame(rows)


def predict_settlement_fail_risk(fails: pd.DataFrame) -> pd.DataFrame:
    cols=["Fail Ref","Trade Ref","Account","Currency","Fail Date","Expected Settle Date","Open Quantity","Reference Price","Fail Reason","Status"]
    if not isinstance(fails,pd.DataFrame) or not set(cols).issubset(fails.columns) or fails.empty: raise ValueError("Fail triage requires: "+", ".join(cols))
    d=fails[cols].copy()
    for c in ["Fail Ref","Trade Ref","Account","Currency","Fail Reason","Status"]: d[c]=d[c].astype(str).str.strip().str.upper()
    d["Fail Date"]=pd.to_datetime(d["Fail Date"],errors="coerce"); d["Expected Settle Date"]=pd.to_datetime(d["Expected Settle Date"],errors="coerce")
    for c in ["Open Quantity","Reference Price"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    n=["Open Quantity","Reference Price"]
    if d[["Fail Date","Expected Settle Date"]].isna().any().any() or d[n].isna().any().any() or not np.isfinite(d[n].to_numpy(dtype=float)).all() or (d[n]<0).any().any(): raise ValueError("Invalid fail dates or numeric values.")
    today=pd.Timestamp.today().normalize(); d["Fail Age Days"]=(today-d["Fail Date"].dt.normalize()).dt.days.clip(lower=0); d["Open Market Value"]=d["Open Quantity"]*d["Reference Price"]
    score=np.minimum(d["Fail Age Days"],10)*5
    score+=np.where(d["Fail Reason"].str.contains("CASH|FUND|PAYMENT",regex=True),20,0)
    score+=np.where(d["Fail Reason"].str.contains("SECURITIES|DELIVERY|STOCK",regex=True),15,0)
    score+=np.where(d["Status"].isin(["OPEN","PARTIAL","PENDING"]),15,0)
    score+=np.where(d["Expected Settle Date"].dt.normalize()<today,10,0)
    d["Rule-Based Risk Score"]=np.minimum(score,100).astype(int); d["Risk Tier"]=np.select([d["Rule-Based Risk Score"]>=70,d["Rule-Based Risk Score"]>=40],["HIGH","MEDIUM"],default="LOW")
    d["Triage Note"]="Transparent operational priority score; not a calibrated failure probability."
    return d.sort_values(["Rule-Based Risk Score","Open Market Value"],ascending=False).reset_index(drop=True)
