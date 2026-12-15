from __future__ import annotations

import numpy as np
import pandas as pd

LOAN_FIELDS = ["Loan ID", "Borrower Entity", "Lender Entity", "Currency", "As Of Date", "Outstanding Principal", "Current Annual Rate", "Remaining Months", "Discount Annual Rate", "Prepayment Penalty"]
OFFER_FIELDS = ["Offer ID", "Loan ID", "New Lender", "New Annual Rate", "New Term Months", "Upfront Fee", "Other Closing Costs"]


def _require(frame: pd.DataFrame, fields: list[str], label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label} data is required.")
    if frame.columns.duplicated().any():
        raise ValueError(f"{label} contains duplicate columns.")
    missing = [x for x in fields if x not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {', '.join(missing)}")
    out = frame[fields].copy()
    for col in fields:
        if out[col].isna().any() or out[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"{label}: {col} cannot be blank.")
    return out


def _payment(principal: float, annual_rate: float, months: int) -> float:
    r = annual_rate / 12.0
    if months <= 0:
        raise ValueError("Term must be positive.")
    if abs(r) < 1e-12:
        return principal / months
    return principal * r / (1.0 - (1.0 + r) ** (-months))


def _pv_schedule(principal: float, annual_rate: float, months: int, discount_rate: float) -> tuple[float, float]:
    payment = _payment(principal, annual_rate, months)
    balance = principal
    pv = 0.0
    total_interest = 0.0
    for period in range(1, months + 1):
        interest = balance * annual_rate / 12.0
        principal_due = min(balance, max(0.0, payment - interest))
        if period == months:
            principal_due = balance
        cashflow = interest + principal_due
        balance = max(0.0, balance - principal_due)
        pv += cashflow / ((1.0 + discount_rate / 12.0) ** period)
        total_interest += interest
    return pv, total_interest


def analyze_refinancing_options(loans: pd.DataFrame, offers: pd.DataFrame) -> dict[str, pd.DataFrame]:
    l = _require(loans, LOAN_FIELDS, "Loans")
    o = _require(offers, OFFER_FIELDS, "Offers")
    if l["Loan ID"].astype(str).duplicated().any():
        raise ValueError("Loan ID must be unique.")
    if o["Offer ID"].astype(str).duplicated().any():
        raise ValueError("Offer ID must be unique.")
    if not o["Loan ID"].astype(str).isin(l["Loan ID"].astype(str)).all():
        raise ValueError("Offer references an unknown Loan ID.")
    for col in ["Outstanding Principal", "Current Annual Rate", "Remaining Months", "Discount Annual Rate", "Prepayment Penalty"]:
        l[col] = pd.to_numeric(l[col], errors="raise")
        if (~np.isfinite(l[col])).any():
            raise ValueError(f"{col} must be finite.")
    for col in ["New Annual Rate", "New Term Months", "Upfront Fee", "Other Closing Costs"]:
        o[col] = pd.to_numeric(o[col], errors="raise")
        if (~np.isfinite(o[col])).any():
            raise ValueError(f"{col} must be finite.")
    if (l["Outstanding Principal"] <= 0).any() or (l["Remaining Months"] < 1).any() or (l["Remaining Months"] > 600).any():
        raise ValueError("Principal must be positive and remaining months must be between 1 and 600.")
    if (l[["Current Annual Rate", "Discount Annual Rate", "Prepayment Penalty"]] < 0).any().any():
        raise ValueError("Rates and prepayment penalties cannot be negative.")
    if (l[["Current Annual Rate", "Discount Annual Rate"]] >= 1).any().any():
        raise ValueError("Annual rates must be below 100%.")
    if (o["New Annual Rate"] < 0).any() or (o["New Annual Rate"] >= 1).any():
        raise ValueError("New Annual Rate must be between 0% and 100%.")
    if (o["New Term Months"] < 1).any() or (o["New Term Months"] > 600).any():
        raise ValueError("New term must be between 1 and 600 months.")
    if (o[["Upfront Fee", "Other Closing Costs"]] < 0).any().any():
        raise ValueError("Refinancing costs cannot be negative.")
    l["As Of Date"] = pd.to_datetime(l["As Of Date"], errors="raise").dt.normalize()
    if not l["Borrower Entity"].astype(str).ne(l["Lender Entity"].astype(str)).all():
        raise ValueError("Borrower and lender must be distinct legal entities.")
    if l["Currency"].astype(str).str.strip().eq("").any():
        raise ValueError("Currency is required.")
    joined = o.merge(l, on="Loan ID", how="left", validate="many_to_one")
    rows = []
    for row in joined.to_dict("records"):
        principal = float(row["Outstanding Principal"])
        current_pv, current_interest = _pv_schedule(principal, float(row["Current Annual Rate"]), int(row["Remaining Months"]), float(row["Discount Annual Rate"]))
        penalty = principal * float(row["Prepayment Penalty"])
        new_pv, new_interest = _pv_schedule(principal, float(row["New Annual Rate"]), int(row["New Term Months"]), float(row["Discount Annual Rate"]))
        costs = float(row["Upfront Fee"]) + float(row["Other Closing Costs"]) + penalty
        refinance_pv = new_pv + costs
        savings = current_pv - refinance_pv
        rows.append({
            "Loan ID": row["Loan ID"], "Offer ID": row["Offer ID"], "Borrower Entity": row["Borrower Entity"],
            "Current Lender": row["Lender Entity"], "New Lender": row["New Lender"], "Currency": row["Currency"],
            "Outstanding Principal": principal, "Current Rate": float(row["Current Annual Rate"]),
            "New Rate": float(row["New Annual Rate"]), "Rate Reduction (bps)": (float(row["Current Annual Rate"]) - float(row["New Annual Rate"])) * 10000,
            "Current Term Months": int(row["Remaining Months"]), "New Term Months": int(row["New Term Months"]),
            "Current PV Cost": current_pv, "Refinance PV Cost": refinance_pv, "Prepayment Penalty": penalty,
            "Upfront Fee": float(row["Upfront Fee"]), "Other Closing Costs": float(row["Other Closing Costs"]),
            "PV Savings": savings, "PV Savings %": savings / current_pv * 100 if current_pv else np.nan,
            "Current Total Interest": current_interest, "New Total Interest": new_interest,
            "Decision Signal": "POSITIVE PV SAVINGS" if savings > 0.01 else ("NEAR BREAK-EVEN" if savings >= -0.01 else "HIGHER PV COST"),
            "As Of Date": row["As Of Date"],
        })
    detail = pd.DataFrame(rows).sort_values(["Loan ID", "PV Savings"], ascending=[True, False]).reset_index(drop=True)
    ranked = detail.groupby("Loan ID", as_index=False).first()
    summary = detail.groupby(["Currency", "Decision Signal"], as_index=False).agg(
        Offers=("Offer ID", "count"), Total_Principal=("Outstanding Principal", "sum"), Net_PV_Savings=("PV Savings", "sum")
    ).rename(columns={"Total_Principal": "Total Principal", "Net_PV_Savings": "Net PV Savings"})
    return {"offers": detail, "best_offer_by_loan": ranked, "summary": summary}


