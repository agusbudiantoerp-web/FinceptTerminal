from __future__ import annotations

import numpy as np
import pandas as pd

LOAN_COLUMNS = ["loan_id", "balance", "coupon", "annual_default_rate", "recovery_rate", "annual_prepayment_rate", "maturity_years"]


def sample_collateral() -> pd.DataFrame:
    return pd.DataFrame([
        ["LN-001", 12_000_000, .085, .025, .65, .08, 5],
        ["LN-002", 10_000_000, .092, .035, .60, .06, 6],
        ["LN-003", 9_000_000, .078, .020, .70, .10, 4],
        ["LN-004", 8_000_000, .088, .030, .62, .07, 5],
        ["LN-005", 11_000_000, .095, .040, .58, .05, 7],
    ], columns=LOAN_COLUMNS)


def validate_collateral(loans: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(loans, pd.DataFrame) or loans.columns.has_duplicates:
        raise ValueError('Collateral must be a DataFrame with unique columns.')
    missing = [c for c in LOAN_COLUMNS if c not in loans.columns]
    if missing:
        raise ValueError("Missing collateral columns: " + ", ".join(missing))
    d = loans[LOAN_COLUMNS].copy()
    d["loan_id"] = d["loan_id"].astype(str).str.strip()
    if d.empty or d["loan_id"].eq("").any() or d["loan_id"].duplicated().any():
        raise ValueError("Collateral must contain unique, non-empty loan IDs.")
    if d[LOAN_COLUMNS[1:]].apply(lambda col: col.map(lambda x: isinstance(x, (bool, np.bool_)))).any().any():
        raise ValueError("Collateral numeric fields must not contain boolean values.")
    for c in LOAN_COLUMNS[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if not np.isfinite(d[LOAN_COLUMNS[1:]].to_numpy(dtype=float)).all():
        raise ValueError("Collateral numeric fields must be finite.")
    if (d["balance"] <= 0).any() or (d["coupon"] < 0).any() or (d["maturity_years"] <= 0).any():
        raise ValueError("Balance and maturity must be positive; coupon cannot be negative.")
    for c in ["annual_default_rate", "recovery_rate", "annual_prepayment_rate"]:
        if not d[c].between(0, 1).all():
            raise ValueError(f"{c} must be between 0 and 1.")
    if (d["annual_default_rate"] + d["annual_prepayment_rate"] > 1).any():
        raise ValueError("Default plus prepayment rate cannot exceed 100%.")
    return d


def run_clo_waterfall(loans: pd.DataFrame, tranches: pd.DataFrame, years: int = 7,
                      reinvestment_years: int = 3, annual_expenses: float = 100_000,
                      oc_threshold: float = 1.20, ic_threshold: float = 1.10,
                      default_multiplier: float = 1.0, recovery_haircut: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = validate_collateral(loans)
    required = ["tranche", "seniority", "initial_balance", "coupon", "oc_test_min", "ic_test_min"]
    if not isinstance(tranches, pd.DataFrame) or tranches.columns.has_duplicates:
        raise ValueError("Tranche table must be a DataFrame with unique columns.")
    if any(c not in tranches.columns for c in required):
        raise ValueError("Tranche table requires: " + ", ".join(required))
    t = tranches[required].copy()
    numeric_tranche = ["seniority", "initial_balance", "coupon", "oc_test_min", "ic_test_min"]
    if t[numeric_tranche].apply(lambda col: col.map(lambda x: isinstance(x, (bool, np.bool_)))).any().any():
        raise ValueError("Tranche numeric fields must not contain boolean values.")
    t["initial_balance"] = pd.to_numeric(t["initial_balance"], errors="coerce")
    t["coupon"] = pd.to_numeric(t["coupon"], errors="coerce")
    t["seniority"] = pd.to_numeric(t["seniority"], errors="coerce")
    if t.empty or t["tranche"].astype(str).duplicated().any() or not np.isfinite(t[["initial_balance","coupon","seniority"]].to_numpy(dtype=float)).all():
        raise ValueError("Tranche data must be finite and tranche names unique.")
    if (t["initial_balance"] <= 0).any() or (t["coupon"] < 0).any():
        raise ValueError("Tranche balances must be positive and coupons non-negative.")
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in (years, reinvestment_years)):
        raise ValueError("Projection and reinvestment horizons must be whole numbers.")
    if not 1 <= years <= 30 or not 0 <= reinvestment_years <= years:
        raise ValueError("Projection horizon must be 1–30 years and reinvestment period within horizon.")
    raw = (annual_expenses, oc_threshold, ic_threshold, default_multiplier, recovery_haircut)
    if any(isinstance(x, (bool, np.bool_)) for x in raw):
        raise ValueError("CLO assumptions must be numeric, not boolean.")
    try:
        annual_expenses, oc_threshold, ic_threshold, default_multiplier, recovery_haircut = map(float, raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("CLO assumptions must be numeric.") from exc
    if not np.isfinite(raw).all() or annual_expenses < 0 or oc_threshold <= 0 or ic_threshold <= 0 or default_multiplier < 0 or not 0 <= recovery_haircut <= 1:
        raise ValueError("Invalid or non-finite expense, coverage or stress assumptions.")
    if t[["oc_test_min", "ic_test_min"]].isna().any().any() or not np.isfinite(t[["oc_test_min", "ic_test_min"]].to_numpy(dtype=float)).all() or (t[["oc_test_min", "ic_test_min"]] <= 0).any().any():
        raise ValueError("Tranche OC/IC test thresholds must be finite and positive.")
    t = t.sort_values("seniority").reset_index(drop=True)
    collateral_open = float(d.balance.sum())
    debt_open = float(t.initial_balance.sum())
    if debt_open > collateral_open:
        raise ValueError("Initial tranche liabilities cannot exceed collateral par balance.")
    balances = t.initial_balance.astype(float).tolist()
    loan_bal = d.balance.astype(float).to_numpy()
    rows, tranche_rows = [], []
    for yr in range(1, int(years)+1):
        opening_pool = float(loan_bal.sum())
        defaults = np.minimum(loan_bal, loan_bal * np.minimum(d.annual_default_rate.to_numpy()*default_multiplier, 1.0))
        recoveries = defaults * d.recovery_rate.to_numpy() * (1-recovery_haircut)
        performing = np.maximum(loan_bal-defaults, 0)
        prepay = performing * d.annual_prepayment_rate.to_numpy()
        scheduled = np.where(yr >= d.maturity_years.to_numpy(), performing-prepay, 0.0)
        scheduled = np.maximum(scheduled, 0)
        principal_collections = float((prepay+scheduled).sum() + recoveries.sum())
        interest_income = float((performing * d.coupon.to_numpy()).sum())
        pool_after_collections = max(0.0, float(performing.sum()-prepay.sum()-scheduled.sum()))
        reinvest = yr <= int(reinvestment_years)
        if reinvest and principal_collections > 0:
            # Reinvestment replaces principal collections at par; it does not create incremental assets.
            pool_end = pool_after_collections + principal_collections
            principal_available = 0.0
        else:
            pool_end = pool_after_collections
            principal_available = principal_collections
        interest_due = [balances[i]*float(t.iloc[i].coupon) for i in range(len(t))]
        interest_paid, interest_shortfall = [], 0.0
        cash_interest = max(0.0, interest_income-float(annual_expenses))
        for due in interest_due:
            paid = min(due, cash_interest)
            interest_paid.append(paid)
            cash_interest -= paid
        interest_shortfall = sum(interest_due)-sum(interest_paid)
        debt_before = sum(balances)
        oc_ratio = pool_end/debt_before if debt_before > 0 else np.inf
        ic_ratio = interest_income/max(sum(interest_due), 1e-12)
        oc_pass = oc_ratio >= oc_threshold
        ic_pass = ic_ratio >= ic_threshold
        diverted_interest = 0.0
        if (not oc_pass or not ic_pass) and cash_interest > 0:
            diverted_interest = cash_interest
            cash_interest = 0.0
        principal_to_debt = principal_available + diverted_interest
        paid_principal = []
        for i in range(len(balances)):
            pay = min(balances[i], principal_to_debt)
            balances[i] -= pay
            principal_to_debt -= pay
            paid_principal.append(pay)
        for i in range(len(balances)):
            tranche_rows.append({"year":yr,"tranche":t.iloc[i].tranche,"opening_balance":balances[i]+paid_principal[i],
                                 "interest_due":interest_due[i],"interest_paid":interest_paid[i],
                                 "principal_paid":paid_principal[i],"closing_balance":balances[i],
                                 "interest_shortfall":interest_due[i]-interest_paid[i]})
        annual_values = [opening_pool, defaults.sum(), recoveries.sum(), prepay.sum(), scheduled.sum(), interest_income, annual_expenses, oc_ratio, ic_ratio, sum(paid_principal), diverted_interest, pool_end, sum(balances)]
        if not np.isfinite(np.asarray(annual_values, dtype=float)).all():
            raise ValueError(f"CLO waterfall calculations overflowed in projection year {yr}.")
        rows.append({"year":yr,"opening_collateral":opening_pool,"defaults":float(defaults.sum()),
                     "recoveries":float(recoveries.sum()),"prepayments":float(prepay.sum()),
                     "scheduled_principal":float(scheduled.sum()),"interest_income":interest_income,
                     "expenses":float(annual_expenses),"oc_ratio":oc_ratio,"oc_pass":bool(oc_pass),
                     "ic_ratio":ic_ratio,"ic_pass":bool(ic_pass),"reinvestment_active":bool(reinvest),
                     "principal_distributed":sum(paid_principal),"diverted_interest":diverted_interest,
                     "closing_collateral":pool_end,"closing_debt":sum(balances),
                     "equity_residual":max(0.0,pool_end-sum(balances))})
        loan_bal = np.maximum(loan_bal-defaults-prepay-scheduled, 0)
        if reinvest and principal_collections > 0:
            # Keep the pool par balance through the reinvestment period; modeled replacement assets earn pool weighted coupon.
            replacement = principal_collections
            remaining = max(0.0, replacement)
            weights = d.balance.to_numpy()/d.balance.sum()
            loan_bal += replacement*weights
    return pd.DataFrame(rows), pd.DataFrame(tranche_rows), t


def tranche_summary(cashflows: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(cashflows, pd.DataFrame):
        raise ValueError("Tranche cashflows must be a DataFrame.")
    if cashflows.empty:
        return pd.DataFrame(columns=["tranche","principal_repaid","ending_balance","WAL_years","interest_paid"])
    out=[]
    for name,g in cashflows.groupby("tranche", sort=False):
        principal=float(g.principal_paid.sum())
        wal=float((g.year*g.principal_paid).sum()/principal) if principal>0 else np.nan
        out.append({"tranche":name,"principal_repaid":principal,"ending_balance":float(g.closing_balance.iloc[-1]),
                    "WAL_years":wal,"interest_paid":float(g.interest_paid.sum()),
                    "interest_shortfall":float(g.interest_shortfall.sum())})
    return pd.DataFrame(out)
