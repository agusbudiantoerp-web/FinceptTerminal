from __future__ import annotations

import numpy as np
import pandas as pd

LOAN_COLUMNS = ["loan_id", "balance", "rate", "remaining_term_months", "annual_default_rate", "recovery_rate"]


def sample_mortgage_pool() -> pd.DataFrame:
    return pd.DataFrame([
        ["MTG-001", 250000, .0625, 300, .0040, .70],
        ["MTG-002", 325000, .0575, 240, .0030, .75],
        ["MTG-003", 180000, .0675, 360, .0050, .68],
        ["MTG-004", 410000, .0600, 300, .0035, .72],
        ["MTG-005", 290000, .0550, 180, .0025, .78],
    ], columns=LOAN_COLUMNS)


def validate_mortgage_pool(loans: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in LOAN_COLUMNS if c not in loans.columns]
    if missing:
        raise ValueError("Missing mortgage columns: " + ", ".join(missing))
    d = loans[LOAN_COLUMNS].copy()
    d["loan_id"] = d.loan_id.astype(str).str.strip()
    for c in LOAN_COLUMNS[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if d.empty or d.loan_id.eq("").any() or d.loan_id.duplicated().any():
        raise ValueError("Loan IDs must be unique and non-empty.")
    if not np.isfinite(d[LOAN_COLUMNS[1:]].to_numpy(dtype=float)).all():
        raise ValueError("Mortgage numeric inputs must be finite.")
    if (d.balance <= 0).any() or (d.rate < 0).any() or (d.remaining_term_months < 1).any():
        raise ValueError("Balances and terms must be positive; mortgage rates cannot be negative.")
    if not d.recovery_rate.between(0, 1).all() or not d.annual_default_rate.between(0, 1).all():
        raise ValueError("Default and recovery rates must be between zero and one.")
    d["remaining_term_months"] = d.remaining_term_months.astype(int)
    return d


def cpr_to_smm(cpr: float) -> float:
    if not 0 <= cpr <= 1:
        raise ValueError("CPR must be between zero and one.")
    return float(1 - (1 - cpr) ** (1 / 12))


def psa_cpr(month: int, psa_speed: float = 1.0) -> float:
    if month < 1 or psa_speed < 0:
        raise ValueError("Month must be positive and PSA speed non-negative.")
    return min(0.06, 0.002 * month) * psa_speed


def project_mortgage_pool(loans: pd.DataFrame, months: int = 360, cpr: float = .06,
                          psa_speed: float = 1.0, prepayment_mode: str = "CPR",
                          default_multiplier: float = 1.0, recovery_haircut: float = 0.0
                          ) -> pd.DataFrame:
    d = validate_mortgage_pool(loans)
    if not 1 <= int(months) <= 600 or default_multiplier < 0 or not 0 <= recovery_haircut <= 1:
        raise ValueError("Invalid projection horizon or credit stress.")
    if prepayment_mode not in {"CPR", "PSA"}:
        raise ValueError("Prepayment mode must be CPR or PSA.")
    balances = d.balance.to_numpy(dtype=float).copy()
    rates = d.rate.to_numpy(dtype=float) / 12
    terms = d.remaining_term_months.to_numpy(dtype=int)
    defaults = d.annual_default_rate.to_numpy(dtype=float)
    recoveries = d.recovery_rate.to_numpy(dtype=float) * (1 - recovery_haircut)
    payments = np.array([b * r / (1 - (1 + r) ** (-n)) if r else b / n
                         for b, r, n in zip(balances, rates, terms)])
    rows = []
    for month in range(1, int(months) + 1):
        opening = float(balances.sum())
        if opening <= 1e-8:
            break
        interest = scheduled = prepay = defaulted = recovery = 0.0
        for i in range(len(balances)):
            bal = balances[i]
            if bal <= 1e-8:
                continue
            int_i = bal * rates[i]
            scheduled_i = min(bal, max(0.0, payments[i] - int_i))
            after_sched = max(0.0, bal - scheduled_i)
            if month >= terms[i]:
                scheduled_i = bal
                after_sched = 0.0
            cpr_month = cpr if prepayment_mode == "CPR" else psa_cpr(month, psa_speed)
            smm = cpr_to_smm(min(cpr_month, .999999))
            default_smm = 1 - (1 - min(defaults[i] * default_multiplier, .999999)) ** (1 / 12)
            default_i = min(after_sched, after_sched * default_smm)
            prepay_i = min(max(0.0, after_sched - default_i), max(0.0, after_sched - default_i) * smm)
            interest += int_i
            scheduled += scheduled_i
            defaulted += default_i
            prepay += prepay_i
            recovery += default_i * recoveries[i]
            balances[i] = max(0.0, after_sched - default_i - prepay_i)
        rows.append({"month": month, "opening_balance": opening, "interest": interest,
                     "scheduled_principal": scheduled, "prepayment": prepay,
                     "defaults": defaulted, "recoveries": recovery,
                     "total_principal": scheduled + prepay,
                     "closing_balance": float(balances.sum()),
                     "gross_cashflow": interest + scheduled + prepay + recovery})
    return pd.DataFrame(rows)


def build_mbs_tranches(pool: pd.DataFrame, tranches: pd.DataFrame,
                       servicing_fee_bps: float = 25.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"tranche", "seniority", "initial_balance", "coupon"}
    if not required.issubset(tranches.columns):
        raise ValueError("Tranche CSV requires tranche, seniority, initial_balance and coupon.")
    t = tranches[list(required)].copy()
    t["tranche"] = t.tranche.astype(str).str.strip()
    for c in ["seniority", "initial_balance", "coupon"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    if t.empty or t.tranche.eq("").any() or t.tranche.duplicated().any() or not np.isfinite(t[["seniority","initial_balance","coupon"]].to_numpy()).all():
        raise ValueError("Invalid tranche structure.")
    if (t.initial_balance <= 0).any() or (t.coupon < 0).any() or t.seniority.duplicated().any():
        raise ValueError("Tranche balances/coupons must be valid and seniority ranks unique.")
    t = t.sort_values("seniority").reset_index(drop=True)
    if t.initial_balance.sum() > float(pool.opening_balance.iloc[0]) + 1e-6:
        raise ValueError("Tranche liabilities exceed initial mortgage pool balance.")
    balances = t.initial_balance.to_numpy(dtype=float).copy()
    principal_paid = np.zeros(len(t))
    interest_paid = np.zeros(len(t))
    loss_allocated = np.zeros(len(t))
    rows = []
    fee_rate = servicing_fee_bps / 10000 / 12
    for _, p in pool.iterrows():
        tranche_opening = balances.copy()
        available_interest = max(0.0, p.interest - p.opening_balance * fee_rate)
        available_principal = float(p.total_principal)
        loss = max(0.0, p.defaults - p.recoveries)
        for i in range(len(t)):
            due = balances[i] * t.coupon.iloc[i] / 12
            paid = min(available_interest, due)
            interest_paid[i] += paid
            available_interest -= paid
        for i in range(len(t)-1, -1, -1):
            absorb = min(balances[i], loss)
            balances[i] -= absorb
            loss -= absorb
            loss_allocated[i] += absorb
        for i in range(len(t)):
            paid = min(balances[i], available_principal)
            balances[i] -= paid
            principal_paid[i] += paid
            available_principal -= paid
        for i in range(len(t)):
            rows.append({"month": int(p.month), "tranche": t.tranche.iloc[i],
                         "opening_balance": tranche_opening[i], "interest_paid_cumulative": interest_paid[i],
                         "principal_paid_cumulative": principal_paid[i],
                         "loss_allocated_cumulative": loss_allocated[i],
                         "ending_balance": balances[i]})
    detail = pd.DataFrame(rows)
    summary = pd.DataFrame({"tranche": t.tranche, "initial_balance": t.initial_balance,
                            "principal_paid": principal_paid, "interest_paid": interest_paid,
                            "loss_allocated": loss_allocated, "ending_balance": balances})
    summary["WAL_years"] = np.nan
    if not detail.empty:
        for name in summary.tranche:
            subset = detail[detail.tranche == name].copy()
            increments = subset.principal_paid_cumulative.diff().fillna(subset.principal_paid_cumulative)
            total = float(increments.sum())
            if total > 0:
                summary.loc[summary.tranche == name, "WAL_years"] = float((subset.month * increments).sum() / total / 12)
    return detail, summary


def prepayment_sensitivity(loans: pd.DataFrame, months: int = 360, base_cpr: float = .06,
                           psa_speed: float = 1.0, default_multiplier: float = 1.0,
                           recovery_haircut: float = 0.0) -> pd.DataFrame:
    rows = []
    for label, multiplier in [("Slow / extension (0.5x)", .5), ("Base (1.0x)", 1.0),
                              ("Fast / contraction (2.0x)", 2.0)]:
        p = project_mortgage_pool(loans, months, min(.999, base_cpr * multiplier),
                                  psa_speed * multiplier, "CPR", default_multiplier, recovery_haircut)
        principal = p.total_principal.to_numpy(dtype=float)
        wal = float((p.month.to_numpy(dtype=float) * principal).sum() / principal.sum() / 12) if principal.sum() else np.nan
        rows.append({"scenario": label, "ending_pool_balance": float(p.closing_balance.iloc[-1]),
                     "principal_collected": float(principal.sum()), "pool_WAL_years": wal,
                     "cumulative_prepayment": float(p.prepayment.sum()),
                     "cumulative_interest": float(p.interest.sum())})
    return pd.DataFrame(rows)
