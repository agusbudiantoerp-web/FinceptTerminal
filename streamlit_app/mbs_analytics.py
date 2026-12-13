from __future__ import annotations

import math
import numpy as np
import pandas as pd

LOAN_COLUMNS = ["loan_id", "balance", "rate", "remaining_term_months", "annual_default_rate", "recovery_rate"]
TRANCHE_COLUMNS = ["tranche", "seniority", "initial_balance", "coupon"]


def _number(value, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return result


def _whole_number(value, name: str, minimum: int, maximum: int) -> int:
    number = _number(value, name, minimum=minimum, maximum=maximum)
    if not number.is_integer():
        raise ValueError(f"{name} must be a whole number.")
    return int(number)


def _frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas DataFrame.")
    if frame.columns.duplicated().any():
        raise ValueError(f"{name} contains duplicate columns.")
    return frame.copy()


def _finite_frame(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{name} column {column} must contain finite numeric values.")
        if frame[column].map(lambda x: isinstance(x, (bool, np.bool_))).any():
            raise ValueError(f"{name} column {column} must contain finite numeric values; booleans are not numeric.")


def sample_mortgage_pool() -> pd.DataFrame:
    return pd.DataFrame([
        ["MTG-001", 250000, .0625, 300, .0040, .70],
        ["MTG-002", 325000, .0575, 240, .0030, .75],
        ["MTG-003", 180000, .0675, 360, .0050, .68],
        ["MTG-004", 410000, .0600, 300, .0035, .72],
        ["MTG-005", 290000, .0550, 180, .0025, .78],
    ], columns=LOAN_COLUMNS)


def validate_mortgage_pool(loans: pd.DataFrame) -> pd.DataFrame:
    d = _frame(loans, "Mortgage tape")
    missing = [c for c in LOAN_COLUMNS if c not in d.columns]
    if missing:
        raise ValueError("Missing mortgage columns: " + ", ".join(missing))
    d = d[LOAN_COLUMNS].copy()
    d["loan_id"] = d.loan_id.astype("string").str.strip()
    if d.empty or d.loan_id.isna().any() or d.loan_id.eq("").any() or d.loan_id.duplicated().any():
        raise ValueError("Loan IDs must be unique and non-empty.")
    _finite_frame(d, LOAN_COLUMNS[1:], "Mortgage tape")
    for c in LOAN_COLUMNS[1:]:
        d[c] = pd.to_numeric(d[c], errors="raise").astype(float)
    if (d.balance <= 0).any() or (d.rate < 0).any():
        raise ValueError("Mortgage balances must be positive and rates non-negative.")
    if not d.annual_default_rate.between(0, 1).all() or not d.recovery_rate.between(0, 1).all():
        raise ValueError("Annual default and recovery rates must be between zero and one.")
    terms = [_whole_number(x, "remaining_term_months", 1, 600) for x in d.remaining_term_months]
    d["remaining_term_months"] = terms
    if not math.isfinite(float(d.balance.sum())):
        raise ValueError("Mortgage pool balance aggregation overflowed.")
    return d


def cpr_to_smm(cpr: float) -> float:
    cpr = _number(cpr, "CPR", minimum=0, maximum=1)
    return float(1 - (1 - cpr) ** (1 / 12))


def psa_cpr(month: int, psa_speed: float = 1.0) -> float:
    month = _whole_number(month, "Month", 1, 600)
    psa_speed = _number(psa_speed, "PSA speed", minimum=0, maximum=1000)
    return min(0.06, 0.002 * month) * psa_speed


def project_mortgage_pool(loans: pd.DataFrame, months: int = 360, cpr: float = .06,
                          psa_speed: float = 1.0, prepayment_mode: str = "CPR",
                          default_multiplier: float = 1.0, recovery_haircut: float = 0.0
                          ) -> pd.DataFrame:
    d = validate_mortgage_pool(loans)
    months = _whole_number(months, "Projection months", 1, 600)
    cpr = _number(cpr, "CPR", minimum=0, maximum=1)
    psa_speed = _number(psa_speed, "PSA speed", minimum=0, maximum=1000)
    default_multiplier = _number(default_multiplier, "Default multiplier", minimum=0, maximum=1000)
    recovery_haircut = _number(recovery_haircut, "Recovery haircut", minimum=0, maximum=1)
    if prepayment_mode not in {"CPR", "PSA"}:
        raise ValueError("Prepayment mode must be CPR or PSA.")
    balances = d.balance.to_numpy(dtype=float).copy()
    rates = d.rate.to_numpy(dtype=float) / 12
    terms = d.remaining_term_months.to_numpy(dtype=int)
    defaults = d.annual_default_rate.to_numpy(dtype=float)
    recoveries = d.recovery_rate.to_numpy(dtype=float) * (1 - recovery_haircut)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        payments = np.array([b * r / (1 - (1 + r) ** (-n)) if r else b / n
                             for b, r, n in zip(balances, rates, terms)])
    if not np.isfinite(payments).all():
        raise ValueError("Scheduled mortgage payment calculation overflowed.")
    rows = []
    for month in range(1, months + 1):
        opening = float(balances.sum())
        if not math.isfinite(opening):
            raise ValueError("Mortgage pool balance aggregation overflowed.")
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
            cpr_month = cpr if prepayment_mode == "CPR" else min(1.0, psa_cpr(month, psa_speed))
            smm = cpr_to_smm(cpr_month)
            annual_default = min(1.0, defaults[i] * default_multiplier)
            default_smm = 1 - (1 - annual_default) ** (1 / 12)
            default_i = min(after_sched, after_sched * default_smm)
            prepay_i = min(max(0.0, after_sched - default_i),
                           max(0.0, after_sched - default_i) * smm)
            interest += int_i
            scheduled += scheduled_i
            defaulted += default_i
            prepay += prepay_i
            recovery += default_i * recoveries[i]
            balances[i] = max(0.0, after_sched - default_i - prepay_i)
        values = [interest, scheduled, prepay, defaulted, recovery, float(balances.sum())]
        if not np.isfinite(values).all():
            raise ValueError("Mortgage pool cashflow calculation overflowed.")
        rows.append({"month": month, "opening_balance": opening, "interest": interest,
                     "scheduled_principal": scheduled, "prepayment": prepay,
                     "defaults": defaulted, "recoveries": recovery,
                     "total_principal": scheduled + prepay,
                     "closing_balance": values[-1],
                     "gross_cashflow": interest + scheduled + prepay + recovery})
    result = pd.DataFrame(rows)
    if not result.empty and not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Mortgage projection contains non-finite outputs.")
    return result


def build_mbs_tranches(pool: pd.DataFrame, tranches: pd.DataFrame,
                       servicing_fee_bps: float = 25.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = _frame(pool, "Mortgage pool projection")
    required_pool = {"month", "opening_balance", "interest", "total_principal", "defaults", "recoveries"}
    if not required_pool.issubset(p.columns) or p.empty:
        raise ValueError("Mortgage pool projection is missing required cashflow columns.")
    _finite_frame(p, list(required_pool), "Mortgage pool projection")
    if (p.month <= 0).any() or p.month.duplicated().any() or (p[["opening_balance","interest","total_principal","defaults","recoveries"]] < 0).any().any():
        raise ValueError("Mortgage pool projection contains invalid months or negative cashflows.")
    p = p.sort_values("month").reset_index(drop=True)
    t = _frame(tranches, "Tranche structure")
    missing = [c for c in TRANCHE_COLUMNS if c not in t.columns]
    if missing:
        raise ValueError("Tranche CSV requires " + ", ".join(TRANCHE_COLUMNS) + ".")
    t = t[TRANCHE_COLUMNS].copy()
    t["tranche"] = t.tranche.astype("string").str.strip()
    if t.empty or t.tranche.isna().any() or t.tranche.eq("").any() or t.tranche.duplicated().any():
        raise ValueError("Tranche names must be unique and non-empty.")
    _finite_frame(t, ["seniority", "initial_balance", "coupon"], "Tranche structure")
    for c in ["seniority", "initial_balance", "coupon"]:
        t[c] = pd.to_numeric(t[c], errors="raise").astype(float)
    if (t.initial_balance <= 0).any() or (t.coupon < 0).any() or t.seniority.duplicated().any():
        raise ValueError("Tranche balances/coupons must be valid and seniority ranks unique.")
    fee_bps = _number(servicing_fee_bps, "Servicing fee bps", minimum=0, maximum=5000)
    t = t.sort_values("seniority").reset_index(drop=True)
    pool_balance = float(p.opening_balance.iloc[0])
    liability = float(t.initial_balance.sum())
    if not math.isfinite(liability) or liability > pool_balance + 1e-6:
        raise ValueError("Tranche liabilities exceed initial mortgage pool balance or overflow.")
    balances = t.initial_balance.to_numpy(dtype=float).copy()
    principal_paid = np.zeros(len(t))
    interest_paid = np.zeros(len(t))
    loss_allocated = np.zeros(len(t))
    rows = []
    fee_rate = fee_bps / 10000 / 12
    for _, row in p.iterrows():
        tranche_opening = balances.copy()
        available_interest = max(0.0, float(row.interest) - float(row.opening_balance) * fee_rate)
        available_principal = float(row.total_principal) + float(row.recoveries)
        loss = max(0.0, float(row.defaults) - float(row.recoveries))
        for i in range(len(t)):
            due = balances[i] * t.coupon.iloc[i] / 12
            paid = min(available_interest, due)
            interest_paid[i] += paid
            available_interest -= paid
        for i in range(len(t) - 1, -1, -1):
            absorb = min(balances[i], loss)
            balances[i] -= absorb
            loss -= absorb
            loss_allocated[i] += absorb
        for i in range(len(t)):
            paid = min(balances[i], available_principal)
            balances[i] -= paid
            principal_paid[i] += paid
            available_principal -= paid
        if not np.isfinite(np.concatenate([balances, principal_paid, interest_paid, loss_allocated])).all():
            raise ValueError("MBS tranche waterfall overflowed.")
        for i in range(len(t)):
            rows.append({"month": int(row.month), "tranche": t.tranche.iloc[i],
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
    numeric_columns = [column for column in summary.select_dtypes(include=[np.number]).columns
                       if column != "WAL_years"]
    numeric = summary[numeric_columns].to_numpy(dtype=float)
    wal_values = summary["WAL_years"].dropna().to_numpy(dtype=float)
    if ((numeric.size and not np.isfinite(numeric).all())
            or (wal_values.size and not np.isfinite(wal_values).all())):
        raise ValueError("MBS tranche summary contains non-finite outputs.")
    return detail, summary


def prepayment_sensitivity(loans: pd.DataFrame, months: int = 360, base_cpr: float = .06,
                           psa_speed: float = 1.0, default_multiplier: float = 1.0,
                           recovery_haircut: float = 0.0) -> pd.DataFrame:
    months = _whole_number(months, "Projection months", 1, 600)
    base_cpr = _number(base_cpr, "Base CPR", minimum=0, maximum=1)
    psa_speed = _number(psa_speed, "PSA speed", minimum=0, maximum=1000)
    default_multiplier = _number(default_multiplier, "Default multiplier", minimum=0, maximum=1000)
    recovery_haircut = _number(recovery_haircut, "Recovery haircut", minimum=0, maximum=1)
    rows = []
    for label, multiplier in [("Slow / extension (0.5x)", .5), ("Base (1.0x)", 1.0),
                              ("Fast / contraction (2.0x)", 2.0)]:
        p = project_mortgage_pool(loans, months, min(.999, base_cpr * multiplier),
                                  psa_speed * multiplier, "CPR", default_multiplier, recovery_haircut)
        principal = p.total_principal.to_numpy(dtype=float)
        collected = float(principal.sum())
        wal = float((p.month.to_numpy(dtype=float) * principal).sum() / collected / 12) if collected else np.nan
        rows.append({"scenario": label, "ending_pool_balance": float(p.closing_balance.iloc[-1]),
                     "principal_collected": collected, "pool_WAL_years": wal,
                     "cumulative_prepayment": float(p.prepayment.sum()),
                     "cumulative_interest": float(p.interest.sum())})
    result = pd.DataFrame(rows)
    numeric = result.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric[:, [0, 1, 3, 4]]).all():
        raise ValueError("Prepayment sensitivity produced non-finite outputs.")
    return result
