from __future__ import annotations

import numpy as np
import pandas as pd

PROPERTY_COLUMNS = ["loan_id", "property_type", "balance", "coupon", "term_months",
                    "amortization_months", "property_value", "annual_noi", "annual_default_rate",
                    "recovery_rate", "maturity_default_rate"]


def _validate_frame(frame: pd.DataFrame, required: list[str], label: str) -> None:
    if not isinstance(frame, pd.DataFrame): raise ValueError(f"{label} must be a pandas DataFrame.")
    if not frame.columns.is_unique: raise ValueError(f"{label} contains duplicate column names.")
    missing=[c for c in required if c not in frame.columns]
    if missing: raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def _numeric(frame: pd.DataFrame, columns: list[str], label: str, *, non_negative: bool=False) -> None:
    for c in columns:
        if frame[c].map(lambda v: isinstance(v,(bool,np.bool_))).any(): raise ValueError(f"{label} field {c} cannot contain booleans.")
        values=pd.to_numeric(frame[c],errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all(): raise ValueError(f"{label} field {c} must be finite numeric values.")
        if non_negative and (values<0).any(): raise ValueError(f"{label} field {c} must be non-negative.")
        frame[c]=values


def _finite(values, label: str) -> None:
    if not np.isfinite(np.asarray(values,dtype=float)).all(): raise ValueError(f"{label} calculation overflowed or produced non-finite values.")


def sample_cmbs_loans() -> pd.DataFrame:
    return pd.DataFrame([
        ["CMBS-001", "Multifamily", 18_000_000, .0675, 120, 360, 25_000_000, 1_850_000, .012, .72, .08],
        ["CMBS-002", "Industrial", 14_000_000, .0650, 84, 300, 20_000_000, 1_520_000, .010, .75, .06],
        ["CMBS-003", "Office", 22_000_000, .0725, 120, 360, 29_000_000, 2_050_000, .025, .62, .18],
        ["CMBS-004", "Retail", 11_000_000, .0750, 60, 300, 16_000_000, 1_180_000, .022, .65, .15],
        ["CMBS-005", "Hotel", 9_000_000, .0800, 60, 300, 14_000_000, 1_260_000, .035, .58, .20],
    ], columns=PROPERTY_COLUMNS)


def validate_cmbs_loans(loans: pd.DataFrame) -> pd.DataFrame:
    _validate_frame(loans, PROPERTY_COLUMNS, "CMBS loan tape")
    d = loans[PROPERTY_COLUMNS].copy()
    d["loan_id"] = d.loan_id.astype(str).str.strip()
    d["property_type"] = d.property_type.astype(str).str.strip()
    _numeric(d, PROPERTY_COLUMNS[2:], "CMBS loan tape", non_negative=True)
    if d.empty or d.loan_id.eq("").any() or d.loan_id.duplicated().any() or d.property_type.eq("").any():
        raise ValueError("Loan IDs must be unique and property types non-empty.")
    if not np.isfinite(d[PROPERTY_COLUMNS[2:]].to_numpy(dtype=float)).all():
        raise ValueError("Property loan numeric fields must be finite.")
    if (d.balance <= 0).any() or (d.property_value <= 0).any() or (d.annual_noi < 0).any():
        raise ValueError("Loan balance and property value must be positive; NOI cannot be negative.")
    if (d.coupon < 0).any() or (d.term_months < 1).any() or (d.amortization_months < 1).any():
        raise ValueError("Coupon cannot be negative and loan terms must be positive.")
    for c in ["annual_default_rate", "recovery_rate", "maturity_default_rate"]:
        if not d[c].between(0, 1).all():
            raise ValueError(f"{c} must be between zero and one.")
    if (d.term_months % 1 != 0).any() or (d.amortization_months % 1 != 0).any(): raise ValueError("Loan term and amortization must be whole months.")
    d["term_months"] = d.term_months.astype(int)
    d["amortization_months"] = d.amortization_months.astype(int)
    if (d.term_months > d.amortization_months).any(): raise ValueError("Loan term cannot exceed amortization period.")
    monthly_rate = d.coupon.to_numpy(dtype=float) / 12
    scheduled_payment = np.array([b*r/(1-(1+r)**(-n)) if r else b/n
        for b,r,n in zip(d.balance.to_numpy(dtype=float), monthly_rate, d.amortization_months.to_numpy(dtype=int))])
    d["annual_debt_service"] = scheduled_payment * 12
    d["DSCR"] = np.where(d.annual_debt_service > 0,
        d.annual_noi / d.annual_debt_service, np.inf)
    d["LTV"] = d.balance / d.property_value
    _finite(d[["annual_debt_service","DSCR","LTV"]].to_numpy(dtype=float), "CMBS underwriting metrics")
    return d


def project_cmbs_pool(loans: pd.DataFrame, months: int = 120, cpr: float = .02,
                      dscr_floor: float = 1.20, ltv_ceiling: float = .75,
                      noi_stress: float = 1.0, property_value_stress: float = 1.0,
                      default_multiplier: float = 1.0, recovery_haircut: float = 0.0,
                      defeasance_share: float = 0.0) -> pd.DataFrame:
    d = validate_cmbs_loans(loans)
    if isinstance(months,(bool,np.bool_)) or not isinstance(months,(int,np.integer)) or not 1 <= months <= 600: raise ValueError("Projection horizon must be a whole number from 1 to 600 months.")
    assumptions=[cpr,dscr_floor,ltv_ceiling,noi_stress,property_value_stress,default_multiplier,recovery_haircut,defeasance_share]
    if any(isinstance(v,(bool,np.bool_)) for v in assumptions) or not np.isfinite(assumptions).all(): raise ValueError("CMBS assumptions must be finite numeric values, not booleans.")
    if not 0 <= cpr <= .95: raise ValueError("CPR must be between zero and 95%.")
    if dscr_floor <= 0 or ltv_ceiling <= 0 or noi_stress < 0 or property_value_stress <= 0: raise ValueError("DSCR/LTV thresholds and collateral stresses must be positive.")
    if default_multiplier < 0 or not 0 <= recovery_haircut <= 1 or not 0 <= defeasance_share <= 1: raise ValueError("Invalid credit stress, recovery haircut or defeasance share.")
    balances = d.balance.to_numpy(dtype=float).copy()
    monthly_rate = d.coupon.to_numpy(dtype=float) / 12
    amort = d.amortization_months.to_numpy(dtype=int)
    term = d.term_months.to_numpy(dtype=int)
    payment = np.array([b*r/(1-(1+r)**(-n)) if r else b/n
                        for b,r,n in zip(balances, monthly_rate, amort)])
    stressed_dscr = d.DSCR.to_numpy(dtype=float) * noi_stress
    stressed_ltv = d.balance.to_numpy(dtype=float) / (d.property_value.to_numpy(dtype=float) * property_value_stress)
    dscr_penalty = np.where(np.isfinite(stressed_dscr),
        np.maximum(0, dscr_floor - stressed_dscr) / dscr_floor, 1.0)
    ltv_penalty = np.maximum(0, stressed_ltv - ltv_ceiling) / ltv_ceiling
    rows = []
    for month in range(1, int(months)+1):
        opening = float(balances.sum())
        _finite([opening], "CMBS opening pool balance")
        if opening <= 1e-8:
            break
        interest = scheduled = prepay = defaults = recovery = balloon_due = defeasance = 0.0
        for i, bal in enumerate(balances):
            if bal <= 1e-8:
                continue
            int_i = bal * monthly_rate[i]
            scheduled_i = min(bal, max(0.0, payment[i] - int_i))
            after_sched = max(0.0, bal - scheduled_i)
            is_maturity = month >= term[i]
            base_hazard = 1 - (1 - min(d.annual_default_rate.iloc[i] * default_multiplier, .999999)) ** (1/12)
            default_i = min(after_sched, after_sched * base_hazard)
            if is_maturity:
                balloon = max(0.0, after_sched - default_i)
                balloon_due += balloon
                maturity_prob = min(.999, d.maturity_default_rate.iloc[i] * default_multiplier
                    + .35 * dscr_penalty[i] + .25 * ltv_penalty[i])
                maturity_default = balloon * maturity_prob
                default_i += maturity_default
                scheduled_i += balloon - maturity_default
                prepay_i = 0.0
            else:
                prepay_i = max(0.0, after_sched - default_i) * (1-(1-cpr)**(1/12))
                prepay_i = min(max(0.0, after_sched-default_i), prepay_i)
            collateral = d.property_value.iloc[i] * property_value_stress
            recovery_rate = min(1.0, d.recovery_rate.iloc[i] * (1-recovery_haircut))
            recovery_i = min(default_i, collateral * recovery_rate * (1 - d.LTV.iloc[i] * 0.0))
            defeasance_i = prepay_i * defeasance_share
            interest += int_i
            scheduled += scheduled_i
            defaults += default_i
            prepay += prepay_i
            recovery += recovery_i
            defeasance += defeasance_i
            balances[i] = max(0.0, after_sched-default_i-prepay_i)
        _finite([interest,scheduled,prepay,defaults,recovery,balloon_due,defeasance,float(balances.sum())], "CMBS monthly cashflows")
        rows.append({"month": month, "opening_balance": opening, "interest": interest,
            "scheduled_principal": scheduled, "prepayment": prepay, "defaults": defaults,
            "recoveries": recovery, "balloon_maturities": balloon_due,
            "defeasance_assumption": defeasance, "total_principal": scheduled+prepay,
            "net_credit_loss": max(0.0, defaults-recovery),
            "closing_balance": float(balances.sum()),
            "gross_cashflow": interest+scheduled+prepay+recovery})
    result=pd.DataFrame(rows)
    if not result.empty: _finite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float), "CMBS pool projection")
    return result


def run_cmbs_tranche_waterfall(pool: pd.DataFrame, tranches: pd.DataFrame,
                               servicing_fee_bps: float = 35.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = ["tranche", "seniority", "initial_balance", "coupon"]
    _validate_frame(tranches, required, "CMBS tranche stack")
    _validate_frame(pool, ["month","opening_balance","interest","total_principal","net_credit_loss"], "CMBS pool cashflows")
    if pool.empty: raise ValueError("CMBS pool cashflows cannot be empty.")
    t = tranches[required].copy()
    t["tranche"] = t.tranche.astype(str).str.strip()
    _numeric(t, required[1:], "CMBS tranche stack", non_negative=True)
    if t.empty or t.tranche.eq("").any() or t.tranche.duplicated().any():
        raise ValueError("Tranche names must be unique and non-empty.")
    if not np.isfinite(t[required[1:]].to_numpy(dtype=float)).all():
        raise ValueError("Tranche inputs must be finite.")
    if (t.initial_balance <= 0).any() or (t.coupon < 0).any() or t.seniority.duplicated().any():
        raise ValueError("Tranche balances/coupons must be valid and seniority unique.")
    t = t.sort_values("seniority").reset_index(drop=True)
    if not np.isfinite(float(t.initial_balance.sum())): raise ValueError("CMBS tranche balance aggregation overflowed.")
    if t.initial_balance.sum() > float(pool.opening_balance.iloc[0])+1e-6:
        raise ValueError("Tranche liabilities cannot exceed initial pool balance.")
    if isinstance(servicing_fee_bps,(bool,np.bool_)) or not np.isfinite(float(servicing_fee_bps)) or servicing_fee_bps < 0: raise ValueError("Servicing fee must be finite and non-negative.")
    p=pool.copy(); _numeric(p, ["month","opening_balance","interest","total_principal","net_credit_loss"], "CMBS pool cashflows", non_negative=True)
    if (p.month % 1 != 0).any() or p.month.duplicated().any(): raise ValueError("CMBS cashflow months must be unique whole numbers.")
    balances = t.initial_balance.to_numpy(dtype=float).copy()
    principal_total = np.zeros(len(t))
    interest_total = np.zeros(len(t))
    loss_total = np.zeros(len(t))
    rows = []
    for _, p in p.sort_values("month").iterrows():
        opening = balances.copy()
        interest_available = max(0.0, p.interest - p.opening_balance*servicing_fee_bps/10000/12)
        principal_available = float(p.total_principal)
        loss = float(p.net_credit_loss)
        int_paid = np.zeros(len(t))
        principal_paid = np.zeros(len(t))
        loss_alloc = np.zeros(len(t))
        for i in range(len(t)):
            due = balances[i]*t.coupon.iloc[i]/12
            int_paid[i] = min(interest_available, due)
            interest_available -= int_paid[i]
        for i in range(len(t)-1, -1, -1):
            loss_alloc[i] = min(balances[i], loss)
            balances[i] -= loss_alloc[i]
            loss -= loss_alloc[i]
        for i in range(len(t)):
            principal_paid[i] = min(balances[i], principal_available)
            balances[i] -= principal_paid[i]
            principal_available -= principal_paid[i]
        principal_total += principal_paid
        interest_total += int_paid
        loss_total += loss_alloc
        for i in range(len(t)):
            rows.append({"month": int(p.month), "tranche": t.tranche.iloc[i],
                "opening_balance": opening[i], "interest_paid": int_paid[i],
                "principal_paid": principal_paid[i], "loss_allocated": loss_alloc[i],
                "ending_balance": balances[i]})
    detail = pd.DataFrame(rows)
    _finite(detail.select_dtypes(include=[np.number]).to_numpy(dtype=float), "CMBS tranche waterfall")
    summary = pd.DataFrame({"tranche": t.tranche, "initial_balance": t.initial_balance,
        "principal_paid": principal_total, "interest_paid": interest_total,
        "loss_allocated": loss_total, "ending_balance": balances})
    summary["WAL_years"] = np.nan
    for name in summary.tranche:
        q = detail[detail.tranche == name]
        total = float(q.principal_paid.sum())
        if total > 0:
            summary.loc[summary.tranche == name, "WAL_years"] = float((q.month*q.principal_paid).sum()/total/12)
    _finite(summary.drop(columns=["WAL_years"]).select_dtypes(include=[np.number]).to_numpy(dtype=float), "CMBS tranche summary")
    valid_wal = summary.loc[summary["principal_paid"] > 0, "WAL_years"].to_numpy(dtype=float)
    _finite(valid_wal, "CMBS weighted average life")
    return detail, summary


def cmbs_maturity_ladder(loans: pd.DataFrame) -> pd.DataFrame:
    d = validate_cmbs_loans(loans)
    out = d.groupby("term_months", as_index=False).agg(
        loan_count=("loan_id", "count"), balance=("balance", "sum"),
        annual_noi=("annual_noi", "sum"), property_value=("property_value", "sum"))
    out["weighted_LTV"] = out.balance/out.property_value
    debt_service = d.assign(debt_service=d.annual_debt_service).groupby("term_months").debt_service.sum().to_numpy()
    out["weighted_DSCR"] = np.divide(out.annual_noi, debt_service,
        out=np.full(len(out), np.inf, dtype=float), where=debt_service>0)
    _finite(out[["balance","annual_noi","property_value","weighted_LTV","weighted_DSCR"]].to_numpy(dtype=float), "CMBS maturity ladder")
    out["maturity_year"] = np.ceil(out.term_months/12).astype(int)
    return out.sort_values("term_months")
