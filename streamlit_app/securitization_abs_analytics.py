from __future__ import annotations

import numpy as np
import pandas as pd

ASSET_COLUMNS = ["asset_id", "balance", "coupon", "annual_default_rate", "recovery_rate", "annual_prepayment_rate", "maturity_years"]
TRANCHE_COLUMNS = ["tranche", "seniority", "initial_balance", "coupon"]


def _validate_frame(frame: pd.DataFrame, required: list[str], label: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{label} must be a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise ValueError(f"{label} contains duplicate column names.")
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def _numeric(frame: pd.DataFrame, columns: list[str], label: str, *, non_negative: bool = False) -> None:
    for column in columns:
        if frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{label} field {column} cannot contain boolean values.")
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{label} field {column} must be finite numeric values.")
        if non_negative and (values < 0).any():
            raise ValueError(f"{label} field {column} must be non-negative.")
        frame[column] = values


def _finite(values, label: str) -> None:
    if not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError(f"{label} calculation overflowed or produced non-finite values.")


def sample_abs_assets() -> pd.DataFrame:
    return pd.DataFrame([
        ["AUTO-001", 8_000_000, .092, .035, .58, .18, 4],
        ["AUTO-002", 7_500_000, .088, .028, .62, .16, 5],
        ["AUTO-003", 9_000_000, .095, .042, .55, .20, 4],
        ["AUTO-004", 6_500_000, .085, .025, .65, .14, 5],
        ["AUTO-005", 9_000_000, .090, .032, .60, .17, 6],
    ], columns=ASSET_COLUMNS)


def validate_assets(assets: pd.DataFrame) -> pd.DataFrame:
    _validate_frame(assets, ASSET_COLUMNS, "Asset pool")
    d = assets[ASSET_COLUMNS].copy()
    d["asset_id"] = d.asset_id.astype(str).str.strip()
    if d.empty or d.asset_id.eq("").any() or d.asset_id.duplicated().any():
        raise ValueError("Asset IDs must be unique and non-empty.")
    _numeric(d, ASSET_COLUMNS[1:], "Asset pool", non_negative=True)
    if (d.balance <= 0).any() or (d.coupon < 0).any() or (d.maturity_years <= 0).any():
        raise ValueError("Asset balances and maturities must be positive; coupons cannot be negative.")
    for c in ["annual_default_rate", "recovery_rate", "annual_prepayment_rate"]:
        if not d[c].between(0, 1).all():
            raise ValueError(f"{c} must be between zero and one.")
    if (d.annual_default_rate + d.annual_prepayment_rate > 1).any():
        raise ValueError("Default plus prepayment rate cannot exceed 100%.")
    return d


def validate_tranches(tranches: pd.DataFrame, pool_balance: float) -> pd.DataFrame:
    _validate_frame(tranches, TRANCHE_COLUMNS, "Tranche stack")
    if isinstance(pool_balance, (bool, np.bool_)) or not np.isfinite(float(pool_balance)) or pool_balance <= 0:
        raise ValueError("Pool balance must be finite and positive.")
    t = tranches[TRANCHE_COLUMNS].copy()
    t["tranche"] = t.tranche.astype(str).str.strip()
    _numeric(t, ["seniority", "initial_balance", "coupon"], "Tranche stack", non_negative=True)
    if t.empty or t.tranche.eq("").any() or t.tranche.duplicated().any():
        raise ValueError("Tranche names must be unique and non-empty.")
    if not np.isfinite(t[["seniority", "initial_balance", "coupon"]].to_numpy(dtype=float)).all():
        raise ValueError("Tranche values must be finite.")
    if (t.initial_balance <= 0).any() or (t.coupon < 0).any():
        raise ValueError("Tranche balances must be positive and coupons non-negative.")
    if t.seniority.duplicated().any():
        raise ValueError("Each tranche must have a distinct seniority rank.")
    t = t.sort_values("seniority").reset_index(drop=True)
    if t.initial_balance.sum() > pool_balance + 1e-6:
        raise ValueError("Initial tranche liabilities cannot exceed asset pool balance.")
    return t


def run_abs_waterfall(assets: pd.DataFrame, tranches: pd.DataFrame, years: int = 7,
                      annual_servicing_fees: float = 75_000, reserve_target_pct: float = .02,
                      oc_trigger: float = 1.10, default_multiplier: float = 1.0,
                      recovery_haircut: float = 0.0, prepayment_multiplier: float = 1.0
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a = validate_assets(assets)
    t = validate_tranches(tranches, float(a.balance.sum()))
    if isinstance(years, (bool, np.bool_)) or not isinstance(years, (int, np.integer)) or not 1 <= years <= 30:
        raise ValueError("Projection horizon must be a whole number from 1 to 30.")
    assumptions = [annual_servicing_fees, reserve_target_pct, oc_trigger, default_multiplier, recovery_haircut, prepayment_multiplier]
    if any(isinstance(v, (bool, np.bool_)) for v in assumptions) or not np.isfinite(assumptions).all():
        raise ValueError("ABS assumptions must be finite numeric values, not booleans.")
    if annual_servicing_fees < 0 or not 0 <= reserve_target_pct <= .5 or oc_trigger <= 0:
        raise ValueError("Invalid fee, reserve target or OC trigger.")
    if default_multiplier < 0 or prepayment_multiplier < 0 or not 0 <= recovery_haircut <= 1:
        raise ValueError("Invalid stress assumptions.")
    balances = a.balance.to_numpy(dtype=float).copy()
    tranche_bal = t.initial_balance.to_numpy(dtype=float).copy()
    reserve = 0.0
    pool_rows, tranche_rows = [], []
    for year in range(1, int(years) + 1):
        opening_pool = float(balances.sum())
        _finite([opening_pool], "Opening collateral balance")
        defaults = np.minimum(balances, balances * np.minimum(a.annual_default_rate.to_numpy() * default_multiplier, 1.0))
        recoveries = defaults * a.recovery_rate.to_numpy() * (1.0 - recovery_haircut)
        credit_losses = defaults - recoveries
        _finite(np.concatenate([defaults, recoveries, credit_losses]), "Collateral default and recovery")
        performing = np.maximum(balances - defaults, 0.0)
        prepay_rate = np.minimum(a.annual_prepayment_rate.to_numpy() * prepayment_multiplier, 1.0)
        prepayments = performing * prepay_rate
        scheduled = np.where(year >= a.maturity_years.to_numpy(), performing - prepayments, 0.0)
        scheduled = np.maximum(scheduled, 0.0)
        principal_collections = float(recoveries.sum() + prepayments.sum() + scheduled.sum())
        interest_collections = float((performing * a.coupon.to_numpy()).sum())
        _finite([principal_collections, interest_collections], "Collateral collections")
        gross_pool_end = max(0.0, float(performing.sum() - prepayments.sum() - scheduled.sum()))
        debt_open = float(tranche_bal.sum())
        _finite([debt_open], "Opening tranche liabilities")
        oc_ratio_pre = gross_pool_end / debt_open if debt_open > 0 else 0.0
        oc_pass = oc_ratio_pre >= oc_trigger
        interest_due = tranche_bal * t.coupon.to_numpy()
        interest_cash = max(0.0, interest_collections - annual_servicing_fees)
        interest_paid = np.zeros(len(tranche_bal))
        # Sequential interest priority follows the same seniority ordering as the capital stack.
        for i in range(len(tranche_bal)):
            paid = min(float(interest_due[i]), interest_cash)
            interest_paid[i] = paid
            interest_cash -= paid
        reserve_used = min(reserve, max(0.0, float(interest_due.sum() - interest_paid.sum())))
        reserve -= reserve_used
        remaining_interest_shortfall = max(0.0, float(interest_due.sum() - interest_paid.sum()) - reserve_used)
        excess_spread = max(0.0, interest_cash)
        target_reserve = reserve_target_pct * gross_pool_end
        reserve_build = min(excess_spread, max(0.0, target_reserve - reserve))
        reserve += reserve_build
        excess_spread -= reserve_build
        trigger_breach = not oc_pass or remaining_interest_shortfall > 1e-8
        diverted_excess = excess_spread if trigger_breach else 0.0
        equity_excess = excess_spread - diverted_excess
        principal_available = principal_collections + diverted_excess
        # Realized collateral losses are allocated against opening tranche balances,
        # reverse seniority (equity first), before principal distributions.
        loss_remaining = float(credit_losses.sum())
        loss_allocations = np.zeros(len(tranche_bal))
        for i in range(len(tranche_bal) - 1, -1, -1):
            loss = min(tranche_bal[i], loss_remaining)
            tranche_bal[i] -= loss
            loss_allocations[i] = loss
            loss_remaining -= loss
        # Sequential-pay principal waterfall: senior-most remaining class amortizes first.
        principal_paid = []
        for i in range(len(tranche_bal)):
            paid = min(tranche_bal[i], principal_available)
            tranche_bal[i] -= paid
            principal_available -= paid
            principal_paid.append(paid)
        # Reserve is a separate enhancement account; no double-counted pool asset.
        pool_end = gross_pool_end
        debt_end = float(tranche_bal.sum())
        subordination = max(0.0, debt_end - tranche_bal[0]) / pool_end if pool_end > 0 else 0.0
        credit_enhancement = min(1.0, subordination + reserve / pool_end) if pool_end > 0 else 0.0
        _finite([reserve, debt_end, pool_end, subordination, credit_enhancement, equity_excess], "ABS waterfall outputs")
        for i, row in t.iterrows():
            tranche_rows.append({
                "year": year, "tranche": row.tranche,
                "opening_balance": float(tranche_bal[i] + principal_paid[i] + loss_allocations[i]),
                "interest_due": float(interest_due[i]), "interest_paid": float(interest_paid[i]),
                "principal_paid": float(principal_paid[i]), "loss_allocated": float(loss_allocations[i]),
                "closing_balance": float(tranche_bal[i]),
                "interest_shortfall": float(max(0.0, interest_due[i] - interest_paid[i])),
            })
        pool_rows.append({
            "year": year, "opening_pool": opening_pool, "defaults": float(defaults.sum()),
            "recoveries": float(recoveries.sum()), "credit_losses": float(credit_losses.sum()),
            "prepayments": float(prepayments.sum()), "scheduled_principal": float(scheduled.sum()),
            "interest_collections": interest_collections, "servicing_fees": float(annual_servicing_fees),
            "oc_ratio_pre_distribution": oc_ratio_pre, "oc_pass": bool(oc_pass),
            "trigger_breach": bool(trigger_breach), "reserve_open": reserve + reserve_used - reserve_build,
            "reserve_used": reserve_used, "reserve_build": reserve_build, "reserve_closing": reserve,
            "principal_distributed": float(sum(principal_paid)), "excess_spread_to_equity": equity_excess,
            "closing_pool": pool_end, "closing_notes": debt_end,
            "subordination_pct": subordination, "credit_enhancement_pct": credit_enhancement,
        })
        balances = np.maximum(performing - prepayments - scheduled, 0.0)
    pool_frame, tranche_frame = pd.DataFrame(pool_rows), pd.DataFrame(tranche_rows)
    numeric_pool = [c for c in pool_frame.columns if c not in ["year", "oc_pass", "trigger_breach"]]
    numeric_tranche = [c for c in tranche_frame.columns if c not in ["year", "tranche"]]
    _finite(pool_frame[numeric_pool].to_numpy(dtype=float), "ABS pool projection")
    _finite(tranche_frame[numeric_tranche].to_numpy(dtype=float), "ABS tranche projection")
    return pool_frame, tranche_frame, t


def abs_tranche_summary(cashflows: pd.DataFrame) -> pd.DataFrame:
    cols = ["tranche", "principal_repaid", "loss_allocated", "ending_balance", "WAL_years", "interest_paid", "interest_shortfall"]
    _validate_frame(cashflows, ["tranche", "year", "principal_paid", "loss_allocated", "closing_balance", "interest_paid", "interest_shortfall"], "Tranche cashflows")
    if cashflows.empty:
        return pd.DataFrame(columns=cols)
    d = cashflows.copy()
    _numeric(d, ["year", "principal_paid", "loss_allocated", "closing_balance", "interest_paid", "interest_shortfall"], "Tranche cashflows", non_negative=True)
    if not np.isfinite(d[["year"]].to_numpy(dtype=float)).all() or (d["year"] % 1 != 0).any():
        raise ValueError("Cashflow years must be whole numbers.")
    rows = []
    for name, g in d.groupby("tranche", sort=False):
        principal = float(g.principal_paid.sum())
        wal = float((g.year * g.principal_paid).sum() / principal) if principal > 0 else np.nan
        rows.append({"tranche": name, "principal_repaid": principal, "loss_allocated": float(g.loss_allocated.sum()),
                     "ending_balance": float(g.closing_balance.iloc[-1]), "WAL_years": wal,
                     "interest_paid": float(g.interest_paid.sum()), "interest_shortfall": float(g.interest_shortfall.sum())})
    result = pd.DataFrame(rows)
    _finite(result[["principal_repaid", "loss_allocated", "ending_balance", "interest_paid", "interest_shortfall"]].to_numpy(dtype=float), "ABS tranche summary")
    return result
