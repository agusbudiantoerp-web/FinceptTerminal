from __future__ import annotations

import numpy as np
import pandas as pd


def validate_discount_curve(curve):
    frame = pd.DataFrame(curve).copy()
    if not {"tenor_years", "zero_rate"}.issubset(frame.columns):
        raise ValueError("Curve requires tenor_years and zero_rate.")
    frame = frame[["tenor_years", "zero_rate"]].apply(pd.to_numeric, errors="coerce")
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Curve nodes must be finite.")
    frame = frame.sort_values("tenor_years").reset_index(drop=True)
    if len(frame) < 2 or (frame.tenor_years <= 0).any() or frame.tenor_years.duplicated().any():
        raise ValueError("Curve requires at least two unique positive tenors.")
    if (frame.zero_rate <= -1).any():
        raise ValueError("Continuously compounded zero rates must exceed -100%.")
    return frame


def _discount_factors(curve, times, parallel_bump=0.0):
    frame = validate_discount_curve(curve)
    rates = np.interp(np.asarray(times, dtype=float), frame.tenor_years,
                      frame.zero_rate + float(parallel_bump))
    return np.exp(-rates * np.asarray(times, dtype=float))


def _payment_schedule(start_date, end_date, frequency):
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    if end <= start:
        raise ValueError("Swap maturity must be after effective date.")
    if frequency not in (1, 2, 4, 12):
        raise ValueError("Payment frequency must be 1, 2, 4 or 12.")
    months = 12 // frequency
    dates = []
    d = start
    while d < end:
        nxt = d + pd.DateOffset(months=months)
        if nxt > end:
            nxt = end
        dates.append(nxt)
        d = nxt
    prev = [start] + dates[:-1]
    accruals = np.array([(b-a).days / 365.0 for a, b in zip(prev, dates)], dtype=float)
    return dates, prev, accruals


def price_vanilla_swap(curve, valuation_date, effective_date, maturity_date, notional,
                       fixed_rate, frequency=2, direction="PAY_FIXED", bump_bps=1.0):
    frame = validate_discount_curve(curve)
    valuation = pd.Timestamp(valuation_date).normalize()
    effective = pd.Timestamp(effective_date).normalize()
    maturity = pd.Timestamp(maturity_date).normalize()
    n = float(notional)
    k = float(fixed_rate)
    bump = float(bump_bps) / 10000.0
    if not np.isfinite([n, k, bump]).all() or n <= 0 or k < 0 or bump <= 0:
        raise ValueError("Notional must be positive; fixed rate non-negative; bump positive.")
    if effective < valuation or maturity <= effective:
        raise ValueError("Require valuation <= effective < maturity.")
    if direction not in ("PAY_FIXED", "RECEIVE_FIXED"):
        raise ValueError("Direction must be PAY_FIXED or RECEIVE_FIXED.")
    dates, prev, accruals = _payment_schedule(effective, maturity, int(frequency))
    times = np.array([(d-valuation).days / 365.0 for d in dates], dtype=float)
    start_time = (effective-valuation).days / 365.0
    if np.any(times <= 0) or start_time < 0:
        raise ValueError("All cashflow dates must be after valuation.")
    dfs = _discount_factors(frame, times)
    df_start = float(_discount_factors(frame, [start_time])[0]) if start_time > 0 else 1.0
    df_end = float(dfs[-1])
    annuity = float(np.sum(accruals * dfs))
    float_leg_pv = n * (df_start - df_end)
    fixed_leg_pv = n * k * annuity
    par_rate = (float_leg_pv / (n * annuity)) if annuity > 0 else np.nan
    payer_npv = float_leg_pv - fixed_leg_pv
    npv = payer_npv if direction == "PAY_FIXED" else -payer_npv
    up = _discount_factors(frame, times, bump)
    up_start = float(_discount_factors(frame, [start_time], bump)[0]) if start_time > 0 else 1.0
    up_float = n * (up_start - float(up[-1]))
    up_fixed = n * k * float(np.sum(accruals * up))
    up_payer = up_float - up_fixed
    down = _discount_factors(frame, times, -bump)
    down_start = float(_discount_factors(frame, [start_time], -bump)[0]) if start_time > 0 else 1.0
    down_float = n * (down_start - float(down[-1]))
    down_fixed = n * k * float(np.sum(accruals * down))
    down_payer = down_float - down_fixed
    up_npv = up_payer if direction == "PAY_FIXED" else -up_payer
    down_npv = down_payer if direction == "PAY_FIXED" else -down_payer
    dv01 = (down_npv - up_npv) / 2.0
    rows = pd.DataFrame({
        "payment_date": dates, "accrual_years": accruals, "year_fraction_from_valuation": times,
        "discount_factor": dfs, "fixed_cashflow": n*k*accruals,
    })
    return rows, {
        "notional": n, "par_swap_rate": float(par_rate), "contract_fixed_rate": k,
        "fixed_leg_pv": float(fixed_leg_pv), "floating_leg_pv": float(float_leg_pv),
        "npv": float(npv), "direction": direction, "parallel_curve_dv01": float(dv01),
        "parallel_up_100bp_npv": float((n*(float(_discount_factors(frame,times,0.01)[-1])*-1 + (df_start if start_time==0 else float(_discount_factors(frame,[start_time],0.01)[0]))) - n*k*float(np.sum(accruals*_discount_factors(frame,times,0.01)))) if False else np.nan),
        "annuity": annuity, "maturity_years": float((maturity-valuation).days/365.0),
    }


def swap_curve_scenarios(curve, valuation_date, effective_date, maturity_date, notional,
                         fixed_rate, frequency=2, direction="PAY_FIXED", shocks_bps=(-100,-50,50,100)):
    rows = []
    for shock in shocks_bps:
        shocked = validate_discount_curve(curve).copy()
        shocked["zero_rate"] += float(shock)/10000.0
        _, metrics = price_vanilla_swap(shocked, valuation_date, effective_date, maturity_date,
                                        notional, fixed_rate, frequency, direction)
        rows.append({"parallel_shock_bps": float(shock), "npv": metrics["npv"],
                     "par_swap_rate": metrics["par_swap_rate"], "dv01": metrics["parallel_curve_dv01"]})
    return pd.DataFrame(rows)
