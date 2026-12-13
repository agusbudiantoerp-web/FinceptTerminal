"""Agency MBS rate risk, refinance-sensitive prepayment, effective duration/convexity and OAS analytics."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _finite(value, name: str, *, minimum=None, maximum=None) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return number


def _whole(value, name: str, minimum: int, maximum: int) -> int:
    number = _finite(value, name, minimum=minimum, maximum=maximum)
    if not number.is_integer():
        raise ValueError(f"{name} must be a whole number.")
    return int(number)


def _cashflows(upb, wac_pct, wam, age, market_mortgage_pct, psa_speed,
               rate_incentive_beta, rate_shock_bp=0.0, spread_bp=0.0):
    upb = _finite(upb, "UPB", minimum=1e-12)
    wac_pct = _finite(wac_pct, "WAC", minimum=0, maximum=100)
    wam = _whole(wam, "WAM", 1, 600)
    age = _whole(age, "Pool age", 0, 1200)
    market_mortgage_pct = _finite(market_mortgage_pct, "Market mortgage rate", minimum=0, maximum=100)
    psa_speed = _finite(psa_speed, "PSA speed", minimum=0, maximum=1000)
    rate_incentive_beta = _finite(rate_incentive_beta, "Rate incentive beta", minimum=0, maximum=20)
    rate_shock_bp = _finite(rate_shock_bp, "Rate shock")
    spread_bp = _finite(spread_bp, "Spread")
    bal = upb
    coupon = wac_pct / 1200
    rows = []
    for m in range(1, wam + 1):
        age_m = age + m - 1
        base_cpr = min(6.0, age_m * .2) * psa_speed / 100
        market = market_mortgage_pct + rate_shock_bp / 100
        incentive = max(-2.0, min(5.0, wac_pct - market))
        exponent = rate_incentive_beta * incentive
        if exponent > 700:
            raise ValueError("Prepayment incentive exponent is outside the safe numeric range.")
        cpr = max(0.0, min(100.0, base_cpr * math.exp(exponent)))
        smm = 1 - (1 - cpr / 100) ** (1 / 12)
        rem = wam - m + 1
        payment = bal * coupon / (1 - (1 + coupon) ** (-rem)) if coupon > 0 else bal / rem
        interest = bal * coupon
        scheduled = min(bal, max(0.0, payment - interest))
        prepay = max(0.0, bal - scheduled) * smm
        end = max(0.0, bal - scheduled - prepay)
        vals = [bal, interest, scheduled, prepay, end, cpr]
        if not np.isfinite(vals).all():
            raise ValueError("Agency MBS cashflow calculation overflowed.")
        rows.append({"month": m, "opening_upb": bal, "interest": interest,
                     "scheduled_principal": scheduled, "prepayment": prepay,
                     "total_cashflow": interest + scheduled + prepay,
                     "ending_upb": end, "cpr_pct": cpr})
        bal = end
        if bal < 1e-8:
            break
    result = pd.DataFrame(rows)
    if not result.empty and not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Agency MBS cashflows contain non-finite outputs.")
    return result


def price_pool(upb, wac_pct, wam_months, age_months, market_mortgage_pct, discount_rate_pct,
               psa_speed=100.0, rate_incentive_beta=.35, rate_shock_bp=0.0, spread_bp=0.0):
    discount_rate_pct = _finite(discount_rate_pct, "Discount rate", minimum=-100, maximum=1000)
    cf = _cashflows(upb, wac_pct, wam_months, age_months, market_mortgage_pct,
                    psa_speed, rate_incentive_beta, rate_shock_bp, spread_bp)
    monthly = (discount_rate_pct + rate_shock_bp / 100 + spread_bp / 100) / 1200
    if monthly <= -1:
        raise ValueError("Discount rate plus spread is below the monthly compounding floor.")
    t = np.arange(1, len(cf) + 1, dtype=float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        pv = float(np.sum(cf.total_cashflow.to_numpy(dtype=float) / ((1 + monthly) ** t)))
    if not math.isfinite(pv) or pv <= 0:
        raise ValueError("Agency MBS present value is non-finite or non-positive.")
    return pv, cf


def effective_risk(upb, wac_pct, wam_months, age_months, market_mortgage_pct, discount_rate_pct,
                   psa_speed=100.0, rate_incentive_beta=.35, shock_bp=25.0, spread_bp=0.0):
    shock_bp = _finite(shock_bp, "Rate shock", minimum=1e-9, maximum=5000)
    spread_bp = _finite(spread_bp, "Spread")
    base, _ = price_pool(upb, wac_pct, wam_months, age_months, market_mortgage_pct,
                         discount_rate_pct, psa_speed, rate_incentive_beta, 0, spread_bp)
    up, _ = price_pool(upb, wac_pct, wam_months, age_months, market_mortgage_pct,
                       discount_rate_pct, psa_speed, rate_incentive_beta, shock_bp, spread_bp)
    down, _ = price_pool(upb, wac_pct, wam_months, age_months, market_mortgage_pct,
                         discount_rate_pct, psa_speed, rate_incentive_beta, -shock_bp, spread_bp)
    dy = shock_bp / 10000
    duration = (down - up) / (2 * base * dy)
    convexity = (up + down - 2 * base) / (base * dy * dy)
    result = {"base_price": base, "up_rate_price": up, "down_rate_price": down,
              "effective_duration": duration, "effective_convexity": convexity,
              "price_change_up_pct": (up / base - 1) * 100,
              "price_change_down_pct": (down / base - 1) * 100}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Agency MBS effective risk calculation overflowed.")
    return result


def solve_oas(target_price, upb, wac_pct, wam_months, age_months, market_mortgage_pct,
              discount_rate_pct, psa_speed=100.0, rate_incentive_beta=.35,
              low_bp=-5000, high_bp=5000, tolerance=1e-7):
    target_price = _finite(target_price, "Target price", minimum=1e-12)
    lo = _finite(low_bp, "OAS lower bound")
    hi = _finite(high_bp, "OAS upper bound")
    tolerance = _finite(tolerance, "OAS tolerance", minimum=1e-12, maximum=1.0)
    if lo >= hi:
        raise ValueError("OAS lower bound must be below upper bound.")
    if hi - lo > 50000:
        raise ValueError("OAS search interval is too wide.")
    def objective(x):
        return price_pool(upb, wac_pct, wam_months, age_months, market_mortgage_pct,
                          discount_rate_pct, psa_speed, rate_incentive_beta, 0, x)[0] - target_price
    flo = objective(lo)
    fhi = objective(hi)
    if not math.isfinite(flo) or not math.isfinite(fhi) or flo * fhi > 0:
        raise ValueError("Target price is not bracketed by the selected OAS search bounds.")
    for _ in range(160):
        mid = (lo + hi) / 2
        fm = objective(mid)
        if not math.isfinite(fm):
            raise ValueError("OAS solver encountered a non-finite objective.")
        if abs(fm) < tolerance or hi - lo < 1e-6:
            return mid
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return (lo + hi) / 2
