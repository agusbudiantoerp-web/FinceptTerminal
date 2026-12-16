"""Agency MBS TBA, dollar-roll and specified-pool execution analytics."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _num(value, name, minimum=None, maximum=None):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and x < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and x > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return x


def _whole(value, name, minimum, maximum):
    x = _num(value, name, minimum, maximum)
    if not x.is_integer():
        raise ValueError(f"{name} must be a whole number.")
    return int(x)


def _df(frame, name):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name} must be a DataFrame.")
    if frame.columns.duplicated().any():
        raise ValueError(f"{name} contains duplicate columns.")
    return frame.copy()


def _numeric_columns(frame, columns, name):
    for col in columns:
        if frame[col].map(lambda v: isinstance(v, (bool, np.bool_))).any():
            raise ValueError(f"{name} column {col} cannot contain booleans.")
        vals = pd.to_numeric(frame[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=float)).all():
            raise ValueError(f"{name} column {col} must contain finite numeric values.")


def dollar_roll(front_price: float, back_price: float, coupon_pct: float, days: int=30,
                annual_funding_pct: float=5.0, monthly_carry_per_100: float=0.0,
                transaction_cost_per_100: float=0.0) -> dict:
    front_price = _num(front_price, "Front price", 1e-12)
    back_price = _num(back_price, "Back price", 1e-12)
    coupon_pct = _num(coupon_pct, "Coupon", 0, 100)
    days = _whole(days, "Roll days", 1, 180)
    annual_funding_pct = _num(annual_funding_pct, "Funding rate", 0, 1000)
    monthly_carry_per_100 = _num(monthly_carry_per_100, "Monthly carry")
    transaction_cost_per_100 = _num(transaction_cost_per_100, "Transaction cost", 0, 1000)
    price_drop = front_price - back_price
    coupon_carry = coupon_pct * days / 360
    funding = front_price * annual_funding_pct / 100 * days / 360
    carry = monthly_carry_per_100 * days / 30
    net_drop = price_drop - coupon_carry + funding + carry + transaction_cost_per_100
    implied_funding = -(price_drop - coupon_carry + carry + transaction_cost_per_100) / front_price * 360 / days * 100
    result = {"front_price": front_price, "back_price": back_price, "price_drop": price_drop,
              "coupon_carry": coupon_carry, "funding_cost": funding, "other_carry": carry,
              "transaction_cost": transaction_cost_per_100, "net_roll_cost_per_100": net_drop,
              "implied_funding_rate_pct": implied_funding,
              "annualized_net_roll_cost_pct": net_drop / front_price * 360 / days * 100}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Dollar-roll calculation overflowed.")
    return result


def specified_pool_analysis(pools: pd.DataFrame, tba_price: float, face_amount: float=1_000_000) -> pd.DataFrame:
    d = _df(pools, "Specified-pool tape")
    required = ["pool_id", "price", "wam_months", "wala_months", "loan_count", "upb"]
    missing = [x for x in required if x not in d.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    d = d[required].copy()
    d["pool_id"] = d.pool_id.astype("string").str.strip()
    if d.empty or d.pool_id.isna().any() or d.pool_id.eq("").any() or d.pool_id.duplicated().any():
        raise ValueError("Pool IDs must be unique and non-empty.")
    _numeric_columns(d, required[1:], "Specified-pool tape")
    for c in required[1:]:
        d[c] = pd.to_numeric(d[c], errors="raise").astype(float)
    if (d[["price", "upb"]] <= 0).any().any():
        raise ValueError("Pool price and UPB must be positive.")
    if (d[["wam_months", "wala_months", "loan_count"]] < 0).any().any():
        raise ValueError("WAM, WALA and loan count cannot be negative.")
    if (d.loan_count < 1).any() or (d.wam_months < 1).any():
        raise ValueError("Loan count and WAM must be positive.")
    d["wam_months"] = [_whole(x, "WAM months", 1, 600) for x in d.wam_months]
    d["wala_months"] = [_whole(x, "WALA months", 0, 1200) for x in d.wala_months]
    d["loan_count"] = [_whole(x, "Loan count", 1, 10_000_000) for x in d.loan_count]
    tba_price = _num(tba_price, "TBA price", 1e-12)
    face_amount = _num(face_amount, "Face amount", 1e-12)
    d["payup_points"] = d.price - tba_price
    d["payup_dollars"] = d.payup_points / 100 * face_amount
    d["average_loan_size"] = d.upb / d.loan_count
    d["premium_pct_of_tba"] = d.payup_points / tba_price * 100
    if not np.isfinite(d.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Specified-pool derived analytics overflowed.")
    return d.sort_values("payup_points").reset_index(drop=True)


def tba_settlement_check(trades: pd.DataFrame) -> pd.DataFrame:
    d = _df(trades, "TBA trade blotter")
    required = ["trade_id", "side", "face", "price", "settlement_date", "coupon_pct", "agency"]
    missing = [x for x in required if x not in d.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    d = d[required].copy()
    for col in ["trade_id", "agency"]:
        d[col] = d[col].astype("string").str.strip()
        if d[col].isna().any() or d[col].eq("").any():
            raise ValueError(f"{col} values must be non-empty.")
    if d.trade_id.duplicated().any():
        raise ValueError("Trade IDs must be unique.")
    d["side"] = d.side.astype("string").str.strip().str.upper()
    if d.side.isna().any() or not d.side.isin(["BUY", "SELL"]).all():
        raise ValueError("Side must be BUY or SELL.")
    _numeric_columns(d, ["face", "price", "coupon_pct"], "TBA trade blotter")
    for c in ["face", "price", "coupon_pct"]:
        d[c] = pd.to_numeric(d[c], errors="raise").astype(float)
    if (d[["face", "price"]] <= 0).any().any() or (d.coupon_pct < 0).any():
        raise ValueError("Face and price must be positive; coupon cannot be negative.")
    d["net_dollar"] = d.face * d.price / 100 * np.where(d.side.eq("BUY"), -1, 1)
    if not np.isfinite(d.net_dollar.to_numpy(dtype=float)).all():
        raise ValueError("TBA net settlement amount overflowed.")
    d["settlement_date"] = pd.to_datetime(d.settlement_date, errors="coerce")
    if d.settlement_date.isna().any():
        raise ValueError("Settlement dates must be valid.")
    d["settlement_month"] = d.settlement_date.dt.to_period("M").astype(str)
    return d


def sample_pools():
    return pd.DataFrame([
      {"pool_id":"POOL-A","price":101.25,"wam_months":310,"wala_months":24,"loan_count":420,"upb":105000000},
      {"pool_id":"POOL-B","price":102.10,"wam_months":286,"wala_months":48,"loan_count":350,"upb":87000000},
      {"pool_id":"POOL-C","price":100.90,"wam_months":330,"wala_months":12,"loan_count":510,"upb":128000000}])
