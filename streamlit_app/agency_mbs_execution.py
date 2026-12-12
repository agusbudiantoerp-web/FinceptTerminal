"""Agency MBS TBA, dollar-roll and specified-pool execution analytics."""
from __future__ import annotations
import numpy as np
import pandas as pd

def _finite(values):
    if not all(np.isfinite(float(v)) for v in values): raise ValueError("Inputs must be finite.")
def dollar_roll(front_price: float, back_price: float, coupon_pct: float, days: int=30,
                annual_funding_pct: float=5.0, monthly_carry_per_100: float=0.0,
                transaction_cost_per_100: float=0.0) -> dict:
    _finite([front_price,back_price,coupon_pct,days,annual_funding_pct,monthly_carry_per_100,transaction_cost_per_100])
    if front_price<=0 or back_price<=0 or not 1<=days<=180: raise ValueError("Prices must be positive and days 1–180.")
    if coupon_pct<0 or annual_funding_pct<0 or transaction_cost_per_100<0: raise ValueError("Rates and costs cannot be negative.")
    # Financing implied by selling the near month and buying the deferred month.
    price_drop=front_price-back_price
    coupon_carry=100*coupon_pct/100*days/360
    funding=front_price*annual_funding_pct/100*days/360
    carry=monthly_carry_per_100*days/30
    net_drop=price_drop-coupon_carry+funding+carry+transaction_cost_per_100
    implied_funding=(price_drop-coupon_carry+carry+transaction_cost_per_100)/front_price*360/days*100
    return {"front_price":front_price,"back_price":back_price,"price_drop":price_drop,"coupon_carry":coupon_carry,
            "funding_cost":funding,"other_carry":carry,"transaction_cost":transaction_cost_per_100,
            "net_roll_cost_per_100":net_drop,"implied_funding_rate_pct":implied_funding,
            "annualized_net_roll_cost_pct":net_drop/front_price*360/days*100}

def specified_pool_analysis(pools: pd.DataFrame, tba_price: float, face_amount: float=1_000_000) -> pd.DataFrame:
    required=["pool_id","price","wam_months","wala_months","loan_count","upb"]
    missing=[x for x in required if x not in pools]
    if missing: raise ValueError("Missing columns: "+", ".join(missing))
    d=pools.copy()
    for c in ["price","wam_months","wala_months","loan_count","upb"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    if d[required[1:]].isna().any().any() or (d[["price","loan_count","upb"]]<=0).any().any(): raise ValueError("Pool price, loan count and UPB must be positive and numeric.")
    _finite([tba_price,face_amount])
    if tba_price<=0 or face_amount<=0: raise ValueError("TBA price and face amount must be positive.")
    d["payup_points"]=d.price-tba_price
    d["payup_dollars"]=d.payup_points/100*face_amount
    d["average_loan_size"]=d.upb/d.loan_count
    d["premium_pct_of_tba"]=d.payup_points/tba_price*100
    return d.sort_values("payup_points").reset_index(drop=True)

def tba_settlement_check(trades: pd.DataFrame) -> pd.DataFrame:
    required=["trade_id","side","face","price","settlement_date","coupon_pct","agency"]
    missing=[x for x in required if x not in trades]
    if missing: raise ValueError("Missing columns: "+", ".join(missing))
    d=trades.copy()
    d["face"]=pd.to_numeric(d.face,errors="coerce"); d["price"]=pd.to_numeric(d.price,errors="coerce")
    if d[["face","price"]].isna().any().any() or (d[["face","price"]]<=0).any().any(): raise ValueError("Face and price must be positive.")
    d["side"]=d.side.astype(str).str.upper()
    if not d.side.isin(["BUY","SELL"]).all(): raise ValueError("Side must be BUY or SELL.")
    d["net_dollar"]=d.face*d.price/100*np.where(d.side.eq("BUY"),-1,1)
    d["settlement_date"]=pd.to_datetime(d.settlement_date,errors="coerce")
    if d.settlement_date.isna().any(): raise ValueError("Settlement dates must be valid.")
    d["settlement_month"]=d.settlement_date.dt.to_period("M").astype(str)
    return d

def sample_pools():
    return pd.DataFrame([
      {"pool_id":"POOL-A","price":101.25,"wam_months":310,"wala_months":24,"loan_count":420,"upb":105000000},
      {"pool_id":"POOL-B","price":102.10,"wam_months":286,"wala_months":48,"loan_count":350,"upb":87000000},
      {"pool_id":"POOL-C","price":100.90,"wam_months":330,"wala_months":12,"loan_count":510,"upb":128000000}])
