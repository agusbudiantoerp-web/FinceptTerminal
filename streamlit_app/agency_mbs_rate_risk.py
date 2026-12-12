"""Agency MBS rate risk, refinance-sensitive prepayment, effective duration/convexity and OAS analytics."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

def _cashflows(upb,wac_pct,wam,age,market_mortgage_pct,psa_speed,rate_incentive_beta,rate_shock_bp=0.0,spread_bp=0.0):
    if upb<=0 or wam<1 or age<0: raise ValueError("Invalid pool amount, term or age.")
    if not all(np.isfinite(float(x)) for x in [upb,wac_pct,market_mortgage_pct,psa_speed,rate_incentive_beta,rate_shock_bp,spread_bp]): raise ValueError("Inputs must be finite.")
    if wac_pct<0 or market_mortgage_pct<0 or not 0<=psa_speed<=1000 or rate_incentive_beta<0: raise ValueError("Invalid rate or prepayment assumptions.")
    bal=float(upb); coupon=wac_pct/1200; rows=[]
    for m in range(1,int(wam)+1):
        age_m=age+m-1
        base_cpr=min(6.0,age_m*.2)*psa_speed/100
        market=market_mortgage_pct+rate_shock_bp/100
        incentive=max(-2.0,min(5.0,(wac_pct-market)))
        cpr=max(0.0,min(100.0,base_cpr*math.exp(rate_incentive_beta*incentive)))
        smm=1-(1-cpr/100)**(1/12)
        rem=int(wam)-m+1
        payment=bal*coupon/(1-(1+coupon)**(-rem)) if coupon>0 else bal/rem
        interest=bal*coupon
        sched=min(bal,max(0,payment-interest))
        prepay=max(0,bal-sched)*smm
        end=max(0,bal-sched-prepay)
        rows.append({"month":m,"opening_upb":bal,"interest":interest,"scheduled_principal":sched,"prepayment":prepay,"total_cashflow":interest+sched+prepay,"ending_upb":end,"cpr_pct":cpr})
        bal=end
        if bal<1e-8: break
    return pd.DataFrame(rows)

def price_pool(upb,wac_pct,wam_months,age_months,market_mortgage_pct,discount_rate_pct,
               psa_speed=100.0,rate_incentive_beta=.35,rate_shock_bp=0.0,spread_bp=0.0):
    cf=_cashflows(upb,wac_pct,wam_months,age_months,market_mortgage_pct,psa_speed,rate_incentive_beta,rate_shock_bp,spread_bp)
    monthly=(discount_rate_pct+rate_shock_bp/100+spread_bp/100)/1200
    if monthly<=-1: raise ValueError("Discount rate plus spread is below the monthly compounding floor.")
    t=np.arange(1,len(cf)+1)
    pv=float(np.sum(cf.total_cashflow.to_numpy()/((1+monthly)**t)))
    return pv,cf

def effective_risk(upb,wac_pct,wam_months,age_months,market_mortgage_pct,discount_rate_pct,
                   psa_speed=100.0,rate_incentive_beta=.35,shock_bp=25.0,spread_bp=0.0):
    if shock_bp<=0: raise ValueError("Rate shock must be positive.")
    base,_=price_pool(upb,wac_pct,wam_months,age_months,market_mortgage_pct,discount_rate_pct,psa_speed,rate_incentive_beta,0,spread_bp)
    up,_=price_pool(upb,wac_pct,wam_months,age_months,market_mortgage_pct,discount_rate_pct,psa_speed,rate_incentive_beta,shock_bp,spread_bp)
    dn,_=price_pool(upb,wac_pct,wam_months,age_months,market_mortgage_pct,discount_rate_pct,psa_speed,rate_incentive_beta,-shock_bp,spread_bp)
    dy=shock_bp/10000
    duration=(dn-up)/(2*base*dy)
    convexity=(up+dn-2*base)/(base*dy*dy)
    return {"base_price":base,"up_rate_price":up,"down_rate_price":dn,"effective_duration":duration,"effective_convexity":convexity,
            "price_change_up_pct":(up/base-1)*100,"price_change_down_pct":(dn/base-1)*100}

def solve_oas(target_price,upb,wac_pct,wam_months,age_months,market_mortgage_pct,discount_rate_pct,
              psa_speed=100.0,rate_incentive_beta=.35,low_bp=-5000,high_bp=5000,tolerance=1e-7):
    if not np.isfinite(float(target_price)) or target_price<=0: raise ValueError("Target price must be positive.")
    lo=float(low_bp); hi=float(high_bp)
    if lo>=hi: raise ValueError("OAS lower bound must be below upper bound.")
    def f(x): return price_pool(upb,wac_pct,wam_months,age_months,market_mortgage_pct,discount_rate_pct,psa_speed,rate_incentive_beta,0,x)[0]-target_price
    flo=f(lo); fhi=f(hi)
    if flo*fhi>0: raise ValueError("Target price is not bracketed by the selected OAS search bounds.")
    for _ in range(120):
        mid=(lo+hi)/2; fm=f(mid)
        if abs(fm)<tolerance or hi-lo<1e-6: return mid
        if flo*fm<=0: hi=mid
        else: lo=mid; flo=fm
    return (lo+hi)/2
