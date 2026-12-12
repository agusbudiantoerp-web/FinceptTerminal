from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _pdf(x: float) -> float:
    return math.exp(-0.5 * float(x) ** 2) / math.sqrt(2.0 * math.pi)


def _validate(S, K, T, r, q, sigma):
    vals = np.asarray([S, K, T, r, q, sigma], dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("All pricing inputs must be finite.")
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("Spot, strike, maturity and volatility must be positive.")


def black_scholes_price(S, K, T, r, q, sigma, option_type="CALL"):
    _validate(S, K, T, r, q, sigma)
    kind = str(option_type).upper()
    if kind not in ("CALL", "PUT"):
        raise ValueError("option_type must be CALL or PUT.")
    root_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * root_t)
    d2 = d1 - sigma * root_t
    if kind == "CALL":
        return S * math.exp(-q*T) * _cdf(d1) - K * math.exp(-r*T) * _cdf(d2)
    return K * math.exp(-r*T) * _cdf(-d2) - S * math.exp(-q*T) * _cdf(-d1)


def black_scholes_greeks(S, K, T, r, q, sigma, option_type="CALL"):
    price = black_scholes_price(S, K, T, r, q, sigma, option_type)
    kind = str(option_type).upper()
    root_t = math.sqrt(T)
    d1 = (math.log(S/K) + (r-q+0.5*sigma*sigma)*T)/(sigma*root_t)
    d2 = d1-sigma*root_t
    discount_q, discount_r = math.exp(-q*T), math.exp(-r*T)
    gamma = discount_q*_pdf(d1)/(S*sigma*root_t)
    vega = S*discount_q*_pdf(d1)*root_t
    if kind == "CALL":
        delta = discount_q*_cdf(d1)
        theta = -(S*discount_q*_pdf(d1)*sigma)/(2*root_t) - r*K*discount_r*_cdf(d2) + q*S*discount_q*_cdf(d1)
        rho = K*T*discount_r*_cdf(d2)
    else:
        delta = discount_q*(_cdf(d1)-1.0)
        theta = -(S*discount_q*_pdf(d1)*sigma)/(2*root_t) + r*K*discount_r*_cdf(-d2) - q*S*discount_q*_cdf(-d1)
        rho = -K*T*discount_r*_cdf(-d2)
    return {"price": float(price), "delta": float(delta), "gamma": float(gamma),
            "vega": float(vega), "theta_per_year": float(theta), "rho": float(rho)}


def implied_volatility(market_price, S, K, T, r, q, option_type="CALL", tolerance=1e-8, max_iter=200):
    target = float(market_price)
    if not np.isfinite(target) or target < 0:
        raise ValueError("Market option price must be finite and non-negative.")
    _validate(S, K, T, r, q, 0.2)
    kind = str(option_type).upper()
    if kind not in ("CALL", "PUT"):
        raise ValueError("option_type must be CALL or PUT.")
    disc_s, disc_k = S*math.exp(-q*T), K*math.exp(-r*T)
    intrinsic = max(disc_s-disc_k, 0.0) if kind == "CALL" else max(disc_k-disc_s, 0.0)
    if target < intrinsic - tolerance:
        raise ValueError("Market price is below discounted intrinsic value.")
    lo, hi = 1e-6, 5.0
    p_lo = black_scholes_price(S,K,T,r,q,lo,kind)
    p_hi = black_scholes_price(S,K,T,r,q,hi,kind)
    if target < p_lo-tolerance or target > p_hi+tolerance:
        raise ValueError("Market price is outside the supported implied-volatility range (0–500%).")
    for _ in range(max_iter):
        mid = (lo+hi)/2
        value = black_scholes_price(S,K,T,r,q,mid,kind)
        if abs(value-target) <= tolerance:
            return float(mid)
        if value < target:
            lo = mid
        else:
            hi = mid
    return float((lo+hi)/2)


def option_scenario_grid(S, K, T, r, q, sigma, option_type="CALL",
                         spot_shocks=(-0.2,-0.1,0.0,0.1,0.2),
                         vol_shocks=(-0.1,0.0,0.1), day_steps=(0,7,30)):
    base = black_scholes_price(S,K,T,r,q,sigma,option_type)
    rows = []
    for ds in spot_shocks:
        for dv in vol_shocks:
            for days in day_steps:
                shocked_t = T-float(days)/365.0
                if shocked_t <= 0:
                    shocked_price = max((S*(1+ds)-K),0.0) if str(option_type).upper()=="CALL" else max(K-S*(1+ds),0.0)
                else:
                    shocked_price = black_scholes_price(S*(1+ds),K,shocked_t,r,q,max(0.001,sigma+dv),option_type)
                rows.append({"spot_shock_pct":float(ds)*100,"vol_shock_points":float(dv)*100,
                             "days_elapsed":int(days),"option_price":float(shocked_price),
                             "pnl_per_share":float(shocked_price-base)})
    return pd.DataFrame(rows)


def aggregate_option_portfolio(positions):
    frame = pd.DataFrame(positions).copy()
    required = {"option_type","side","quantity","multiplier","spot","strike","maturity_years",
                "risk_free_rate","dividend_yield","implied_volatility"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Positions require columns: {', '.join(sorted(required))}.")
    results = []
    for row in frame.to_dict("records"):
        side = str(row["side"]).upper()
        if side not in ("LONG","SHORT"):
            raise ValueError("Position side must be LONG or SHORT.")
        qty, mult = float(row["quantity"]), float(row["multiplier"])
        if not np.isfinite([qty,mult]).all() or qty <= 0 or mult <= 0:
            raise ValueError("Quantity and multiplier must be finite and positive.")
        g = black_scholes_greeks(row["spot"],row["strike"],row["maturity_years"],
                                 row["risk_free_rate"],row["dividend_yield"],
                                 row["implied_volatility"],row["option_type"])
        sign = 1.0 if side=="LONG" else -1.0
        scale = sign*qty*mult
        results.append({"position_value":scale*g["price"],"delta_exposure":scale*g["delta"],
                        "gamma_exposure":scale*g["gamma"],"vega_exposure":scale*g["vega"],
                        "theta_exposure_per_year":scale*g["theta_per_year"],"rho_exposure":scale*g["rho"]})
    detail = pd.DataFrame(results)
    totals = {col:float(detail[col].sum()) for col in detail.columns}
    return detail, totals
