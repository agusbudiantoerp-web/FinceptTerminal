from __future__ import annotations

import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_greeks(spot: float, strike: float, days: float, rate: float,
                         volatility: float, option_type: str) -> dict:
    """European option theoretical value and per-share Greeks; continuous dividend yield is zero."""
    if min(spot, strike, volatility) <= 0 or days < 0:
        raise ValueError("Spot, strike and volatility must be positive; days cannot be negative.")
    t=max(days/365.0,1e-8)
    sigma=volatility
    root=math.sqrt(t)
    d1=(math.log(spot/strike)+(rate+0.5*sigma*sigma)*t)/(sigma*root)
    d2=d1-sigma*root
    pdf=math.exp(-0.5*d1*d1)/math.sqrt(2*math.pi)
    call=spot*_norm_cdf(d1)-strike*math.exp(-rate*t)*_norm_cdf(d2)
    if option_type=="Call":
        price=call
        delta=_norm_cdf(d1)
        theta=-(spot*pdf*sigma/(2*root)+rate*strike*math.exp(-rate*t)*_norm_cdf(d2))/365
        rho=strike*t*math.exp(-rate*t)*_norm_cdf(d2)/100
    else:
        price=call-spot+strike*math.exp(-rate*t)
        delta=_norm_cdf(d1)-1
        theta=-(spot*pdf*sigma/(2*root)-rate*strike*math.exp(-rate*t)*_norm_cdf(-d2))/365
        rho=-strike*t*math.exp(-rate*t)*_norm_cdf(-d2)/100
    gamma=pdf/(spot*sigma*root)
    vega=spot*pdf*root/100
    return {"theoretical":price,"delta":delta,"gamma":gamma,"vega":vega,"theta_daily":theta,"rho_1pct":rho}


def exact_option_strategy_breakevens(legs: pd.DataFrame, multiplier: int = 100) -> list[float]:
    """Solve expiry payoff roots exactly on every piecewise-linear strike interval."""
    required = {"Type", "Side", "Quantity", "Strike", "Premium"}
    if legs.empty or not required.issubset(legs.columns):
        raise ValueError("Option legs require Type, Side, Quantity, Strike and Premium.")
    frame = legs.copy()
    for column in ("Quantity", "Strike", "Premium"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[list(required)].isna().any().any() or not np.isfinite(frame[list(required - {"Type", "Side"})].to_numpy(dtype=float)).all():
        raise ValueError("Option leg values must be finite.")
    if not frame["Type"].isin(["Call", "Put"]).all() or not frame["Side"].isin(["Long", "Short"]).all():
        raise ValueError("Option type or side is invalid.")
    if (frame["Quantity"] <= 0).any() or (frame["Strike"] <= 0).any() or (frame["Premium"] < 0).any():
        raise ValueError("Quantity and strike must be positive; premium cannot be negative.")
    if not isinstance(multiplier, (int, np.integer)) or multiplier <= 0:
        raise ValueError("Contract multiplier must be a positive integer.")

    signs = np.where(frame["Side"].eq("Long"), 1.0, -1.0)
    quantity = frame["Quantity"].to_numpy(dtype=float)
    strike = frame["Strike"].to_numpy(dtype=float)
    premium_cashflow = -float(np.sum(signs * quantity * frame["Premium"].to_numpy(dtype=float) * multiplier))
    strikes = sorted(set(strike.tolist()))
    knots = [0.0, *strikes]
    roots: list[float] = []

    def pnl(price: float) -> float:
        intrinsic = np.where(
            frame["Type"].eq("Call").to_numpy(),
            np.maximum(price - strike, 0.0),
            np.maximum(strike - price, 0.0),
        )
        value = float(np.sum(signs * quantity * intrinsic * multiplier) + premium_cashflow)
        if not np.isfinite(value):
            raise ValueError("Option payoff produced a non-finite value.")
        return value

    # Each interval between strikes is linear; one finite point in each interval
    # determines its slope, while endpoints capture exact roots at strike kinks.
    boundaries = knots + [float("inf")]
    for index, left in enumerate(knots):
        right = boundaries[index + 1]
        left_value = pnl(left)
        if abs(left_value) <= 1e-9:
            roots.append(left)
        probe = left + 1.0 if np.isinf(right) else (left + right) / 2.0
        probe_value = pnl(probe)
        slope = (probe_value - left_value) / (probe - left) if probe != left else 0.0
        if abs(slope) > 1e-12:
            root = left - left_value / slope
            if root >= left - 1e-9 and (np.isinf(right) or root <= right + 1e-9):
                roots.append(max(0.0, float(root)))
    unique: list[float] = []
    for root in sorted(roots):
        if not unique or abs(root - unique[-1]) > 1e-7 * max(1.0, abs(root)):
            unique.append(root)
    return unique


def evaluate_option_strategy(spot: float, legs: pd.DataFrame, rate_pct: float=4.0,
                            multiplier: int=100, scan_low_pct: float=50,
                            scan_high_pct: float=150, points: int=401) -> dict:
    required={"Type","Side","Quantity","Strike","Premium","IV %","Expiry Days"}
    if not required.issubset(legs.columns) or legs.empty:
        raise ValueError("At least one complete option leg is required.")
    if not np.isfinite(spot) or spot<=0 or multiplier<=0:
        raise ValueError("Spot and contract multiplier must be positive.")
    if not 0<scan_low_pct<100<scan_high_pct<=500 or points<101:
        raise ValueError("Invalid payoff scan range.")
    frame=legs.copy()
    for col in ("Quantity","Strike","Premium","IV %","Expiry Days"):
        frame[col]=pd.to_numeric(frame[col],errors="coerce")
    if frame[list(required)].isna().any().any():
        raise ValueError("All option leg fields must be populated with valid values.")
    if not frame["Type"].isin(["Call","Put"]).all() or not frame["Side"].isin(["Long","Short"]).all():
        raise ValueError("Option type or side is invalid.")
    if (frame["Quantity"]<=0).any() or (frame["Strike"]<=0).any() or (frame["Premium"]<0).any():
        raise ValueError("Quantity and strike must be positive; premium cannot be negative.")
    if (frame["IV %"]<=0).any() or (frame["IV %"]>500).any() or (frame["Expiry Days"]<=0).any():
        raise ValueError("IV must be 0–500% and expiry days must be positive.")
    if frame["Expiry Days"].nunique()!=1:
        raise ValueError("This payoff model requires all legs to share one expiry.")
    signs=np.where(frame["Side"].eq("Long"),1.0,-1.0)
    qty=frame["Quantity"].to_numpy(dtype=float)
    strikes=frame["Strike"].to_numpy(dtype=float)
    premiums=frame["Premium"].to_numpy(dtype=float)
    costs=signs*qty*premiums*multiplier
    net_premium=float(costs.sum())
    days=float(frame["Expiry Days"].iloc[0])
    rate=rate_pct/100
    grid=np.linspace(spot*scan_low_pct/100,spot*scan_high_pct/100,points)
    payoff=np.zeros_like(grid)
    for i,row in frame.reset_index(drop=True).iterrows():
        intrinsic=np.maximum(grid-strikes[i],0) if row["Type"]=="Call" else np.maximum(strikes[i]-grid,0)
        payoff+=signs[i]*qty[i]*intrinsic*multiplier
    payoff+=-net_premium
    crossings = exact_option_strategy_breakevens(frame, multiplier)
    crossings = [value for value in crossings if grid[0] - 1e-9 <= value <= grid[-1] + 1e-9]
    net_greeks={k:0.0 for k in ("delta","gamma","vega","theta_daily","rho_1pct")}
    greek_rows=[]
    for i,row in frame.reset_index(drop=True).iterrows():
        g=black_scholes_greeks(spot,strikes[i],days,rate,float(row["IV %"])/100,row["Type"])
        scale=signs[i]*qty[i]*multiplier
        for key in net_greeks:
            net_greeks[key]+=g[key]*scale
        greek_rows.append({"Type":row["Type"],"Side":row["Side"],"Quantity":qty[i],
                           "Strike":strikes[i],"Premium":premiums[i],"IV %":row["IV %"],
                           "Theoretical Value":g["theoretical"],"Delta":g["delta"]*scale,
                           "Gamma":g["gamma"]*scale,"Vega per 1 vol point":g["vega"]*scale,
                           "Theta per day":g["theta_daily"]*scale,"Rho per 1%":g["rho_1pct"]*scale})
    return {"payoff":pd.DataFrame({"Underlying at Expiry":grid,"Profit / Loss":payoff}),
            "break_evens":crossings,"net_premium":net_premium,
            "max_profit_in_scan":float(payoff.max()),"max_loss_in_scan":float(payoff.min()),
            "greeks":net_greeks,"leg_greeks":pd.DataFrame(greek_rows),
            "expiry_days":days,"multiplier":multiplier}


def options_strategy_builder_page():
    st.title("OPTIONS STRATEGY BUILDER")
    st.caption("Multi-leg European option payoff, break-even and Black–Scholes Greeks. Bring your own option assumptions; no live option chain.")
    c1,c2,c3=st.columns(3)
    with c1: spot=st.number_input("Underlying spot",min_value=0.0001,value=100.0,format="%.4f",key="ulil_opt_spot")
    with c2: rate=st.number_input("Risk-free rate %",-10.0,50.0,4.0,0.25,key="ulil_opt_rate")
    with c3: multiplier=st.number_input("Contract multiplier",1,10000,100,key="ulil_opt_mult")
    defaults=pd.DataFrame([
        {"Type":"Call","Side":"Long","Quantity":1,"Strike":100.0,"Premium":5.0,"IV %":25.0,"Expiry Days":30},
        {"Type":"Call","Side":"Short","Quantity":1,"Strike":110.0,"Premium":2.0,"IV %":23.0,"Expiry Days":30},
    ])
    edited=st.data_editor(defaults,use_container_width=True,num_rows="dynamic",hide_index=True,
        column_config={"Type":st.column_config.SelectboxColumn(options=["Call","Put"],required=True),
                       "Side":st.column_config.SelectboxColumn(options=["Long","Short"],required=True),
                       "Quantity":st.column_config.NumberColumn(min_value=1,step=1),
                       "Strike":st.column_config.NumberColumn(min_value=0.0001),
                       "Premium":st.column_config.NumberColumn(min_value=0.0),
                       "IV %":st.column_config.NumberColumn(min_value=0.01,max_value=500.0),
                       "Expiry Days":st.column_config.NumberColumn(min_value=1,step=1)},key="ulil_options_legs")
    low,high=st.columns(2)
    with low: low_pct=st.number_input("Payoff scan lower bound (% spot)",1.0,99.0,50.0,1.0)
    with high: high_pct=st.number_input("Payoff scan upper bound (% spot)",101.0,500.0,150.0,1.0)
    if st.button("ANALYZE OPTION STRATEGY",type="primary",use_container_width=True):
        try:
            result=evaluate_option_strategy(float(spot),edited,float(rate),int(multiplier),float(low_pct),float(high_pct))
            st.session_state["ulil_options_result"]=result
        except (ValueError,TypeError,OverflowError) as exc:
            st.error(str(exc))
    result=st.session_state.get("ulil_options_result")
    if result:
        st.subheader("Strategy overview")
        metrics=[("Net premium / debit (+) or credit (-)",result["net_premium"]),
                 ("Best P/L in scan",result["max_profit_in_scan"]),
                 ("Worst P/L in scan",result["max_loss_in_scan"]),
                 ("Break-even count",len(result["break_evens"]))]
        cols=st.columns(4)
        for i,(label,value) in enumerate(metrics): cols[i].metric(label,f"{value:,.2f}")
        st.write("Break-even underlying prices:",", ".join(f"{x:,.4f}" for x in result["break_evens"]) or "None detected in scan range")
        st.caption("Break-even roots are solved analytically across piecewise-linear strike intervals (including strike kinks), then filtered to the displayed scan range; results do not depend on chart grid resolution.")
        st.plotly_chart(go.Figure(go.Scatter(x=result["payoff"]["Underlying at Expiry"],y=result["payoff"]["Profit / Loss"],fill="tozeroy",name="Expiry P/L")).update_layout(template="plotly_dark",title="Strategy payoff at common expiry",xaxis_title="Underlying price at expiry",yaxis_title="Profit / loss",height=460),use_container_width=True)
        st.subheader("Net position Greeks")
        greek_labels=[("Delta","delta"),("Gamma","gamma"),("Vega / 1 vol point","vega"),("Theta / day","theta_daily"),("Rho / 1%","rho_1pct")]
        cols=st.columns(5)
        for i,(label,key) in enumerate(greek_labels): cols[i].metric(label,f"{result['greeks'][key]:,.5f}")
        st.dataframe(result["leg_greeks"],use_container_width=True,hide_index=True)
        st.download_button("EXPORT PAYOFF CSV",result["payoff"].to_csv(index=False).encode(),"ulil_options_payoff.csv","text/csv")
        st.download_button("EXPORT LEG GREEKS CSV",result["leg_greeks"].to_csv(index=False).encode(),"ulil_options_greeks.csv","text/csv")
        st.caption("Greeks use Black–Scholes European pricing with zero dividend yield and user-entered IV/rate. Payoff is intrinsic value at one common expiry less/plus premiums paid/received. Max/min P&L are only extrema inside the displayed scan range, not guaranteed theoretical bounds. Ignores early exercise, dividends, volatility skew dynamics, margin, assignment, liquidity, fees, taxes and execution; not connected to a broker or live chain.")
