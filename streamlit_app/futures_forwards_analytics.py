from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _finite_outputs(values, label):
    if not np.isfinite(np.asarray(list(values), dtype=float)).all():
        raise ValueError(f"{label} produced non-finite or overflowed results.")


def fair_futures_price(spot, risk_free_rate, maturity_years, storage_cost=0.0,
                       convenience_yield=0.0, income_yield=0.0):
    raw=[spot,risk_free_rate,maturity_years,storage_cost,convenience_yield,income_yield]
    if any(isinstance(value,(bool,np.bool_)) for value in raw):
        raise ValueError("Futures pricing inputs must be numeric, not boolean.")
    vals=np.asarray(raw,dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("All futures pricing inputs must be finite.")
    if spot<=0 or maturity_years<0 or storage_cost<0:
        raise ValueError("Spot must be positive; maturity and storage cost must be non-negative.")
    carry=float(risk_free_rate)+float(storage_cost)-float(convenience_yield)-float(income_yield)
    exponent=carry*float(maturity_years)
    if not np.isfinite(exponent) or exponent > 700 or exponent < -700:
        raise ValueError("Cost-of-carry exponent is outside the supported finite pricing range.")
    result=float(spot*np.exp(exponent))
    if not np.isfinite(result) or result <= 0:
        raise ValueError("Fair futures price must remain finite and positive.")
    return result


def futures_basis_metrics(spot, futures_price, fair_price):
    raw=[spot,futures_price,fair_price]
    if any(isinstance(value,(bool,np.bool_)) for value in raw):
        raise ValueError("Basis inputs must be numeric, not boolean.")
    vals=np.asarray(raw,dtype=float)
    if not np.isfinite(vals).all() or spot<=0 or futures_price<=0 or fair_price<=0:
        raise ValueError("Spot and futures prices must be finite and positive.")
    return {
        "basis":float(futures_price-spot),
        "basis_pct_spot":float((futures_price/spot-1)*100),
        "fair_value_basis":float(futures_price-fair_price),
        "premium_discount_pct_fair":float((futures_price/fair_price-1)*100),
        "market_state":"CONTANGO" if futures_price>spot else ("BACKWARDATION" if futures_price<spot else "FLAT"),
    }


def futures_position_pnl(entry_price, mark_price, quantity, multiplier=1.0, side="LONG"):
    raw=[entry_price,mark_price,quantity,multiplier]
    if any(isinstance(value,(bool,np.bool_)) for value in raw):
        raise ValueError("Futures position inputs must be numeric, not boolean.")
    vals=np.asarray(raw,dtype=float)
    if not np.isfinite(vals).all() or entry_price<=0 or mark_price<0 or quantity<=0 or multiplier<=0:
        raise ValueError("Prices must be valid and quantity/multiplier positive.")
    direction=str(side).upper()
    if direction not in ("LONG","SHORT"):
        raise ValueError("side must be LONG or SHORT.")
    sign=1.0 if direction=="LONG" else -1.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pnl=sign*(float(mark_price)-float(entry_price))*float(quantity)*float(multiplier)
        notional=float(entry_price)*float(quantity)*float(multiplier)
        mark_notional=float(mark_price)*float(quantity)*float(multiplier)
        return_pct=float(pnl/notional*100)
    _finite_outputs([pnl,notional,mark_notional,return_pct], "Futures position P&L")
    return {"unrealized_pnl":float(pnl),"entry_notional":float(notional),
            "mark_notional":float(mark_notional),
            "return_on_entry_notional_pct":float(return_pct)}


def margin_status(entry_price, mark_price, quantity, multiplier, side,
                  initial_margin_per_contract, maintenance_margin_per_contract,
                  collateral_balance):
    raw=[initial_margin_per_contract,maintenance_margin_per_contract,collateral_balance]
    if any(isinstance(value,(bool,np.bool_)) for value in raw):
        raise ValueError("Margin and collateral inputs must be numeric, not boolean.")
    vals=np.asarray(raw,dtype=float)
    if not np.isfinite(vals).all() or np.any(vals<0) or maintenance_margin_per_contract>initial_margin_per_contract:
        raise ValueError("Margins/collateral must be non-negative and maintenance <= initial margin.")
    pnl=futures_position_pnl(entry_price,mark_price,quantity,multiplier,side)["unrealized_pnl"]
    equity=float(collateral_balance)+pnl
    initial=float(initial_margin_per_contract)*float(quantity)
    maintenance=float(maintenance_margin_per_contract)*float(quantity)
    _finite_outputs([equity,initial,maintenance,equity-initial,maintenance-equity], "Futures margin calculation")
    return {"variation_pnl":pnl,"margin_equity":equity,"initial_margin_requirement":initial,
            "maintenance_margin_requirement":maintenance,"initial_margin_headroom":equity-initial,
            "maintenance_margin_shortfall":max(maintenance-equity,0.0),
            "margin_call_flag":bool(equity<maintenance),
            "status":"MARGIN CALL" if equity<maintenance else ("BELOW INITIAL" if equity<initial else "HEALTHY")}


def calendar_spread_metrics(near_price, far_price, near_maturity, far_maturity):
    raw=[near_price,far_price,near_maturity,far_maturity]
    if any(isinstance(value,(bool,np.bool_)) for value in raw):
        raise ValueError("Calendar spread inputs must be numeric, not boolean.")
    vals=np.asarray(raw,dtype=float)
    if not np.isfinite(vals).all() or near_price<=0 or far_price<=0 or near_maturity<0 or far_maturity<=near_maturity:
        raise ValueError("Require positive prices and far maturity after near maturity.")
    spread=float(far_price-near_price)
    return {"calendar_spread_far_minus_near":spread,
            "spread_pct_near":float(spread/near_price*100),
            "tenor_gap_years":float(far_maturity-near_maturity),
            "annualized_spread":float(spread/(far_maturity-near_maturity))}


def futures_portfolio_risk(positions):
    frame=pd.DataFrame(positions).copy()
    required={"contract","side","quantity","multiplier","entry_price","mark_price"}
    if frame.columns.has_duplicates:
        raise ValueError("Futures portfolio columns must be unique.")
    if not required.issubset(frame.columns):
        raise ValueError(f"Positions require columns: {', '.join(sorted(required))}.")
    if frame.empty:
        raise ValueError("Futures portfolio cannot be empty.")
    if frame[["contract","side"]].isna().any().any() or frame["contract"].astype(str).str.strip().eq("").any():
        raise ValueError("Futures contract and side identifiers must be populated.")
    rows=[]
    for row in frame.to_dict("records"):
        result=futures_position_pnl(row["entry_price"],row["mark_price"],row["quantity"],
                                    row["multiplier"],row["side"])
        rows.append({"contract":str(row["contract"]),"side":str(row["side"]).upper(),
                     "quantity":float(row["quantity"]),"pnl":result["unrealized_pnl"],
                     "entry_notional":result["entry_notional"],"mark_notional":result["mark_notional"]})
    detail=pd.DataFrame(rows)
    with np.errstate(over="ignore", invalid="ignore"):
        summary={"total_unrealized_pnl":float(detail.pnl.sum()),
                 "gross_entry_notional":float(detail.entry_notional.abs().sum()),
                 "gross_mark_notional":float(detail.mark_notional.abs().sum()),
                 "position_count":int(len(detail))}
    _finite_outputs([summary["total_unrealized_pnl"],summary["gross_entry_notional"],
                     summary["gross_mark_notional"]], "Futures portfolio aggregation")
    return detail,summary


def futures_scenario_grid(spot, futures_price, quantity, multiplier=1.0, side="LONG",
                          price_shocks=(-0.1,-0.05,0,0.05,0.1)):
    raw=[spot,futures_price,quantity,multiplier]
    if any(isinstance(value,(bool,np.bool_)) for value in raw):
        raise ValueError("Futures scenario inputs must be numeric, not boolean.")
    vals=np.asarray(raw,dtype=float)
    if not np.isfinite(vals).all() or spot<=0 or futures_price<=0 or quantity<=0 or multiplier<=0:
        raise ValueError("Scenario inputs must be finite and positive.")
    if str(side).upper() not in ("LONG","SHORT"):
        raise ValueError("side must be LONG or SHORT.")
    shocks=tuple(price_shocks)
    if not shocks:
        raise ValueError("Futures scenario grid requires at least one price shock.")
    if len(shocks)>5000:
        raise ValueError("Futures scenario grid is limited to 5,000 price shocks.")
    rows=[]
    for shock in shocks:
        if isinstance(shock,(bool,np.bool_)):
            raise ValueError("Futures price shocks must be numeric, not boolean.")
        shock=float(shock)
        if not np.isfinite(shock) or shock <= -1:
            raise ValueError("Futures price shock must be finite and greater than -100%.")
        shocked=float(futures_price)*(1+shock)
        if not np.isfinite(shocked) or shocked <= 0:
            raise ValueError("Scenario futures price must remain finite and positive.")
        pnl=futures_position_pnl(futures_price,shocked,quantity,multiplier,side)["unrealized_pnl"]
        rows.append({"futures_price_shock_pct":float(shock)*100,"scenario_futures_price":shocked,
                     "incremental_pnl":pnl})
    return pd.DataFrame(rows)



def summarize_futures_term_structure(contracts):
    """Validate and summarize an observed futures curve without interpolating missing tenors."""
    frame = pd.DataFrame(contracts).copy()
    required = {"contract", "maturity_years", "futures_price"}
    if frame.columns.has_duplicates:
        raise ValueError("Futures curve columns must be unique.")
    if not required.issubset(frame.columns):
        raise ValueError(f"Futures curve requires columns: {', '.join(sorted(required))}.")
    if len(frame) < 2 or len(frame) > 1000:
        raise ValueError("Futures curve requires between 2 and 1,000 contracts.")
    if frame[["contract", "maturity_years", "futures_price"]].isna().any().any():
        raise ValueError("Futures curve contract, maturity and price fields must be populated.")
    names = frame["contract"].astype(str).str.strip()
    if names.eq("").any() or names.duplicated().any():
        raise ValueError("Futures contract identifiers must be non-empty and unique.")
    for column in ("maturity_years", "futures_price"):
        if frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Futures curve {column} values must be numeric, not boolean.")
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Futures curve {column} values must be numeric.") from None
        if not np.isfinite(frame[column].to_numpy()).all():
            raise ValueError(f"Futures curve {column} values must be finite.")
    if (frame["maturity_years"] <= 0).any() or (frame["futures_price"] <= 0).any():
        raise ValueError("Futures curve maturities and prices must be positive.")
    if frame["maturity_years"].duplicated().any():
        raise ValueError("Futures curve maturities must be unique.")
    frame["contract"] = names
    frame = frame.sort_values("maturity_years", kind="stable").reset_index(drop=True)
    frame["tenor_gap_years"] = frame["maturity_years"].diff()
    frame["calendar_spread_far_minus_near"] = frame["futures_price"].diff()
    frame["spread_pct_near"] = frame["futures_price"].pct_change() * 100
    frame["implied_annualized_carry_pct"] = (
        np.log(frame["futures_price"] / frame["futures_price"].shift(1))
        / frame["tenor_gap_years"] * 100
    )
    frame["carry_slope_change_bps"] = frame["implied_annualized_carry_pct"].diff() * 100
    _finite_outputs(
        frame[["tenor_gap_years", "calendar_spread_far_minus_near",
               "spread_pct_near", "implied_annualized_carry_pct",
               "carry_slope_change_bps"]].iloc[1:].fillna(0).to_numpy().ravel(),
        "Futures term-structure analytics",
    )
    adjacent = frame.iloc[1:]
    summary = {
        "contract_count": int(len(frame)),
        "front_contract": str(frame.iloc[0]["contract"]),
        "back_contract": str(frame.iloc[-1]["contract"]),
        "front_to_back_spread": float(frame.iloc[-1]["futures_price"] - frame.iloc[0]["futures_price"]),
        "front_to_back_spread_pct": float((frame.iloc[-1]["futures_price"] / frame.iloc[0]["futures_price"] - 1) * 100),
        "average_implied_annualized_carry_pct": float(adjacent["implied_annualized_carry_pct"].mean()),
        "minimum_implied_annualized_carry_pct": float(adjacent["implied_annualized_carry_pct"].min()),
        "maximum_implied_annualized_carry_pct": float(adjacent["implied_annualized_carry_pct"].max()),
        "curve_state": (
            "CONTANGO" if frame.iloc[-1]["futures_price"] > frame.iloc[0]["futures_price"]
            else "BACKWARDATION" if frame.iloc[-1]["futures_price"] < frame.iloc[0]["futures_price"]
            else "FLAT"
        ),
    }
    _finite_outputs([v for v in summary.values() if isinstance(v, (int, float))],
                    "Futures term-structure summary")
    return frame, summary
