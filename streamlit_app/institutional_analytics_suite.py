"""Institutional analytics primitives: regime, portfolio risk and execution cost.

Independent analytical implementation. Inputs are market observations supplied by the caller;
no prices, fills, benchmarks or broker executions are fabricated here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statistics import NormalDist


def market_regime(prices: pd.DataFrame, lookback: int = 63) -> dict:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty DataFrame")
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    clean = prices.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(axis=1, how="all").ffill().dropna(how="all")
    if clean.shape[1] == 0 or len(clean) < lookback + 1:
        raise ValueError("insufficient valid price history")
    returns = clean.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")
    window = returns.tail(lookback)
    valid = window.count()
    vol = window.std(ddof=1) * np.sqrt(252)
    momentum = clean.iloc[-1] / clean.iloc[-lookback-1] - 1
    breadth = float((momentum.dropna() > 0).mean()) if momentum.notna().any() else float("nan")
    median_vol = float(vol.replace([np.inf, -np.inf], np.nan).median())
    median_mom = float(momentum.replace([np.inf, -np.inf], np.nan).median())
    if np.isfinite(median_mom) and np.isfinite(median_vol):
        if median_mom > 0.03 and breadth >= 0.6:
            regime = "RISK-ON"
        elif median_mom < -0.03 and breadth <= 0.4:
            regime = "RISK-OFF"
        elif median_vol > 0.35:
            regime = "HIGH-VOLATILITY"
        else:
            regime = "MIXED / TRANSITION"
    else:
        regime = "INSUFFICIENT DATA"
    return {
        "regime": regime,
        "breadth": breadth,
        "median_momentum": median_mom,
        "median_annualized_volatility": median_vol,
        "returns": returns,
        "correlation": window.corr(min_periods=max(5, lookback // 3)),
        "asset_metrics": pd.DataFrame({
            "Momentum %": momentum * 100,
            "Annualized Volatility %": vol * 100,
            "Observations": valid,
        }).sort_values("Momentum %", ascending=False),
    }


def portfolio_risk(returns: pd.DataFrame, weights: dict[str, float], confidence: float = 0.95) -> dict:
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a non-empty DataFrame")
    selected = [s for s in weights if s in returns.columns]
    if not selected:
        raise ValueError("no weighted assets found in returns")
    w = pd.Series({s: float(weights[s]) for s in selected}, dtype=float)
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and sum to a positive value")
    w = w / w.sum()
    aligned = returns[selected].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(aligned) < 5:
        raise ValueError("at least five complete return observations are required")
    port = aligned.dot(w)
    cov = aligned.cov() * 252
    vol = float(np.sqrt(max(0.0, w.to_numpy() @ cov.to_numpy() @ w.to_numpy())))
    q = float(port.quantile(1 - confidence))
    tail = port[port <= q]
    cvar = float(tail.mean()) if not tail.empty else q
    marginal = cov.dot(w) / vol if vol > 0 else cov.dot(w) * 0
    component = w * marginal
    component_pct = component / vol if vol > 0 else component * 0
    tail_assets = aligned.loc[port <= q]
    component_cvar = -tail_assets.mean() * w
    cvar_total = float(component_cvar.sum())
    component_cvar_pct = component_cvar / cvar_total * 100 if abs(cvar_total) > 1e-15 else component_cvar * 0
    daily_mu = float(port.mean())
    daily_sigma = float(port.std(ddof=1))
    tail_probability = 1.0 - confidence
    z_tail = NormalDist().inv_cdf(tail_probability)
    density = np.exp(-0.5 * z_tail * z_tail) / np.sqrt(2.0 * np.pi)
    parametric_var = -(daily_mu + daily_sigma * z_tail)
    parametric_cvar = -daily_mu + daily_sigma * density / tail_probability
    if daily_sigma > 1e-15:
        cov_daily = aligned.cov().dot(w)
        component_parametric_cvar = -w * (aligned.mean() - cov_daily / daily_sigma * density / tail_probability)
    else:
        component_parametric_cvar = -w * aligned.mean()
    component_parametric_cvar_pct = component_parametric_cvar / component_parametric_cvar.sum() * 100 if abs(float(component_parametric_cvar.sum())) > 1e-15 else component_parametric_cvar * 0
    contributions = pd.DataFrame({
        "Weight %": w * 100,
        "Annualized Volatility %": aligned.std(ddof=1) * np.sqrt(252) * 100,
        "Component Risk %": component_pct * 100,
        "Component CVaR": component_cvar,
        "Component CVaR %": component_cvar_pct,
        "Component Parametric CVaR": component_parametric_cvar,
        "Component Parametric CVaR %": component_parametric_cvar_pct,
    }).sort_values("Component CVaR %", ascending=False)
    return {
        "weights": w,
        "portfolio_returns": port,
        "annualized_volatility": vol,
        "historical_var": -q,
        "historical_cvar": -cvar,
        "parametric_var": float(parametric_var),
        "parametric_cvar": float(parametric_cvar),
        "max_drawdown": float(((1 + port).cumprod() / (1 + port).cumprod().cummax() - 1).min()),
        "contributions": contributions,
        "observations": len(aligned),
    }


def execution_cost(side: str, arrival_price: float, execution_price: float,
                   quantity: float, fees_bps: float = 0.0) -> dict:
    side = str(side).strip().upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError("side must be BUY or SELL")
    vals = np.asarray([arrival_price, execution_price, quantity, fees_bps], dtype=float)
    if not np.isfinite(vals).all() or arrival_price <= 0 or execution_price <= 0 or quantity <= 0 or fees_bps < 0:
        raise ValueError("prices and quantity must be positive; fees must be non-negative")
    sign = 1.0 if side == "BUY" else -1.0
    slippage = sign * (execution_price - arrival_price) / arrival_price
    notional = execution_price * quantity
    fee_cost = notional * fees_bps / 10000
    shortfall = slippage * arrival_price * quantity
    return {
        "side": side,
        "arrival_notional": arrival_price * quantity,
        "execution_notional": notional,
        "slippage_bps": slippage * 10000,
        "slippage_cost": shortfall,
        "fees": fee_cost,
        "total_cost": shortfall + fee_cost,
        "total_cost_bps": (shortfall + fee_cost) / (arrival_price * quantity) * 10000,
    }


def portfolio_liquidity_risk(holdings: pd.DataFrame, participation: float = 0.10,
                             impact_coefficient_bps: float = 25.0,
                             adv_haircut: float = 0.30,
                             spread_multiplier: float = 2.0) -> dict:
    required = {"Symbol", "Quantity", "Price", "ADV Shares", "Spread bps"}
    if not isinstance(holdings, pd.DataFrame) or not required.issubset(holdings.columns):
        raise ValueError("holdings must contain Symbol, Quantity, Price, ADV Shares and Spread bps")
    if not 0 < participation <= 0.50:
        raise ValueError("participation must be greater than 0 and no more than 50% of ADV")
    if not np.isfinite(impact_coefficient_bps) or impact_coefficient_bps < 0:
        raise ValueError("impact coefficient must be finite and non-negative")
    if not np.isfinite(adv_haircut) or not 0 <= adv_haircut < 1:
        raise ValueError("ADV haircut must be between 0% and less than 100%")
    if not np.isfinite(spread_multiplier) or spread_multiplier < 1:
        raise ValueError("spread multiplier must be finite and at least 1.0")
    x = holdings[list(required)].copy()
    x["Symbol"] = x["Symbol"].astype(str).str.strip().str.upper()
    for col in ["Quantity", "Price", "ADV Shares", "Spread bps"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    numeric = x[["Quantity", "Price", "ADV Shares", "Spread bps"]].to_numpy(dtype=float)
    if x.empty or x["Symbol"].eq("").any() or not np.isfinite(numeric).all():
        raise ValueError("holdings must contain finite values and non-empty symbols")
    if x["Symbol"].duplicated().any():
        raise ValueError("each symbol must appear once; aggregate duplicate lots first")
    if (x[["Quantity", "Price", "ADV Shares"]] <= 0).any().any() or (x["Spread bps"] < 0).any():
        raise ValueError("quantity, price and ADV must be positive; spread cannot be negative")
    x["Market Value"] = x["Quantity"] * x["Price"]
    x["Days to Liquidate"] = x["Quantity"] / (x["ADV Shares"] * participation)
    x["Spread Cost bps"] = x["Spread bps"] / 2
    x["Impact Cost bps"] = impact_coefficient_bps * np.sqrt(x["Quantity"] / x["ADV Shares"])
    x["Estimated Cost bps"] = x["Spread Cost bps"] + x["Impact Cost bps"]
    x["Estimated Liquidation Cost"] = x["Market Value"] * x["Estimated Cost bps"] / 10000
    x["Portfolio Weight %"] = x["Market Value"] / x["Market Value"].sum() * 100
    x["Weighted Cost Contribution bps"] = x["Portfolio Weight %"] / 100 * x["Estimated Cost bps"]
    stressed_adv = x["ADV Shares"] * (1.0 - adv_haircut)
    stressed_spread = x["Spread bps"] * spread_multiplier
    x["Stressed Days to Liquidate"] = x["Quantity"] / (stressed_adv * participation)
    x["Stressed Spread Cost bps"] = stressed_spread / 2
    x["Stressed Impact Cost bps"] = impact_coefficient_bps * np.sqrt(x["Quantity"] / stressed_adv)
    x["Stressed Estimated Cost bps"] = x["Stressed Spread Cost bps"] + x["Stressed Impact Cost bps"]
    x["Stressed Liquidation Cost"] = x["Market Value"] * x["Stressed Estimated Cost bps"] / 10000
    total_value = float(x["Market Value"].sum())
    total_cost = float(x["Estimated Liquidation Cost"].sum())
    stressed_total_cost = float(x["Stressed Liquidation Cost"].sum())
    weighted_cost = total_cost / total_value * 10000 if total_value > 0 else 0.0
    stressed_weighted_cost = stressed_total_cost / total_value * 10000 if total_value > 0 else 0.0
    return {
        "holdings": x.sort_values("Days to Liquidate", ascending=False).reset_index(drop=True),
        "portfolio_market_value": total_value,
        "estimated_liquidation_cost": total_cost,
        "weighted_liquidation_cost_bps": weighted_cost,
        "max_days_to_liquidate": float(x["Days to Liquidate"].max()),
        "stressed_estimated_liquidation_cost": stressed_total_cost,
        "stressed_weighted_liquidation_cost_bps": stressed_weighted_cost,
        "max_stressed_days_to_liquidate": float(x["Stressed Days to Liquidate"].max()),
        "liquidity_stress_cost_increase": stressed_total_cost - total_cost,
        "adv_haircut": float(adv_haircut), "spread_multiplier": float(spread_multiplier),
        "participation": float(participation),
        "impact_coefficient_bps": float(impact_coefficient_bps),
    }
