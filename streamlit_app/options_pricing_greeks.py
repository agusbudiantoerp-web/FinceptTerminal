from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _pdf(x: float) -> float:
    return math.exp(-0.5 * float(x) ** 2) / math.sqrt(2.0 * math.pi)


def _validate(S, K, T, r, q, sigma):
    if any(isinstance(value, (bool, np.bool_)) for value in (S, K, T, r, q, sigma)):
        raise ValueError("Pricing inputs must be numeric scalars, not boolean.")
    try:
        vals = np.asarray([S, K, T, r, q, sigma], dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Pricing inputs must be numeric scalars.") from exc
    if vals.shape != (6,) or not np.isfinite(vals).all():
        raise ValueError("All pricing inputs must be finite scalars.")
    S, K, T, r, q, sigma = vals.tolist()
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("Spot, strike, maturity and volatility must be positive.")
    if T > 100 or sigma > 10 or abs(r) > 5 or abs(q) > 5:
        raise ValueError("Maturity must be <=100 years, volatility <=1000%, and absolute rates <=500%.")


def _d_values(S, K, T, r, q, sigma):
    root_t = math.sqrt(T)
    d1 = (math.log(S) - math.log(K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * root_t)
    d2 = d1 - sigma * root_t
    if not np.isfinite([d1, d2]).all():
        raise ValueError("Option pricing produced non-finite d1/d2 values.")
    return d1, d2


def _finite_price(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("Option pricing produced a non-finite or negative value.")
    return result


def black_scholes_price(S, K, T, r, q, sigma, option_type="CALL"):
    _validate(S, K, T, r, q, sigma)
    kind = str(option_type).upper()
    if kind not in ("CALL", "PUT"):
        raise ValueError("option_type must be CALL or PUT.")
    d1, d2 = _d_values(S, K, T, r, q, sigma)
    try:
        discount_q, discount_r = math.exp(-q * T), math.exp(-r * T)
        if kind == "CALL":
            value = S * discount_q * _cdf(d1) - K * discount_r * _cdf(d2)
        else:
            value = K * discount_r * _cdf(-d2) - S * discount_q * _cdf(-d1)
    except OverflowError as exc:
        raise ValueError("Discount factor overflowed; review rates and maturity.") from exc
    return _finite_price(value)


def black_scholes_greeks(S, K, T, r, q, sigma, option_type="CALL"):
    price = black_scholes_price(S, K, T, r, q, sigma, option_type)
    kind = str(option_type).upper()
    root_t = math.sqrt(T)
    d1, d2 = _d_values(S, K, T, r, q, sigma)
    try:
        discount_q, discount_r = math.exp(-q*T), math.exp(-r*T)
    except OverflowError as exc:
        raise ValueError("Greek discount factor overflowed; review rates and maturity.") from exc
    gamma = discount_q*_pdf(d1)/(S*sigma*root_t)
    vega = S*discount_q*_pdf(d1)*root_t
    if kind == "CALL":
        delta = discount_q*_cdf(d1)
        theta = -(S*discount_q*_pdf(d1)*sigma)/(2*root_t) - r*K*discount_r*_cdf(d2) + q*S*discount_q*_cdf(d1)
        rho = K*T*discount_r*_cdf(d2)
    else:
        delta = discount_q*(_cdf(d1)-1.0)
        theta = -(S*discount_q*_pdf(d1)*sigma)/(2*root_t) + q*S*discount_q*_cdf(-d1) - r*K*discount_r*_cdf(-d2)
        rho = -K*T*discount_r*_cdf(-d2)
    result = {"price": float(price), "delta": float(delta), "gamma": float(gamma),
              "vega": float(vega), "theta_per_year": float(theta), "rho": float(rho)}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Option Greeks contain non-finite values.")
    return result


def implied_volatility(market_price, S, K, T, r, q, option_type="CALL", tolerance=1e-8, max_iter=200):
    if isinstance(market_price, (bool, np.bool_)):
        raise ValueError("Market option price must be numeric, not boolean.")
    try:
        target = float(market_price)
        tolerance = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Market price and tolerance must be finite numeric values.") from exc
    if not np.isfinite(target) or target < 0:
        raise ValueError("Market option price must be finite and non-negative.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Implied-volatility tolerance must be finite and positive.")
    if (not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, (bool, np.bool_))
            or not 1 <= max_iter <= 10000):
        raise ValueError("Implied-volatility max_iter must be an integer between 1 and 10,000.")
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
                if any(isinstance(value, (bool, np.bool_)) for value in (ds, dv, days)):
                    raise ValueError("Scenario shocks and elapsed days must be numeric, not boolean.")
                try:
                    ds, dv, days = float(ds), float(dv), float(days)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("Scenario shocks and elapsed days must be numeric.") from exc
                if not np.isfinite([ds, dv, days]).all() or days < 0 or not float(days).is_integer() or ds <= -1:
                    raise ValueError("Scenario inputs must be finite, elapsed days whole and nonnegative, and spot shock above -100%.")
                shocked_t = T-days/365.0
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
        if any(isinstance(row[field], (bool, np.bool_)) for field in ("quantity", "multiplier")):
            raise ValueError("Quantity and multiplier must be numeric, not boolean.")
        try:
            qty, mult = float(row["quantity"]), float(row["multiplier"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Quantity and multiplier must be finite numeric values.") from exc
        if not np.isfinite([qty,mult]).all() or qty <= 0 or mult <= 0:
            raise ValueError("Quantity and multiplier must be finite and positive.")
        g = black_scholes_greeks(row["spot"],row["strike"],row["maturity_years"],
                                 row["risk_free_rate"],row["dividend_yield"],
                                 row["implied_volatility"],row["option_type"])
        sign = 1.0 if side=="LONG" else -1.0
        with np.errstate(over="ignore", invalid="ignore"):
            scale = sign * qty * mult
            exposures = {
                "position_value": scale * g["price"],
                "delta_exposure": scale * g["delta"],
                "gamma_exposure": scale * g["gamma"],
                "vega_exposure": scale * g["vega"],
                "theta_exposure_per_year": scale * g["theta_per_year"],
                "rho_exposure": scale * g["rho"],
            }
        if not np.isfinite(scale) or not np.isfinite(list(exposures.values())).all():
            raise ValueError("Option position notional and Greek exposures must remain finite.")
        results.append(exposures)
    detail = pd.DataFrame(results)
    with np.errstate(over="ignore", invalid="ignore"):
        totals = {col: float(detail[col].sum()) for col in detail.columns}
    if not np.isfinite(list(totals.values())).all():
        raise ValueError("Aggregated option portfolio exposures overflowed or are non-finite.")
    return detail, totals


def build_implied_volatility_surface(option_chain: pd.DataFrame) -> pd.DataFrame:
    """Calibrate a European BSM IV surface from user-supplied option market prices."""
    required = {"option_type", "strike", "maturity_years", "market_price",
                "spot", "risk_free_rate", "dividend_yield"}
    if not isinstance(option_chain, pd.DataFrame) or not required.issubset(option_chain.columns):
        raise ValueError("Option chain requires: " + ", ".join(sorted(required)))
    if option_chain.empty:
        raise ValueError("Option chain cannot be empty.")
    if option_chain.columns.has_duplicates or any(not str(column).strip() for column in option_chain.columns):
        raise ValueError("Option chain columns must be unique and non-empty.")
    frame = option_chain[list(sorted(required))].copy()
    if frame.apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Option chain numeric fields cannot contain boolean values.")
    frame["option_type"] = frame["option_type"].astype(str).str.strip().str.upper()
    if not frame["option_type"].isin(["CALL", "PUT"]).all():
        raise ValueError("option_type values must be CALL or PUT.")
    numeric = ["strike", "maturity_years", "market_price", "spot",
               "risk_free_rate", "dividend_yield"]
    for col in numeric:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    values = frame[numeric].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Option chain numeric fields must be finite.")
    if (frame[["strike", "maturity_years", "spot"]] <= 0).any().any():
        raise ValueError("Strike, maturity and spot must be positive.")
    if (frame["maturity_years"] > 100).any():
        raise ValueError("Option maturity cannot exceed 100 years.")
    if (frame[["risk_free_rate", "dividend_yield"]].abs() > 5).any().any():
        raise ValueError("Absolute interest and dividend rates cannot exceed 500%.")
    if (frame["market_price"] < 0).any():
        raise ValueError("Market option prices cannot be negative.")
    if frame.duplicated(["option_type", "strike", "maturity_years"]).any():
        raise ValueError("Duplicate option type/strike/maturity rows are not allowed.")
    rows = []
    for row in frame.to_dict("records"):
        iv = implied_volatility(
            row["market_price"], row["spot"], row["strike"], row["maturity_years"],
            row["risk_free_rate"], row["dividend_yield"], row["option_type"]
        )
        model_price = black_scholes_price(
            row["spot"], row["strike"], row["maturity_years"],
            row["risk_free_rate"], row["dividend_yield"], iv, row["option_type"]
        )
        rows.append({
            **row, "implied_volatility": float(iv),
            "moneyness": float(row["strike"] / row["spot"]),
            "log_moneyness": float(math.log(row["strike"] / row["spot"])),
            "total_variance": float(iv * iv * row["maturity_years"]),
            "model_price": float(model_price),
            "pricing_residual": float(model_price - row["market_price"]),
        })
    result = pd.DataFrame(rows)
    if not np.isfinite(result[["implied_volatility", "total_variance", "model_price", "pricing_residual", "moneyness", "log_moneyness"]].to_numpy()).all():
        raise ValueError("Surface calibration produced non-finite values.")
    return result.sort_values(["maturity_years", "log_moneyness", "option_type"]).reset_index(drop=True)


def diagnose_option_surface(surface: pd.DataFrame, calendar_tolerance: float = 1e-8) -> dict:
    """Run transparent discrete calendar-total-variance and call convexity diagnostics."""
    required = {"option_type", "strike", "maturity_years", "spot", "risk_free_rate", "dividend_yield", "implied_volatility", "total_variance"}
    if not isinstance(surface, pd.DataFrame) or not required.issubset(surface.columns):
        raise ValueError("Surface is missing required calibrated columns.")
    if surface.empty:
        raise ValueError("Surface cannot be empty.")
    if surface.columns.has_duplicates:
        raise ValueError("Surface columns must be unique.")
    if isinstance(calendar_tolerance, (bool, np.bool_)):
        raise ValueError("calendar_tolerance must be numeric, not boolean.")
    tol = float(calendar_tolerance)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("calendar_tolerance must be finite and non-negative.")
    df = surface.copy()
    numeric = ["strike", "maturity_years", "spot", "implied_volatility", "total_variance",
               "risk_free_rate", "dividend_yield"]
    if "market_price" in df.columns:
        numeric.append("market_price")
    if df[numeric].apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Surface numeric fields cannot contain boolean values.")
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    diagnostic_numeric = numeric
    if not np.isfinite(df[diagnostic_numeric].to_numpy(dtype=float)).all():
        raise ValueError("Surface numeric values must be finite.")
    if (df[["strike", "maturity_years", "spot", "implied_volatility"]] <= 0).any().any():
        raise ValueError("Strike, maturity, spot and implied volatility must be positive.")
    calendar_violations = []
    # Compare nearest identical log-moneyness buckets only; no extrapolation/interpolation is implied.
    if "log_moneyness" not in df:
        df["log_moneyness"] = np.log(df["strike"] / df["spot"])
    df["moneyness_bucket"] = df["log_moneyness"].round(3)
    for bucket, group in df.groupby("moneyness_bucket"):
        ordered = group.groupby("maturity_years")["total_variance"].mean().sort_index()
        vals = ordered.to_numpy(dtype=float)
        expiries = ordered.index.to_list()
        for i in range(1, len(vals)):
            if vals[i] + tol < vals[i - 1]:
                calendar_violations.append({
                    "moneyness_bucket": float(bucket),
                    "shorter_maturity": float(expiries[i - 1]),
                    "longer_maturity": float(expiries[i]),
                    "shorter_total_variance": float(vals[i - 1]),
                    "longer_total_variance": float(vals[i]),
                })
    butterfly_violations = []
    butterfly_check_count = 0
    calls = df[df["option_type"].astype(str).str.upper() == "CALL"]
    for maturity, group in calls.groupby("maturity_years"):
        # Use only a single spot/rate/dividend slice to avoid mixing underlyings or curves.
        for (spot, rate, dividend), slice_df in group.groupby(
            ["spot", "risk_free_rate", "dividend_yield"]
        ):
            ordered = slice_df.sort_values("strike").drop_duplicates("strike")
            if len(ordered) < 3:
                continue
            strikes = ordered["strike"].to_numpy(dtype=float)
            prices = ordered["market_price"].to_numpy(dtype=float) if "market_price" in ordered else ordered["model_price"].to_numpy(dtype=float)
            slopes = np.diff(prices) / np.diff(strikes)
            butterfly_check_count += max(len(slopes) - 1, 0)
            for i in range(1, len(slopes)):
                if slopes[i] < slopes[i - 1] - tol:
                    butterfly_violations.append({
                        "maturity_years": float(maturity), "spot": float(spot),
                        "left_strike": float(strikes[i - 1]),
                        "middle_strike": float(strikes[i]),
                        "right_strike": float(strikes[i + 1]),
                        "left_slope": float(slopes[i - 1]),
                        "right_slope": float(slopes[i]),
                    })
    return {
        "calendar_violations": pd.DataFrame(calendar_violations),
        "butterfly_violations": pd.DataFrame(butterfly_violations),
        "calendar_check_count": int(sum(max(len(g.groupby("maturity_years")) - 1, 0) for _, g in df.groupby("moneyness_bucket"))),
        "butterfly_check_count": int(butterfly_check_count),
        "calendar_pass": len(calendar_violations) == 0,
        "butterfly_pass": len(butterfly_violations) == 0,
        "warning": "Discrete diagnostics on supplied strikes/expiries only; not a proof of continuous surface arbitrage-freedom.",
    }


def aggregate_option_portfolio_stress(
    positions: pd.DataFrame,
    spot_shocks=(-0.2, -0.1, 0.0, 0.1, 0.2),
    vol_shocks=(-0.1, 0.0, 0.1),
    rate_shocks_bps=(-100.0, 0.0, 100.0),
    day_steps=(0, 7, 30),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full BSM repricing of every option position across spot/vol/rate/time scenarios."""
    frame = pd.DataFrame(positions).copy()
    required = {"option_type", "side", "quantity", "multiplier", "spot", "strike",
                "maturity_years", "risk_free_rate", "dividend_yield", "implied_volatility"}
    if not isinstance(positions, pd.DataFrame) or frame.empty or not required.issubset(frame.columns):
        raise ValueError("Positions must be a non-empty DataFrame with required option portfolio columns.")
    if frame.columns.has_duplicates:
        raise ValueError("Option portfolio columns must be unique.")
    numeric_fields = ["quantity", "multiplier", "spot", "strike", "maturity_years",
                      "risk_free_rate", "dividend_yield", "implied_volatility"]
    if frame[numeric_fields].apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Option portfolio numeric fields cannot contain boolean values.")
    axes = [tuple(spot_shocks), tuple(vol_shocks), tuple(rate_shocks_bps), tuple(day_steps)]
    if any(len(axis) == 0 for axis in axes):
        raise ValueError("Every option stress scenario dimension must contain at least one value.")
    scenario_count = math.prod(len(axis) for axis in axes)
    if scenario_count > 5000:
        raise ValueError("Option stress grid is too large; limit the Cartesian scenario grid to 5,000 cases per position.")
    spot_shocks, vol_shocks, rate_shocks_bps, day_steps = axes
    detail = []
    totals = []
    for row in frame.to_dict("records"):
        side = str(row["side"]).upper()
        if side not in ("LONG", "SHORT"):
            raise ValueError("Position side must be LONG or SHORT.")
        qty, multiplier = float(row["quantity"]), float(row["multiplier"])
        if not np.isfinite([qty, multiplier]).all() or qty <= 0 or multiplier <= 0:
            raise ValueError("Quantity and multiplier must be finite and positive.")
        base = black_scholes_price(row["spot"], row["strike"], row["maturity_years"],
                                   row["risk_free_rate"], row["dividend_yield"],
                                   row["implied_volatility"], row["option_type"])
        sign = 1.0 if side == "LONG" else -1.0
        for ds in spot_shocks:
            for dv in vol_shocks:
                for dr in rate_shocks_bps:
                    for days in day_steps:
                        if any(isinstance(value, (bool, np.bool_)) for value in (ds, dv, dr, days)):
                            raise ValueError("Scenario shocks and elapsed days cannot be boolean values.")
                        if not isinstance(days, (int, np.integer)) or days < 0:
                            raise ValueError("Elapsed days must be a non-negative whole number.")
                        shocks = np.asarray([ds, dv, dr, days], dtype=float)
                        if not np.isfinite(shocks).all() or float(ds) <= -1:
                            raise ValueError("Scenario shocks must be finite, spot shock must exceed -100%, elapsed days non-negative, and resulting spot/volatility must remain positive.")
                        shocked_t = float(row["maturity_years"]) - float(days) / 365.0
                        shocked_spot = float(row["spot"]) * (1.0 + float(ds))
                        shocked_vol = float(row["implied_volatility"]) + float(dv)
                        shocked_rate = float(row["risk_free_rate"]) + float(dr) / 10000.0
                        if shocked_spot <= 0 or shocked_vol <= 0:
                            raise ValueError("Scenario spot and volatility must remain positive.")
                        if shocked_t <= 0:
                            intrinsic = max(shocked_spot - float(row["strike"]), 0.0) if str(row["option_type"]).upper() == "CALL" else max(float(row["strike"]) - shocked_spot, 0.0)
                            shocked_price = intrinsic
                        else:
                            shocked_price = black_scholes_price(
                                shocked_spot, row["strike"], shocked_t, shocked_rate,
                                row["dividend_yield"], shocked_vol, row["option_type"]
                            )
                        with np.errstate(over="ignore", invalid="ignore"):
                            pnl = sign * qty * multiplier * (shocked_price - base)
                        if not np.isfinite([base, shocked_price, pnl]).all():
                            raise ValueError("Option stress repricing produced non-finite price or P&L.")
                        detail.append({
                            "position_index": len(detail), "option_type": str(row["option_type"]).upper(),
                            "side": side, "spot_shock_pct": float(ds) * 100,
                            "vol_shock_points": float(dv) * 100, "rate_shock_bps": float(dr),
                            "days_elapsed": int(days), "base_price": float(base),
                            "shocked_price": float(shocked_price), "portfolio_pnl": float(pnl),
                        })
    detail_df = pd.DataFrame(detail)
    group_cols = ["spot_shock_pct", "vol_shock_points", "rate_shock_bps", "days_elapsed"]
    with np.errstate(over="ignore", invalid="ignore"):
        summary = detail_df.groupby(group_cols, as_index=False)["portfolio_pnl"].sum()
    if not np.isfinite(summary["portfolio_pnl"].to_numpy(dtype=float)).all():
        raise ValueError("Aggregated option stress P&L overflowed or is non-finite.")
    return detail_df, summary.sort_values(group_cols).reset_index(drop=True)
