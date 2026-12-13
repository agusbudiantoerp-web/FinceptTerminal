from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def _finite(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be numeric, not boolean.")
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be numeric.")
    if not np.isfinite(x):
        raise ValueError(f"{label} must be finite.")
    return x


def bond_cashflows(face_value, coupon_rate, maturity_years, frequency=2):
    face = _finite(face_value, "Face value")
    coupon = _finite(coupon_rate, "Coupon rate")
    maturity = _finite(maturity_years, "Maturity")
    if isinstance(frequency, (bool, np.bool_)) or not isinstance(frequency, (int, np.integer)) or frequency not in (1, 2, 4, 12):
        raise ValueError("Coupon frequency must be a whole number in 1, 2, 4 or 12.")
    if face <= 0 or coupon < 0 or maturity <= 0 or maturity > 200:
        raise ValueError("Face must be positive; maturity must be in (0, 200] years; coupon non-negative.")
    period = 1.0 / frequency
    times = np.arange(period, maturity + 1e-10, period, dtype=float)
    if len(times) == 0 or maturity - times[-1] > 1e-8:
        times = np.append(times, maturity)
    else:
        times[-1] = maturity
    previous = np.concatenate(([0.0], times[:-1]))
    accrual = times - previous
    flows = face * coupon * accrual + np.zeros_like(times)
    flows[-1] += face
    if not np.isfinite(times).all() or not np.isfinite(flows).all():
        raise ValueError("Bond cash flows exceed the supported numeric range.")
    return times, flows


def price_from_yield(face_value, coupon_rate, maturity_years, ytm, frequency=2):
    y = _finite(ytm, "Yield")
    if y <= -frequency:
        raise ValueError("Yield must be greater than minus the coupon frequency.")
    times, flows = bond_cashflows(face_value, coupon_rate, maturity_years, frequency)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        discount = np.power(1.0 + y / frequency, times * frequency)
        price = float(np.sum(flows / discount))
    if not np.isfinite(discount).all() or not np.isfinite(price) or price <= 0:
        raise ValueError("Bond price is outside the supported numeric range.")
    return price


def yield_from_price(price, face_value, coupon_rate, maturity_years, frequency=2):
    target = _finite(price, "Price")
    if target <= 0:
        raise ValueError("Price must be positive.")
    lower = -frequency + 1e-8
    upper = 10.0
    fn = lambda y: price_from_yield(face_value, coupon_rate, maturity_years, y, frequency) - target
    low_value, high_value = fn(lower), fn(upper)
    if not np.isfinite([low_value, high_value]).all() or low_value == 0 or high_value == 0 or np.sign(low_value) == np.sign(high_value):
        raise ValueError("Price is outside the supported yield-solver range.")
    return float(brentq(fn, lower, upper, maxiter=500))


def bond_risk(face_value, coupon_rate, maturity_years, ytm, frequency=2):
    price = price_from_yield(face_value, coupon_rate, maturity_years, ytm, frequency)
    times, flows = bond_cashflows(face_value, coupon_rate, maturity_years, frequency)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        pv = flows / np.power(1.0 + float(ytm) / frequency, times * frequency)
    if not np.isfinite(pv).all():
        raise ValueError("Bond present values exceed the supported numeric range.")
    macaulay = float(np.sum(times * pv) / price)
    bump = 1e-4
    up = price_from_yield(face_value, coupon_rate, maturity_years, float(ytm) + bump, frequency)
    down = price_from_yield(face_value, coupon_rate, maturity_years, float(ytm) - bump, frequency)
    modified = (down - up) / (2 * price * bump)
    convexity = (up + down - 2 * price) / (price * bump * bump)
    metrics = np.asarray([macaulay, modified, convexity, price * modified * 1e-4], dtype=float)
    if not np.isfinite(metrics).all():
        raise ValueError("Bond risk metrics exceed the supported numeric range.")
    return {"price": price, "macaulay_duration": macaulay, "modified_duration": float(modified),
            "convexity": float(convexity), "dv01_per_face": float(metrics[3])}


def _validate_curve(curve):
    if not isinstance(curve, pd.DataFrame) or curve.empty:
        raise ValueError("Curve must be a non-empty DataFrame.")
    frame = curve.copy()
    if frame.columns.has_duplicates:
        raise ValueError("Curve columns must be unique.")
    required = {"tenor_years", "zero_rate"}
    if not required.issubset(frame.columns):
        raise ValueError("Curve requires tenor_years and zero_rate columns.")
    raw = frame[["tenor_years", "zero_rate"]]
    if raw.apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_)))).any().any():
        raise ValueError("Curve values must be numeric, not boolean.")
    frame = raw.apply(pd.to_numeric, errors="coerce")
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Curve values must be finite numeric values.")
    frame = frame.sort_values("tenor_years").reset_index(drop=True)
    if len(frame) < 2 or (frame.tenor_years <= 0).any() or frame.tenor_years.duplicated().any():
        raise ValueError("Curve needs at least two unique positive tenors.")
    if (frame.zero_rate <= -1).any():
        raise ValueError("Continuously compounded zero rates must exceed -100%.")
    return frame


def curve_price(face_value, coupon_rate, maturity_years, frequency, curve, spread_bps=0.0):
    frame = _validate_curve(curve)
    spread = _finite(spread_bps, "Credit spread") / 10000.0
    times, flows = bond_cashflows(face_value, coupon_rate, maturity_years, frequency)
    rates = np.interp(times, frame.tenor_years, frame.zero_rate) + spread
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        price = float(np.sum(flows * np.exp(-rates * times)))
    if not np.isfinite(price) or price <= 0:
        raise ValueError("Curve-priced bond value is outside the supported numeric range.")
    return price


def key_rate_durations(face_value, coupon_rate, maturity_years, frequency, curve, spread_bps=0.0, bump_bps=1.0):
    frame = _validate_curve(curve)
    bump = _finite(bump_bps, "Key-rate bump") / 10000.0
    if bump <= 0:
        raise ValueError("Key-rate bump must be positive.")
    base = curve_price(face_value, coupon_rate, maturity_years, frequency, frame, spread_bps)
    tenors = frame.tenor_years.to_numpy(dtype=float)
    result = []
    for i, tenor in enumerate(tenors):
        up = frame.copy()
        down = frame.copy()
        up.loc[i, "zero_rate"] += bump
        down.loc[i, "zero_rate"] -= bump
        p_up = curve_price(face_value, coupon_rate, maturity_years, frequency, up, spread_bps)
        p_down = curve_price(face_value, coupon_rate, maturity_years, frequency, down, spread_bps)
        krd = (p_down - p_up) / (2.0 * base * bump)
        result.append({"tenor_years": float(tenor), "key_rate_duration": float(krd),
                       "dv01_per_face": float(base * krd * 1e-4)})
    return pd.DataFrame(result)


def analyze_bond_universe(bonds, curve=None, shock_bps=100.0, key_rate_bump_bps=1.0):
    frame = pd.DataFrame(bonds).copy()
    if frame.columns.has_duplicates:
        raise ValueError("Bond columns must be unique.")
    if frame.empty:
        raise ValueError("Bond universe must contain at least one holding.")
    required = {"bond_id", "coupon_rate", "maturity_years", "face_value", "ytm", "frequency", "market_value"}
    if not required.issubset(frame.columns):
        raise ValueError("Bond data missing required columns: " + ", ".join(sorted(required - set(frame.columns))))
    numeric_columns = ["coupon_rate", "maturity_years", "face_value", "ytm", "frequency", "market_value"]
    if frame[numeric_columns].apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_)))).any().any():
        raise ValueError("Bond numeric fields must not contain boolean values.")
    for col in ["coupon_rate", "maturity_years", "face_value", "ytm", "market_value"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["frequency"] = pd.to_numeric(frame["frequency"], errors="coerce")
    if frame[list(required - {"bond_id"})].isna().any().any() or not np.isfinite(frame[list(required - {"bond_id"})].to_numpy(dtype=float)).all():
        raise ValueError("Bond numeric fields must be finite.")
    if frame.bond_id.astype(str).str.strip().eq("").any() or frame.bond_id.duplicated().any():
        raise ValueError("Bond identifiers must be non-empty and unique.")
    if (frame.market_value <= 0).any() or (frame.face_value <= 0).any() or (frame.maturity_years <= 0).any() or (frame.coupon_rate < 0).any():
        raise ValueError("Market value, face value and maturity must be positive; coupon rate cannot be negative.")
    if not frame.frequency.isin([1, 2, 4, 12]).all():
        raise ValueError("Coupon frequency must be an integer in 1, 2, 4 or 12.")
    if (frame.ytm <= -frame.frequency).any():
        raise ValueError("YTM must be greater than minus its compounding frequency.")
    if "credit_spread_bps" not in frame:
        frame["credit_spread_bps"] = 0.0
    elif frame["credit_spread_bps"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Credit spreads must be numeric, not boolean.")
    frame["credit_spread_bps"] = pd.to_numeric(frame.credit_spread_bps, errors="coerce")
    if frame["credit_spread_bps"].isna().any() or not np.isfinite(frame["credit_spread_bps"].to_numpy(dtype=float)).all():
        raise ValueError("Credit spreads must be finite numeric basis-point values.")
    metrics = []
    for row in frame.to_dict("records"):
        risk = bond_risk(row["face_value"], row["coupon_rate"], row["maturity_years"], row["ytm"], int(row["frequency"]))
        mv = float(row["market_value"])
        row_out = {**row, **risk, "portfolio_weight": mv}
        row_out["position_dv01"] = mv * risk["modified_duration"] * 1e-4
        row_out["parallel_up_100bp_pnl"] = mv * (-risk["modified_duration"] * 0.01 + 0.5 * risk["convexity"] * 0.01**2)
        row_out["parallel_down_100bp_pnl"] = mv * (risk["modified_duration"] * 0.01 + 0.5 * risk["convexity"] * 0.01**2)
        metrics.append(row_out)
    out = pd.DataFrame(metrics)
    with np.errstate(over="ignore", invalid="ignore"):
        total_mv = float(out.market_value.sum())
    if not np.isfinite(total_mv) or total_mv <= 0:
        raise ValueError("Total bond portfolio market value must be finite and positive.")
    derived_columns = ["position_dv01", "parallel_up_100bp_pnl", "parallel_down_100bp_pnl"]
    if not np.isfinite(out[derived_columns].to_numpy(dtype=float)).all():
        raise ValueError("Bond portfolio risk aggregation overflowed.")
    out["portfolio_weight"] = out.market_value / total_mv
    portfolio = {
        "market_value": total_mv,
        "weighted_macaulay_duration": float(np.average(out.macaulay_duration, weights=out.market_value)),
        "weighted_modified_duration": float(np.average(out.modified_duration, weights=out.market_value)),
        "weighted_convexity": float(np.average(out.convexity, weights=out.market_value)),
        "portfolio_dv01": float(out.position_dv01.sum()),
        "parallel_up_100bp_approx_pnl": float(out.parallel_up_100bp_pnl.sum()),
        "parallel_down_100bp_approx_pnl": float(out.parallel_down_100bp_pnl.sum()),
        "weighted_yield_to_maturity": float(np.average(out.ytm, weights=out.market_value)),
        "weighted_credit_spread_bps": float(np.average(out.credit_spread_bps, weights=out.market_value)),
    }
    if curve is not None:
        krd_rows = []
        for row in out.to_dict("records"):
            krd = key_rate_durations(row["face_value"], row["coupon_rate"], row["maturity_years"],
                                     int(row["frequency"]), curve, row["credit_spread_bps"], key_rate_bump_bps)
            krd["position_dv01"] = krd.dv01_per_face * row["market_value"] / row["face_value"]
            krd["bond_id"] = row["bond_id"]
            krd_rows.append(krd)
        all_krd = pd.concat(krd_rows, ignore_index=True)
        aggregate = all_krd.groupby("tenor_years", as_index=False).position_dv01.sum()
        portfolio["key_rate_dv01"] = aggregate.to_dict("records")
        return out, portfolio, aggregate
    return out, portfolio, pd.DataFrame()


def stress_curve_portfolio(bonds, curve, parallel_bps=100.0, spread_widening_bps=100.0):
    parallel_bps = _finite(parallel_bps, "Parallel rate shock")
    spread_widening_bps = _finite(spread_widening_bps, "Credit spread widening")
    if spread_widening_bps < 0:
        raise ValueError("Credit spread widening must be non-negative.")
    frame = pd.DataFrame(bonds).copy()
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("Bond universe must be non-empty with unique columns.")
    # Reuse the complete holding validation before any curve repricing.
    frame, _, _ = analyze_bond_universe(frame)
    base_curve = _validate_curve(curve)
    rows = []
    for row in frame.to_dict("records"):
        spread = float(row.get("credit_spread_bps", 0.0) or 0.0)
        base = curve_price(row["face_value"], row["coupon_rate"], row["maturity_years"],
                           int(row["frequency"]), base_curve, spread)
        shocked_curve = base_curve.copy()
        shocked_curve["zero_rate"] += float(parallel_bps) / 10000.0
        rate_up = curve_price(row["face_value"], row["coupon_rate"], row["maturity_years"],
                              int(row["frequency"]), shocked_curve, spread)
        credit_up = curve_price(row["face_value"], row["coupon_rate"], row["maturity_years"],
                                int(row["frequency"]), base_curve, spread + float(spread_widening_bps))
        scale = float(row["market_value"]) / base
        rows.append({"bond_id": row["bond_id"], "base_value": float(row["market_value"]),
                     "parallel_rate_shock_pnl": (rate_up - base) * scale,
                     "credit_spread_shock_pnl": (credit_up - base) * scale,
                     "combined_shock_pnl": (credit_up - base) * scale + (rate_up - base) * scale})
    result = pd.DataFrame(rows)
    if result.empty or not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Bond stress scenario calculations overflowed or produced non-finite values.")
    return result



def build_curve_stress_scenarios(curve, shock_bps=100.0):
    """Create transparent node-level parallel, slope and curvature shock curves."""
    base = _validate_curve(curve)
    shock = _finite(shock_bps, "Curve stress shock")
    if shock <= 0 or shock > 5000:
        raise ValueError("Curve stress shock must be >0 and <=5000 bps.")
    tenors = base["tenor_years"].to_numpy(dtype=float)
    scale = (tenors - tenors.min()) / max(float(tenors.max() - tenors.min()), 1e-12)
    short_weight = 1.0 - scale
    long_weight = scale
    belly = np.exp(-0.5 * ((scale - 0.5) / 0.22) ** 2)
    wing = 1.0 - belly
    bps = shock / 10000.0
    shocks = {
        "Parallel Bear": np.full(len(base), bps),
        "Parallel Bull": np.full(len(base), -bps),
        "Bear Steepener": bps * (0.25 * short_weight + 1.00 * long_weight),
        "Bull Steepener": -bps * (1.00 * short_weight + 0.25 * long_weight),
        "Bear Flattener": bps * (1.00 * short_weight + 0.25 * long_weight),
        "Bull Flattener": -bps * (0.25 * short_weight + 1.00 * long_weight),
        "Butterfly Widening": bps * (wing - belly),
        "Butterfly Narrowing": -bps * (wing - belly),
    }
    return {name: base.assign(zero_rate=base.zero_rate.to_numpy(dtype=float) + values)
            for name, values in shocks.items()}


def stress_curve_scenarios(bonds, curve, shock_bps=100.0, spread_widening_bps=100.0):
    """Full-repricing P&L under parallel, slope, curvature and credit spread scenarios."""
    detail, _, _ = analyze_bond_universe(bonds)
    base_curve = _validate_curve(curve)
    scenarios = build_curve_stress_scenarios(base_curve, shock_bps)
    spread_shock = _finite(spread_widening_bps, "Credit spread widening")
    if spread_shock < 0 or spread_shock > 5000:
        raise ValueError("Credit spread widening must be between 0 and 5000 bps.")
    rows = []
    for row in detail.to_dict("records"):
        spread = float(row["credit_spread_bps"])
        base_model = curve_price(row["face_value"], row["coupon_rate"], row["maturity_years"],
                                 int(row["frequency"]), base_curve, spread)
        if not np.isfinite(base_model) or base_model <= 0:
            raise ValueError(f"Invalid base curve value for {row['bond_id']}.")
        scale = float(row["market_value"]) / base_model
        for name, shocked_curve in scenarios.items():
            shocked = curve_price(row["face_value"], row["coupon_rate"], row["maturity_years"],
                                  int(row["frequency"]), shocked_curve, spread)
            spread_value = curve_price(row["face_value"], row["coupon_rate"], row["maturity_years"],
                                       int(row["frequency"]), base_curve, spread + spread_shock)
            combined = curve_price(row["face_value"], row["coupon_rate"], row["maturity_years"],
                                   int(row["frequency"]), shocked_curve, spread + spread_shock)
            rows.append({
                "Scenario": name, "Bond": row["bond_id"], "Market Value": float(row["market_value"]),
                "Rate Shock P&L": (shocked - base_model) * scale,
                "Spread Shock P&L": (spread_value - base_model) * scale,
                "Combined Shock P&L": (combined - base_model) * scale,
                "Combined Return %": (combined / base_model - 1.0) * 100.0,
            })
    result = pd.DataFrame(rows)
    if result.empty or not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Stress scenario outputs are not finite.")
    return result
