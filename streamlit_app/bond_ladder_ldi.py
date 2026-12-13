from __future__ import annotations

import numpy as np
import pandas as pd


def _finite(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be numeric, not boolean.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be finite numeric.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{label} must be finite numeric.")
    return number


def _date(value, label):
    d = pd.to_datetime(value, errors="coerce")
    if pd.isna(d):
        raise ValueError(f"{label} must be a valid date.")
    return pd.Timestamp(d).normalize()


def _cashflow_pv(frame, as_of, rate):
    if frame.empty:
        return 0.0, 0.0
    years = (pd.to_datetime(frame.payment_date) - as_of).dt.days.to_numpy(dtype=float) / 365.0
    if (years < -1e-10).any():
        raise ValueError("Cash-flow dates cannot precede the valuation date.")
    cf = frame.cashflow.to_numpy(dtype=float)
    discount = np.power(1.0 + rate, years)
    pv = cf / discount
    total = float(pv.sum())
    duration = float(np.sum(years * pv) / total) if total > 0 else 0.0
    return total, duration


def build_bond_cashflows(holdings, as_of_date):
    as_of = _date(as_of_date, "Valuation date")
    frame = pd.DataFrame(holdings).copy()
    required = {"bond_id", "coupon_rate", "maturity_date", "face_value", "quantity", "frequency"}
    if not required.issubset(frame.columns):
        raise ValueError("Bond holdings missing: " + ", ".join(sorted(required - set(frame.columns))))
    rows = []
    months_by_frequency = {1: 12, 2: 6, 4: 3, 12: 1}
    for row in frame.to_dict("records"):
        bond_id = str(row["bond_id"]).strip()
        coupon = float(row["coupon_rate"])
        face = float(row["face_value"])
        quantity = float(row["quantity"])
        frequency = int(row["frequency"])
        maturity = _date(row["maturity_date"], f"{bond_id} maturity")
        if not bond_id or not np.isfinite([coupon, face, quantity]).all() or coupon < 0 or face <= 0 or quantity <= 0:
            raise ValueError("Bond ID, coupon, face value and quantity are invalid.")
        if frequency not in months_by_frequency:
            raise ValueError("Coupon frequency must be 1, 2, 4 or 12.")
        if maturity <= as_of:
            raise ValueError(f"{bond_id} maturity must be after valuation date.")
        months = months_by_frequency[frequency]
        coupon_dates = []
        date = maturity
        while date > as_of:
            coupon_dates.append(date)
            date = date - pd.DateOffset(months=months)
        coupon_dates.reverse()
        coupon_cash = face * quantity * coupon / frequency
        for payment_date in coupon_dates:
            rows.append({"payment_date": payment_date, "instrument_id": bond_id,
                         "event_type": "Coupon", "cashflow": coupon_cash})
        rows.append({"payment_date": maturity, "instrument_id": bond_id,
                     "event_type": "Principal", "cashflow": face * quantity})
    return pd.DataFrame(rows, columns=["payment_date", "instrument_id", "event_type", "cashflow"]).sort_values(
        ["payment_date", "instrument_id", "event_type"]
    ).reset_index(drop=True)


def validate_liabilities(liabilities, as_of_date):
    as_of = _date(as_of_date, "Valuation date")
    frame = pd.DataFrame(liabilities).copy()
    required = {"liability_id", "due_date", "amount"}
    if not required.issubset(frame.columns):
        raise ValueError("Liability schedule missing: " + ", ".join(sorted(required - set(frame.columns))))
    frame["due_date"] = pd.to_datetime(frame.due_date, errors="coerce")
    frame["amount"] = pd.to_numeric(frame.amount, errors="coerce")
    if frame[["due_date", "amount"]].isna().any().any() or not np.isfinite(frame.amount).all():
        raise ValueError("Liability dates and amounts must be valid finite values.")
    if frame.liability_id.astype(str).str.strip().eq("").any() or frame.liability_id.duplicated().any():
        raise ValueError("Liability identifiers must be non-empty and unique.")
    if (frame.amount <= 0).any() or (frame.due_date.dt.normalize() <= as_of).any():
        raise ValueError("Liabilities must have positive amounts and due dates after valuation date.")
    return frame.rename(columns={"due_date": "payment_date"}).assign(
        instrument_id=lambda x: x.liability_id.astype(str), event_type="Liability",
        cashflow=lambda x: x.amount.astype(float)
    )[["payment_date", "instrument_id", "event_type", "cashflow"]].sort_values(
        ["payment_date", "instrument_id"]
    ).reset_index(drop=True)


def analyze_bond_ladder(holdings, liabilities, as_of_date, discount_rate=0.05, rate_shock_bps=100.0):
    as_of = _date(as_of_date, "Valuation date")
    rate = float(discount_rate)
    shock = float(rate_shock_bps) / 10000.0
    if not np.isfinite([rate, shock]).all() or rate <= -1 or rate + shock <= -1 or rate - shock <= -1:
        raise ValueError("Discount rate and shocked rates must be finite and greater than -100%.")
    assets = build_bond_cashflows(holdings, as_of)
    liabs = validate_liabilities(liabilities, as_of)
    asset_pv, asset_duration = _cashflow_pv(assets.rename(columns={"cashflow":"cashflow"}), as_of, rate)
    liability_pv, liability_duration = _cashflow_pv(liabs, as_of, rate)
    combined = pd.concat([
        assets.assign(side="Asset"),
        liabs.assign(side="Liability")
    ], ignore_index=True)
    combined["year_bucket"] = pd.to_datetime(combined.payment_date).dt.year
    pivot = combined.pivot_table(index="year_bucket", columns=["side", "event_type"], values="cashflow",
                                 aggfunc="sum", fill_value=0.0)
    pivot.columns = [" ".join(str(x) for x in col) for col in pivot.columns]
    ladder = pivot.reset_index()
    asset_cols = [c for c in ladder.columns if c.startswith("Asset ")]
    liability_cols = [c for c in ladder.columns if c.startswith("Liability ")]
    ladder["asset_cashflow"] = ladder[asset_cols].sum(axis=1) if asset_cols else 0.0
    ladder["liability_cashflow"] = ladder[liability_cols].sum(axis=1) if liability_cols else 0.0
    ladder["net_cashflow"] = ladder.asset_cashflow - ladder.liability_cashflow
    ladder["coverage_ratio"] = np.where(ladder.liability_cashflow > 0,
                                         ladder.asset_cashflow / ladder.liability_cashflow, np.nan)
    ladder["cumulative_net_cashflow"] = ladder.net_cashflow.cumsum()
    def pv_at(y):
        return _cashflow_pv(assets, as_of, y)[0] - _cashflow_pv(liabs, as_of, y)[0]
    surplus = asset_pv - liability_pv
    pv_up = pv_at(rate + shock)
    pv_down = pv_at(rate - shock)
    summary = {
        "asset_pv": asset_pv, "liability_pv": liability_pv, "economic_surplus": surplus,
        "asset_macaulay_duration": asset_duration, "liability_macaulay_duration": liability_duration,
        "duration_gap_years": asset_duration - liability_duration,
        "surplus_dv01": (pv_down - pv_up) / 2.0,
        "surplus_convexity": (pv_up + pv_down - 2.0 * surplus) / (surplus * shock * shock) if abs(surplus) > 1e-12 and shock > 0 else np.nan,
        "total_asset_cashflow": float(assets.cashflow.sum()),
        "total_liability_cashflow": float(liabs.cashflow.sum()),
        "first_asset_payment": assets.payment_date.min().date().isoformat() if not assets.empty else None,
        "last_asset_payment": assets.payment_date.max().date().isoformat() if not assets.empty else None,
    }
    return assets, liabs, ladder, summary


def build_dated_cashflow_matching(asset_cashflows, liability_cashflows):
    """Measure cumulative dated asset cash available against liability payments."""
    assets = pd.DataFrame(asset_cashflows).copy()
    liabilities = pd.DataFrame(liability_cashflows).copy()
    required = {"payment_date", "cashflow"}
    if not required.issubset(assets.columns) or not required.issubset(liabilities.columns):
        raise ValueError("Asset and liability cashflows require payment_date and cashflow.")
    rows = []
    for frame, label in ((assets, "Asset"), (liabilities, "Liability")):
        frame["payment_date"] = pd.to_datetime(frame.payment_date, errors="coerce")
        frame["cashflow"] = pd.to_numeric(frame.cashflow, errors="coerce")
        if frame.empty or frame.payment_date.isna().any() or frame.cashflow.isna().any():
            if label == "Asset" and frame.empty:
                continue
            raise ValueError(f"{label} cashflows must contain valid dated amounts.")
        values = frame.cashflow.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{label} cashflows must be finite and non-negative.")
    dates = sorted(set(assets.payment_date.tolist()) | set(liabilities.payment_date.tolist()))
    if not dates:
        raise ValueError("At least one dated cashflow is required.")
    a = assets.groupby("payment_date").cashflow.sum()
    l = liabilities.groupby("payment_date").cashflow.sum()
    result = pd.DataFrame({"payment_date": dates})
    result["asset_cashflow"] = result.payment_date.map(a).fillna(0.0)
    result["liability_cashflow"] = result.payment_date.map(l).fillna(0.0)
    result["net_cashflow"] = result.asset_cashflow - result.liability_cashflow
    result["cumulative_asset_cashflow"] = result.asset_cashflow.cumsum()
    result["cumulative_liability_cashflow"] = result.liability_cashflow.cumsum()
    result["cumulative_surplus"] = result.cumulative_asset_cashflow - result.cumulative_liability_cashflow
    result["cumulative_coverage"] = np.where(
        result.cumulative_liability_cashflow > 0,
        result.cumulative_asset_cashflow / result.cumulative_liability_cashflow, np.nan
    )
    shortfalls = result[result.cumulative_surplus < -1e-8]
    metrics = {
        "total_asset_cashflow": float(result.asset_cashflow.sum()),
        "total_liability_cashflow": float(result.liability_cashflow.sum()),
        "terminal_surplus": float(result.cumulative_surplus.iloc[-1]),
        "minimum_cumulative_surplus": float(result.cumulative_surplus.min()),
        "minimum_cumulative_coverage": float(result.cumulative_coverage.min()) if result.cumulative_coverage.notna().any() else np.nan,
        "first_funding_shortfall_date": shortfalls.payment_date.iloc[0].date().isoformat() if not shortfalls.empty else None,
        "fully_cashflow_matched": bool(shortfalls.empty),
    }
    return result, metrics


def analyze_ldi_rate_scenarios(holdings, liabilities, as_of_date, base_rate=0.05,
                               shocks_bps=(-200, -100, -50, 0, 50, 100, 200)):
    """Parallel-rate sensitivity of economic surplus using full cashflow discounting."""
    as_of = _date(as_of_date, "Valuation date")
    assets = build_bond_cashflows(holdings, as_of)
    liabs = validate_liabilities(liabilities, as_of)
    rows = []
    for shock in shocks_bps:
        shock_value = _finite(shock, "Rate shock")
        rate = float(base_rate) + shock_value / 10000.0
        if rate <= -1:
            raise ValueError("Shocked discount rate must be greater than -100%.")
        asset_pv = _cashflow_pv(assets, as_of, rate)[0]
        liability_pv = _cashflow_pv(liabs, as_of, rate)[0]
        rows.append({
            "Shock (bps)": shock_value, "Discount Rate": rate,
            "Asset PV": asset_pv, "Liability PV": liability_pv,
            "Economic Surplus": asset_pv - liability_pv,
        })
    result = pd.DataFrame(rows).sort_values("Shock (bps)").reset_index(drop=True)
    if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("ALM scenario results must be finite.")
    return result
