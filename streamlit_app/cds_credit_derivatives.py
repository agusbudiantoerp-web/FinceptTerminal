from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_inputs(notional: float, maturity: float, coupon_rate: float, hazard_rate: float, recovery_rate: float, risk_free_rate: float, frequency: int) -> None:
    values = [notional, maturity, coupon_rate, hazard_rate, recovery_rate, risk_free_rate]
    if not np.isfinite(values).all():
        raise ValueError("All inputs must be finite.")
    if notional <= 0 or maturity <= 0:
        raise ValueError("Notional and maturity must be positive.")
    if coupon_rate < 0 or hazard_rate < 0 or risk_free_rate <= -1:
        raise ValueError("Rates must be non-negative (risk-free rate must exceed -100%).")
    if not 0 <= recovery_rate < 1:
        raise ValueError("Recovery must be in [0, 1).")
    if frequency not in (1, 2, 4, 12):
        raise ValueError("Frequency must be 1, 2, 4, or 12.")


def cds_survival_curve(hazard_rate: float, maturity: float, steps_per_year: int = 12) -> pd.DataFrame:
    if not np.isfinite([hazard_rate, maturity]).all() or hazard_rate < 0 or maturity <= 0 or steps_per_year < 1:
        raise ValueError("Invalid hazard curve inputs.")
    periods = int(np.ceil(maturity * steps_per_year))
    times = np.linspace(0.0, maturity, periods + 1)
    survival = np.exp(-hazard_rate * times)
    return pd.DataFrame({"year": times, "hazard_rate": np.full(len(times), hazard_rate), "survival_probability": survival})


def cds_valuation(notional: float, maturity: float, coupon_rate: float, hazard_rate: float, recovery_rate: float = 0.4, risk_free_rate: float = 0.04, frequency: int = 4) -> dict:
    _validate_inputs(notional, maturity, coupon_rate, hazard_rate, recovery_rate, risk_free_rate, frequency)
    n = int(np.ceil(maturity * frequency))
    dt = maturity / n
    times = np.arange(1, n + 1, dtype=float) * dt
    starts = times - dt
    survival_start = np.exp(-hazard_rate * starts)
    survival_end = np.exp(-hazard_rate * times)
    default_probability = survival_start - survival_end
    discount = np.exp(-risk_free_rate * (starts + times) / 2.0)
    risky_annuity = float(np.sum(dt * discount * survival_end + 0.5 * dt * discount * default_probability))
    protection_pv_per_unit = float((1.0 - recovery_rate) * np.sum(discount * default_probability))
    par_spread = protection_pv_per_unit / risky_annuity if risky_annuity > 0 else 0.0
    premium_pv = coupon_rate * risky_annuity
    protection_pv = protection_pv_per_unit
    upfront_buyer = protection_pv - premium_pv
    return {
        "periods": pd.DataFrame({"period": np.arange(1, n + 1), "year": times, "survival_probability": survival_end, "default_probability": default_probability, "discount_factor": discount, "premium_accrual_factor": dt}),
        "risky_annuity": risky_annuity,
        "protection_leg_pv_per_unit": protection_pv_per_unit,
        "par_spread": par_spread,
        "par_spread_bps": par_spread * 10000.0,
        "running_coupon_pv_per_unit": premium_pv,
        "buyer_upfront_per_unit": upfront_buyer,
        "buyer_upfront": upfront_buyer * notional,
        "seller_upfront": -upfront_buyer * notional,
        "protection_leg_pv": protection_pv * notional,
        "premium_leg_pv": premium_pv * notional,
        "expected_loss_undiscounted": notional * (1.0 - recovery_rate) * (1.0 - np.exp(-hazard_rate * maturity)),
        "survival_at_maturity": float(np.exp(-hazard_rate * maturity)),
        "default_probability_to_maturity": float(1.0 - np.exp(-hazard_rate * maturity)),
        "spread_dv01_per_unit": risky_annuity * 1e-4,
        "spread_dv01": risky_annuity * notional * 1e-4,
    }


def cds_sensitivity(notional: float, maturity: float, coupon_rate: float, hazard_rate: float, recovery_rate: float, risk_free_rate: float, frequency: int = 4, shock_bps: float = 25.0) -> pd.DataFrame:
    if shock_bps <= 0 or not np.isfinite(shock_bps):
        raise ValueError("Shock must be positive.")
    rows = []
    for label, shift in (("Widen +", shock_bps / 10000.0), ("Base", 0.0), ("Tighten -", -shock_bps / 10000.0)):
        shocked = max(0.0, hazard_rate + shift)
        result = cds_valuation(notional, maturity, coupon_rate, shocked, recovery_rate, risk_free_rate, frequency)
        rows.append({"scenario": label, "hazard_rate": shocked, "par_spread_bps": result["par_spread_bps"], "buyer_upfront": result["buyer_upfront"], "default_probability": result["default_probability_to_maturity"], "survival_probability": result["survival_at_maturity"]})
    return pd.DataFrame(rows)


def cds_portfolio(positions: pd.DataFrame, risk_free_rate: float = 0.04, frequency: int = 4) -> tuple[pd.DataFrame, dict]:
    required = {"trade_id", "direction", "notional", "maturity", "coupon_rate", "hazard_rate", "recovery_rate"}
    missing = required - set(positions.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    rows = []
    for row in positions.to_dict("records"):
        direction = str(row["direction"]).upper().strip()
        if direction not in ("BUY_PROTECTION", "SELL_PROTECTION"):
            raise ValueError(f"Invalid direction for {row['trade_id']}.")
        v = cds_valuation(float(row["notional"]), float(row["maturity"]), float(row["coupon_rate"]), float(row["hazard_rate"]), float(row["recovery_rate"]), risk_free_rate, frequency)
        sign = 1.0 if direction == "BUY_PROTECTION" else -1.0
        rows.append({"trade_id": str(row["trade_id"]), "direction": direction, "notional": float(row["notional"]), "par_spread_bps": v["par_spread_bps"], "buyer_upfront_signed": sign * v["buyer_upfront"], "spread_dv01_signed": sign * v["spread_dv01"], "default_probability": v["default_probability_to_maturity"], "expected_loss_reference": v["expected_loss_undiscounted"]})
    detail = pd.DataFrame(rows)
    summary = {"trade_count": int(len(detail)), "gross_notional": float(detail["notional"].sum()), "net_signed_upfront": float(detail["buyer_upfront_signed"].sum()), "net_spread_dv01": float(detail["spread_dv01_signed"].sum()), "gross_reference_expected_loss": float(detail["expected_loss_reference"].sum())}
    return detail, summary


def sample_cds_positions() -> pd.DataFrame:
    return pd.DataFrame([
        {"trade_id": "CDS-001", "direction": "BUY_PROTECTION", "notional": 10000000, "maturity": 5, "coupon_rate": 0.01, "hazard_rate": 0.02, "recovery_rate": 0.4},
        {"trade_id": "CDS-002", "direction": "SELL_PROTECTION", "notional": 5000000, "maturity": 3, "coupon_rate": 0.01, "hazard_rate": 0.035, "recovery_rate": 0.4},
    ])
