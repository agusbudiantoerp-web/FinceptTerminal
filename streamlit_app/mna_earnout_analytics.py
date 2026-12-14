from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd


def build_tiered_earnout_sensitivity(
    base_price: float,
    tiers: Sequence[dict],
    probabilities: Sequence[float],
    discount_rates: Sequence[float],
    payment_year: int,
) -> pd.DataFrame:
    """Value mutually exclusive earnout tiers across probability and discount-rate cases.

    Probabilities and discount rates are decimals (e.g. 0.25 and 0.10).
    Returns nominal and discounted probability-weighted consideration by scenario.
    """
    def finite(value: object, label: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{label} must be finite numeric")
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be finite numeric") from exc
        if not math.isfinite(result):
            raise ValueError(f"{label} must be finite numeric")
        return result

    base = finite(base_price, "base_price")
    year = int(payment_year)
    if base < 0 or year < 1 or year != payment_year:
        raise ValueError("base_price must be nonnegative and payment_year a positive integer")
    if len(tiers) < 2 or len(tiers) != len(probabilities):
        raise ValueError("Provide at least two tiers and one probability per tier")
    payments = []
    thresholds = []
    for i, tier in enumerate(tiers):
        threshold = finite(tier.get("threshold"), f"tier {i + 1} threshold")
        payment = finite(tier.get("payment"), f"tier {i + 1} payment")
        if threshold < 0 or payment < 0:
            raise ValueError("Tier thresholds and payments must be nonnegative")
        thresholds.append(threshold)
        payments.append(payment)
    if thresholds != sorted(thresholds):
        raise ValueError("Tier thresholds must be in ascending order")
    probs = [finite(p, "probability") for p in probabilities]
    if any(p < 0 or p > 1 for p in probs) or not math.isclose(sum(probs), 1.0, abs_tol=1e-8):
        raise ValueError("Probabilities must be between 0 and 1 and sum to 1")
    rates = [finite(r, "discount_rate") for r in discount_rates]
    if not rates or any(r < 0 or r > 1 for r in rates):
        raise ValueError("Discount rates must be between 0 and 1")

    rows = []
    for rate in rates:
        discount_factor = (1.0 + rate) ** year
        nominal_expected = sum(p * payment for p, payment in zip(probs, payments))
        expected_pv = nominal_expected / discount_factor
        rows.append({
            "Discount rate (%)": rate * 100.0,
            "Payment year": year,
            "Expected earnout (nominal)": nominal_expected,
            "Expected earnout PV": expected_pv,
            "Base consideration": base,
            "Total consideration PV": base + expected_pv,
            "Maximum contingent payment": max(payments),
        })
    return pd.DataFrame(rows).sort_values("Discount rate (%)").reset_index(drop=True)