from __future__ import annotations

import math
from typing import Iterable


def validate_option_chain(rows: Iterable[dict], require_open_interest: bool = False) -> list[dict]:
    """Normalize and validate option-chain rows. IV inputs are percentage points."""
    required = {"strike", "ce_iv", "pe_iv"}
    if require_open_interest:
        required.update({"ce_oi", "pe_oi"})
    normalized = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {index}: each option-chain row must be an object.")
        missing = sorted(required.difference(row))
        if missing:
            raise ValueError(f"Row {index}: missing fields: {', '.join(missing)}.")
        item = dict(row)
        for key in required:
            try:
                value = float(item[key])
            except (TypeError, ValueError):
                raise ValueError(f"Row {index}: {key} must be numeric.") from None
            if not math.isfinite(value):
                raise ValueError(f"Row {index}: {key} must be finite.")
            item[key] = value
        if item["strike"] <= 0:
            raise ValueError(f"Row {index}: strike must be greater than zero.")
        for key in ("ce_iv", "pe_iv"):
            if not 0 < item[key] <= 500:
                raise ValueError(f"Row {index}: {key} must be greater than 0 and at most 500 percent.")
        if require_open_interest:
            for key in ("ce_oi", "pe_oi"):
                if item[key] < 0:
                    raise ValueError(f"Row {index}: {key} cannot be negative.")
        normalized.append(item)
    if not normalized:
        raise ValueError("Option chain must contain at least one row.")
    strikes = [row["strike"] for row in normalized]
    if len(strikes) != len(set(strikes)):
        raise ValueError("Option chain contains duplicate strike prices.")
    return sorted(normalized, key=lambda row: row["strike"])



def group_surface_csv(frame) -> list[dict]:
    """Convert a surface CSV with expiry, days_to_expiry and chain columns to engine payload."""
    required = {"expiry", "days_to_expiry", "strike", "ce_iv", "pe_iv"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Surface CSV missing columns: {', '.join(missing)}.")
    expiries = []
    for expiry, group in frame.groupby("expiry", sort=True):
        if not str(expiry).strip():
            raise ValueError("Surface CSV contains an empty expiry label.")
        days_values = group["days_to_expiry"].dropna().unique()
        if len(days_values) != 1:
            raise ValueError(f"Expiry {expiry}: days_to_expiry must have one consistent value.")
        try:
            days = int(days_values[0])
        except (TypeError, ValueError):
            raise ValueError(f"Expiry {expiry}: days_to_expiry must be an integer.") from None
        if days <= 0 or float(days_values[0]) != days:
            raise ValueError(f"Expiry {expiry}: days_to_expiry must be a positive integer.")
        chain = group[["strike", "ce_iv", "pe_iv"]].to_dict(orient="records")
        expiries.append({
            "expiry": str(expiry).strip(),
            "days_to_expiry": days,
            "chain": validate_option_chain(chain),
        })
    if not expiries:
        raise ValueError("Surface CSV contains no expiry rows.")
    return expiries
