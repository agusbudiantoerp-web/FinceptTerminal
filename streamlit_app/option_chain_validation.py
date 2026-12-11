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
