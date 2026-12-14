from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = {"Date", "Portfolio Value", "External Flow"}


def calculate_time_weighted_return(valuations: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Geometrically link subperiod returns; each dated external flow is assumed end-of-period."""
    if not isinstance(valuations, pd.DataFrame) or valuations.empty or valuations.columns.has_duplicates:
        raise ValueError("Valuation schedule must be a non-empty DataFrame with unique columns.")
    missing = REQUIRED - set(valuations.columns)
    if missing:
        raise ValueError("Valuation schedule missing: " + ", ".join(sorted(missing)))
    frame = valuations.loc[:, ["Date", "Portfolio Value", "External Flow"]].copy()
    numeric = ["Portfolio Value", "External Flow"]
    if frame[numeric].apply(lambda col: col.map(lambda v: isinstance(v, (bool, np.bool_)))).any().any():
        raise ValueError("Valuation and flow fields must not contain boolean values.")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce", utc=True)
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    if frame.isna().any().any() or not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Dates, portfolio values and external flows must be valid and finite.")
    frame = frame.sort_values("Date").reset_index(drop=True)
    if frame["Date"].duplicated().any() or len(frame) < 2:
        raise ValueError("Provide at least two unique, strictly increasing valuation dates.")
    if (frame["Portfolio Value"] < 0).any():
        raise ValueError("Portfolio values cannot be negative.")
    if not np.isclose(float(frame.loc[0, "External Flow"]), 0.0):
        raise ValueError("The first valuation row must have zero external flow.")
    previous = frame["Portfolio Value"].to_numpy(dtype=float)[:-1]
    ending = frame["Portfolio Value"].to_numpy(dtype=float)[1:]
    flows = frame["External Flow"].to_numpy(dtype=float)[1:]
    if (previous <= 0).any():
        raise ValueError("Each opening subperiod portfolio value must be positive.")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        subperiod = (ending - flows) / previous - 1.0
        growth = 1.0 + subperiod
        linked = float(np.prod(growth) - 1.0)
    if not np.isfinite(subperiod).all() or not np.isfinite(linked).all() or (growth < 0).any():
        raise ValueError("Subperiod return is invalid or below -100%; check valuations and end-of-period flows.")
    frame["Subperiod Return"] = np.nan
    frame.loc[1:, "Subperiod Return"] = subperiod
    frame["Linked Growth Index"] = np.concatenate(([1.0], np.cumprod(growth)))
    if not np.isfinite(frame["Linked Growth Index"].to_numpy(dtype=float)).all():
        raise ValueError("Linked growth index overflowed.")
    summary = {
        "time_weighted_return": linked,
        "subperiod_count": int(len(subperiod)),
        "start_date": frame.loc[0, "Date"],
        "end_date": frame.loc[len(frame) - 1, "Date"],
        "net_external_flows": float(frame["External Flow"].sum()),
        "ending_growth_index": float(frame["Linked Growth Index"].iloc[-1]),
    }
    return frame, summary
