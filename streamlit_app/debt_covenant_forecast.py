from __future__ import annotations

import numpy as np
import pandas as pd

FACILITY_FIELDS = ["Facility ID", "Entity", "Currency", "Facility Limit", "Drawn Amount", "Status"]
COVENANT_FIELDS = ["Covenant ID", "Facility ID", "Metric", "Operator", "Threshold", "Unit", "Effective From", "Effective To"]
FORECAST_FIELDS = ["Forecast ID", "Facility ID", "Covenant ID", "Scenario", "Period", "Metric Value", "Evidence Reference"]


def _clean(frame: pd.DataFrame, fields: list[str], label: str, optional: set[str] | None = None) -> pd.DataFrame:
    optional = optional or set()
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label} data is required.")
    if frame.columns.duplicated().any():
        raise ValueError(f"{label} has duplicate columns.")
    missing = [x for x in fields if x not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {', '.join(missing)}")
    out = frame[fields].copy()
    for col in fields:
        if col in optional:
            continue
        if out[col].isna().any() or out[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"{label}: {col} cannot be blank.")
    return out


def forecast_covenant_headroom(facilities: pd.DataFrame, covenants: pd.DataFrame,
                               forecasts: pd.DataFrame) -> dict[str, pd.DataFrame]:
    f = _clean(facilities, FACILITY_FIELDS, "Facilities")
    c = _clean(covenants, COVENANT_FIELDS, "Covenants", {"Effective To"})
    p = _clean(forecasts, FORECAST_FIELDS, "Forecasts")
    for frame, key, label in [(f, "Facility ID", "facility"), (c, "Covenant ID", "covenant"), (p, "Forecast ID", "forecast")]:
        if frame[key].astype(str).duplicated().any():
            raise ValueError(f"Duplicate {label} ID.")
    if not c["Facility ID"].astype(str).isin(f["Facility ID"].astype(str)).all():
        raise ValueError("Covenant references an unknown facility.")
    if not p["Facility ID"].astype(str).isin(f["Facility ID"].astype(str)).all():
        raise ValueError("Forecast references an unknown facility.")
    cmap = c.set_index(c["Covenant ID"].astype(str))["Facility ID"].astype(str).to_dict()
    if p.apply(lambda r: cmap.get(str(r["Covenant ID"])) != str(r["Facility ID"]), axis=1).any():
        raise ValueError("Forecast facility and covenant references do not match.")
    for col in ["Facility Limit", "Drawn Amount"]:
        f[col] = pd.to_numeric(f[col], errors="raise")
        if (~np.isfinite(f[col])).any() or (f[col] < 0).any():
            raise ValueError(f"{col} must be finite and non-negative.")
    if (f["Facility Limit"] <= 0).any() or (f["Drawn Amount"] > f["Facility Limit"]).any():
        raise ValueError("Facility limit must be positive and drawn amount cannot exceed limit.")
    if not f["Status"].astype(str).str.upper().isin(["ACTIVE", "INACTIVE", "CANCELLED", "EXPIRED"]).all():
        raise ValueError("Facility status must be ACTIVE, INACTIVE, CANCELLED or EXPIRED.")
    if c["Covenant ID"].astype(str).duplicated().any():
        raise ValueError("Duplicate covenant ID.")
    c["Threshold"] = pd.to_numeric(c["Threshold"], errors="raise")
    if (~np.isfinite(c["Threshold"])).any():
        raise ValueError("Covenant thresholds must be finite.")
    if not c["Operator"].isin([">=", "<=", ">", "<"]).all():
        raise ValueError("Covenant operator must be >=, <=, > or <.")
    c["Effective From"] = pd.to_datetime(c["Effective From"], errors="raise").dt.normalize()
    c["Effective To"] = pd.to_datetime(c["Effective To"], errors="coerce").dt.normalize()
    if (c["Effective To"].notna() & (c["Effective To"] < c["Effective From"])).any():
        raise ValueError("Effective To cannot precede Effective From.")
    p["Metric Value"] = pd.to_numeric(p["Metric Value"], errors="raise")
    if (~np.isfinite(p["Metric Value"])).any():
        raise ValueError("Forecast metric values must be finite.")
    p["Period"] = pd.to_datetime(p["Period"], errors="raise").dt.normalize()
    if p["Scenario"].astype(str).str.strip().eq("").any():
        raise ValueError("Scenario cannot be blank.")
    out = p.merge(c, on=["Covenant ID", "Facility ID"], how="left", validate="many_to_one")
    out["In Effect"] = (out["Period"] >= out["Effective From"]) & (out["Effective To"].isna() | (out["Period"] <= out["Effective To"]))
    op = out["Operator"]
    out["Breach"] = np.select(
        [op.eq(">="), op.eq(">"), op.eq("<="), op.eq("<")],
        [out["Metric Value"] < out["Threshold"], out["Metric Value"] <= out["Threshold"],
         out["Metric Value"] > out["Threshold"], out["Metric Value"] >= out["Threshold"]], default=False
    ).astype(bool) & out["In Effect"]
    out["Headroom"] = np.where(op.isin([">=", ">"]), out["Metric Value"] - out["Threshold"], out["Threshold"] - out["Metric Value"])
    out["Headroom % of Threshold"] = np.where(out["Threshold"].abs() > 1e-12, out["Headroom"] / out["Threshold"].abs() * 100, np.nan)
    out["Result"] = np.select([~out["In Effect"], out["Breach"]], ["OUT OF EFFECT", "BREACH"], default="COMPLIANT")
    out = out.merge(f[["Facility ID", "Entity", "Currency", "Facility Limit", "Drawn Amount", "Status"]], on="Facility ID", how="left", validate="many_to_one")
    out["Risk Level"] = np.select([out["Result"].eq("BREACH"), out["Headroom"] <= 0.05 * out["Threshold"].abs()], ["BREACH", "LOW HEADROOM"], default="WITHIN HEADROOM")
    summary = out.groupby(["Scenario", "Currency", "Result"], as_index=False).agg(**{
        "Forecast Observations": ("Forecast ID", "count"),
        "Breaches": ("Breach", "sum"),
        "Minimum Headroom": ("Headroom", "min"),
    })
    worst = out.sort_values(["Scenario", "Facility ID", "Covenant ID", "Period"]).groupby(
        ["Scenario", "Facility ID", "Covenant ID"], as_index=False
    ).agg(**{
        "Worst Headroom": ("Headroom", "min"),
        "Breach Periods": ("Breach", "sum"),
        "Forecast Periods": ("Forecast ID", "count"),
    })
    return {"forecast": out.sort_values(["Scenario", "Period", "Facility ID", "Covenant ID"]),
            "scenario_summary": summary, "worst_case": worst, "facilities": f}
