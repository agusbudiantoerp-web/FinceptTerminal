from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "Period", "Sector", "Portfolio Weight", "Portfolio Return",
    "Benchmark Weight", "Benchmark Return",
}


def _finite_numeric(frame: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} must contain numeric values, not booleans.")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("All weights and returns must be finite numeric values.")


def multi_period_brinson_fachler(frame: pd.DataFrame) -> dict[str, pd.DataFrame | dict[str, float]]:
    """Carino-linked multi-period Brinson-Fachler attribution.

    One row per Period/Sector. Weights are period-start decimal portfolio
    weights and benchmark weights; sector returns are simple period returns.
    The linked allocation, selection and interaction effects reconcile to
    geometrically compounded portfolio active return.
    """
    if not isinstance(frame, pd.DataFrame) or not REQUIRED_COLUMNS.issubset(frame.columns):
        missing = sorted(REQUIRED_COLUMNS - set(frame.columns if isinstance(frame, pd.DataFrame) else []))
        raise ValueError("Attribution input is missing required columns: " + ", ".join(missing))
    data = frame[list(REQUIRED_COLUMNS)].copy()
    data["Period"] = data["Period"].astype(str).str.strip()
    data["Sector"] = data["Sector"].astype(str).str.strip()
    if data.empty or data["Period"].eq("").any() or data["Sector"].eq("").any():
        raise ValueError("Period and Sector must be non-empty.")
    _finite_numeric(data, ["Portfolio Weight", "Portfolio Return", "Benchmark Weight", "Benchmark Return"])
    weights = ["Portfolio Weight", "Benchmark Weight"]
    if (data[weights] < 0).any().any() or (data[weights] > 1).any().any():
        raise ValueError("Weights must be between 0 and 1.")
    if (data[["Portfolio Return", "Benchmark Return"]] <= -1).any().any():
        raise ValueError("Sector returns must be greater than -100%.")
    if data.duplicated(["Period", "Sector"]).any():
        raise ValueError("Each Period/Sector pair must be unique.")
    data["Period"] = pd.to_datetime(data["Period"], errors="coerce", utc=True)
    if data["Period"].isna().any():
        raise ValueError("Period values must be valid dates or timestamps.")
    data = data.sort_values(["Period", "Sector"]).reset_index(drop=True)

    period_rows = []
    sector_rows = []
    for period, group in data.groupby("Period", sort=True):
        if not np.isclose(group["Portfolio Weight"].sum(), 1.0, atol=1e-8):
            raise ValueError(f"Portfolio weights must sum to 1.0 in period {period}.")
        if not np.isclose(group["Benchmark Weight"].sum(), 1.0, atol=1e-8):
            raise ValueError(f"Benchmark weights must sum to 1.0 in period {period}.")
        rb = float((group["Benchmark Weight"] * group["Benchmark Return"]).sum())
        rp = float((group["Portfolio Weight"] * group["Portfolio Return"]).sum())
        alloc = (group["Portfolio Weight"] - group["Benchmark Weight"]) * (group["Benchmark Return"] - rb)
        select = group["Benchmark Weight"] * (group["Portfolio Return"] - group["Benchmark Return"])
        interact = (group["Portfolio Weight"] - group["Benchmark Weight"]) * (group["Portfolio Return"] - group["Benchmark Return"])
        effects = alloc + select + interact
        active = rp - rb
        if not np.isclose(float(effects.sum()), active, rtol=1e-9, atol=1e-11):
            raise RuntimeError("Single-period Brinson effects failed to reconcile.")
        for idx, row in group.iterrows():
            sector_rows.append({
                "Period": period, "Sector": row["Sector"],
                "Allocation Effect": float(alloc.loc[idx]),
                "Selection Effect": float(select.loc[idx]),
                "Interaction Effect": float(interact.loc[idx]),
                "Total Active Effect": float(effects.loc[idx]),
            })
        period_rows.append({"Period": period, "Portfolio Return": rp,
                            "Benchmark Return": rb, "Active Return": active,
                            "Allocation Effect": float(alloc.sum()),
                            "Selection Effect": float(select.sum()),
                            "Interaction Effect": float(interact.sum())})
    periods = pd.DataFrame(period_rows)
    sector_effects = pd.DataFrame(sector_rows)
    rp_total = float(np.prod(1.0 + periods["Portfolio Return"].to_numpy()) - 1.0)
    rb_total = float(np.prod(1.0 + periods["Benchmark Return"].to_numpy()) - 1.0)
    active_total = rp_total - rb_total
    delta = periods["Portfolio Return"] - periods["Benchmark Return"]
    numer = np.log1p(periods["Portfolio Return"]) - np.log1p(periods["Benchmark Return"])
    k_t = np.divide(numer, delta, out=1.0 / (1.0 + periods["Benchmark Return"].to_numpy()),
                    where=np.abs(delta.to_numpy()) > 1e-12)
    if not np.isfinite(k_t).all():
        raise ValueError("Carino linking coefficients are not finite.")
    total_delta = rp_total - rb_total
    total_numer = np.log1p(rp_total) - np.log1p(rb_total)
    k_total = float(total_numer / total_delta) if abs(total_delta) > 1e-12 else float(1.0 / (1.0 + rb_total))
    if not np.isfinite(k_total) or abs(k_total) < 1e-15:
        raise ValueError("Carino total linking coefficient is numerically unstable.")
    components = ["Allocation Effect", "Selection Effect", "Interaction Effect"]
    for component in components:
        periods[f"Linked {component}"] = periods[component] * k_t / k_total
    for component in components:
        sector_effects[f"Linked {component}"] = 0.0
    coefficient_by_period = {
        str(period): float(coefficient)
        for period, coefficient in zip(periods["Period"].tolist(), k_t / k_total)
    }
    linked_coefficients = sector_effects["Period"].astype(str).map(coefficient_by_period).to_numpy(dtype=float)
    if not np.isfinite(linked_coefficients).all():
        raise RuntimeError("Unable to map Carino coefficients to sector-period rows.")
    for component in components:
        sector_effects[f"Linked {component}"] = (
            sector_effects[component].to_numpy(dtype=float) * linked_coefficients
        )
    linked = {component: float(periods[f"Linked {component}"].sum()) for component in components}
    linked_total = sum(linked.values())
    if not np.isclose(linked_total, active_total, rtol=1e-8, atol=1e-10):
        raise RuntimeError("Carino-linked effects do not reconcile to compounded active return.")
    summary = {
        "Portfolio Cumulative Return": rp_total,
        "Benchmark Cumulative Return": rb_total,
        "Cumulative Active Return": active_total,
        "Linked Allocation Effect": linked["Allocation Effect"],
        "Linked Selection Effect": linked["Selection Effect"],
        "Linked Interaction Effect": linked["Interaction Effect"],
        "Linked Total Attribution": linked_total,
        "Reconciliation Difference": linked_total - active_total,
        "Periods": int(len(periods)),
        "Sectors": int(data["Sector"].nunique()),
    }
    return {"periods": periods, "sector_effects": sector_effects,
            "summary": summary, "k_total": k_total}
