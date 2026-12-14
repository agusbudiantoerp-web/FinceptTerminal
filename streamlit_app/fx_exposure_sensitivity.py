from __future__ import annotations

import math
import pandas as pd


def calculate_fx_exposure_sensitivity(
    positions: pd.DataFrame,
    shocks_pct: dict[str, float],
    *,
    base_currency: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Translate spot FX shocks into deterministic base-currency position impacts.

    Shocks are signed percentage changes in the base-currency value of one unit
    of each foreign currency. Base-currency cash is excluded because this
    function only receives security positions.
    """
    if not isinstance(positions, pd.DataFrame) or positions.empty:
        raise ValueError("Positions must be a non-empty DataFrame.")
    required = {"Symbol", "Currency", "Market Value (Base)"}
    missing = required - set(positions.columns)
    if missing:
        raise ValueError("Positions missing columns: " + ", ".join(sorted(missing)))
    if not isinstance(shocks_pct, dict) or not shocks_pct:
        raise ValueError("At least one currency shock is required.")
    base = str(base_currency or "").strip().upper()
    if len(base) != 3 or not base.isalpha():
        raise ValueError("Base currency must be a three-letter code.")

    data = positions[list(required)].copy()
    data["Symbol"] = data["Symbol"].astype(str).str.strip().str.upper()
    data["Currency"] = data["Currency"].astype(str).str.strip().str.upper()
    if data[["Symbol", "Currency", "Market Value (Base)"]].isna().any().any():
        raise ValueError("Symbol, Currency and base market value cannot be missing.")
    if data["Symbol"].eq("").any() or data["Currency"].str.len().ne(3).any():
        raise ValueError("Symbol and three-letter currency codes are required.")
    if data["Market Value (Base)"].map(lambda v: isinstance(v, bool)).any():
        raise ValueError("Base market value must be numeric, not boolean.")
    data["Market Value (Base)"] = pd.to_numeric(data["Market Value (Base)"], errors="coerce")
    values = data["Market Value (Base)"].to_numpy(dtype=float)
    if not all(math.isfinite(float(v)) and v >= 0 for v in values):
        raise ValueError("Base market values must be finite and non-negative.")

    normalized = {}
    for currency, raw in shocks_pct.items():
        code = str(currency).strip().upper()
        if len(code) != 3 or not code.isalpha():
            raise ValueError("Shock keys must be three-letter currency codes.")
        if isinstance(raw, bool):
            raise ValueError(f"FX shock for {code} cannot be boolean.")
        try:
            shock = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"FX shock for {code} must be numeric.") from exc
        if not math.isfinite(shock) or not -100.0 <= shock <= 100.0:
            raise ValueError(f"FX shock for {code} must be finite and between -100% and 100%.")
        if code not in set(data["Currency"]):
            raise ValueError(f"No position exposure found for currency {code}.")
        if code == base and shock != 0.0:
            raise ValueError("Base-currency positions cannot receive an FX shock.")
        normalized[code] = shock

    data["FX Shock %"] = data["Currency"].map(normalized).fillna(0.0)
    data.loc[data["Currency"].eq(base), "FX Shock %"] = 0.0
    data["FX P&L Impact (Base)"] = data["Market Value (Base)"] * data["FX Shock %"] / 100.0
    data["Stressed Market Value (Base)"] = data["Market Value (Base)"] + data["FX P&L Impact (Base)"]
    detail = data.sort_values("FX P&L Impact (Base)").reset_index(drop=True)

    currency_rows = []
    for currency, group in data.groupby("Currency", sort=True):
        exposure = float(group["Market Value (Base)"].sum())
        shock = float(normalized.get(currency, 0.0))
        impact = exposure * shock / 100.0
        currency_rows.append({
            "Currency": currency,
            "Base Market Value": exposure,
            "FX Shock %": shock,
            "FX P&L Impact (Base)": impact,
            "Stressed Market Value (Base)": exposure + impact,
        })
    summary_frame = pd.DataFrame(currency_rows)
    total_exposure = float(data["Market Value (Base)"].sum())
    total_impact = float(detail["FX P&L Impact (Base)"].sum())
    stressed_value = total_exposure + total_impact
    if not all(math.isfinite(x) for x in (total_exposure, total_impact, stressed_value)):
        raise ValueError("FX sensitivity aggregation overflowed.")
    if not math.isclose(total_impact, float(summary_frame["FX P&L Impact (Base)"].sum()), rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("Currency-level FX impacts do not reconcile to position-level impacts.")
    summary = {
        "base_exposure": total_exposure,
        "fx_pnl_impact": total_impact,
        "stressed_market_value": stressed_value,
        "return_pct": total_impact / total_exposure * 100.0 if total_exposure else 0.0,
    }
    return detail, summary_frame, summary
