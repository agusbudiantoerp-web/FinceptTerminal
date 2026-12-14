from __future__ import annotations

import numpy as np
import pandas as pd


GROUP_COLUMNS = {"sector": "Sector", "industry": "Industry", "issuer": "Issuer", "account": "Account"}


def calculate_concentration_stress(
    holdings: pd.DataFrame,
    shocks: dict[str, float],
    *,
    total_market_value: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Apply explicit group-level percentage shocks to the latest holdings snapshot.

    Shock values are signed percentages: -20 means a 20% loss, +10 a 10% gain.
    Unspecified groups receive a zero shock. This is a deterministic scenario,
    not a forecast, VaR estimate, or probability-weighted loss.
    """
    if not isinstance(holdings, pd.DataFrame) or holdings.empty:
        raise ValueError("Holdings must be a non-empty DataFrame.")
    required = {"Symbol", "Market Value"}
    if not required.issubset(holdings.columns):
        raise ValueError("Holdings must contain Symbol and Market Value.")
    if not isinstance(shocks, dict) or not shocks:
        raise ValueError("At least one group shock mapping is required.")
    unknown = set(shocks) - set(GROUP_COLUMNS)
    if unknown:
        raise ValueError("Unknown stress dimensions: " + ", ".join(sorted(unknown)))

    data = holdings.copy()
    if data[["Symbol", "Market Value"]].isna().any().any():
        raise ValueError("Symbol and Market Value cannot be missing.")
    if data["Symbol"].astype(str).str.strip().eq("").any():
        raise ValueError("Symbol cannot be blank.")
    if data["Market Value"].map(lambda x: isinstance(x, (bool, np.bool_))).any():
        raise ValueError("Market Value must be numeric, not boolean.")
    data["Market Value"] = pd.to_numeric(data["Market Value"], errors="coerce")
    values = data["Market Value"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Market Value must be finite and greater than zero.")

    shock_values: dict[str, float] = {}
    for dimension, raw in shocks.items():
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"Shock for {dimension} must be numeric, not boolean.")
        try:
            shock = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Shock for {dimension} must be numeric.") from exc
        if not np.isfinite(shock) or not -100.0 <= shock <= 100.0:
            raise ValueError(f"Shock for {dimension} must be finite and between -100% and 100%.")
        shock_values[dimension] = shock

    if total_market_value is None:
        total = float(values.sum())
    else:
        if isinstance(total_market_value, (bool, np.bool_)):
            raise ValueError("Total market value must be numeric, not boolean.")
        total = float(total_market_value)
        if not np.isfinite(total) or total <= 0 or not np.isclose(total, values.sum(), rtol=1e-9, atol=1e-8):
            raise ValueError("Total market value must reconcile to the supplied holdings.")

    dimensions = list(shock_values)
    for dimension in dimensions:
        column = GROUP_COLUMNS[dimension]
        if column not in data:
            raise ValueError(f"Holdings are missing classification column {column}.")
        data[column] = data[column].fillna("UNCLASSIFIED").astype(str).str.strip()
        data.loc[data[column].eq(""), column] = "UNCLASSIFIED"

    # A position is shocked once per supplied dimension. Additive group shocks
    # are intentionally capped at -100% to avoid losses exceeding invested value.
    per_dimension = []
    for dimension, shock in shock_values.items():
        column = GROUP_COLUMNS[dimension]
        grouped = data.groupby(column, dropna=False)["Market Value"].sum().rename("Exposure").reset_index()
        grouped["Dimension"] = dimension.title()
        grouped["Group"] = grouped[column].astype(str)
        grouped["Shock %"] = shock
        grouped["P&L Impact"] = grouped["Exposure"] * shock / 100.0
        per_dimension.append(grouped[["Dimension", "Group", "Exposure", "Shock %", "P&L Impact"]])
    dimension_detail = pd.concat(per_dimension, ignore_index=True)

    position_shock = np.zeros(len(data), dtype=float)
    for dimension, shock in shock_values.items():
        column = GROUP_COLUMNS[dimension]
        position_shock += data[column].astype(str).map(
            data.groupby(column, dropna=False)["Market Value"].sum().mul(0).add(shock)
        ).to_numpy(dtype=float)
    position_shock = np.maximum(position_shock, -100.0)
    data["Scenario Shock %"] = position_shock
    data["Scenario P&L"] = data["Market Value"] * position_shock / 100.0
    data["Scenario Value"] = data["Market Value"] + data["Scenario P&L"]
    result = data[["Symbol", "Market Value", "Scenario Shock %", "Scenario P&L", "Scenario Value"]].copy()
    pnl = float(result["Scenario P&L"].sum())
    ending_value = float(result["Scenario Value"].sum())
    loss_pct = pnl / total * 100.0
    if not np.isfinite([pnl, ending_value, loss_pct]).all() or ending_value < -1e-8:
        raise ValueError("Stress scenario produced invalid portfolio totals.")
    summary = {
        "total_market_value": total,
        "scenario_pnl": pnl,
        "scenario_value": ending_value,
        "scenario_return_pct": loss_pct,
        "loss_amount": max(0.0, -pnl),
        "dimensions": len(dimensions),
        "position_detail": result.sort_values("Scenario P&L").reset_index(drop=True),
        "dimension_detail": dimension_detail.sort_values("P&L Impact").reset_index(drop=True),
    }
    # Dimension detail is a separate attribution view and can overlap across
    # dimensions; only position_detail is the additive portfolio P&L bridge.
    if not np.isclose(float(result["Scenario P&L"].sum()), pnl, atol=1e-8):
        raise ValueError("Position-level stress impacts do not reconcile.")
    return result, summary
