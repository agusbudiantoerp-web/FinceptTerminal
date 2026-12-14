from __future__ import annotations

from datetime import date
import math
import pandas as pd


def value_fx_cash_balances(
    account: dict,
    balances: list[dict],
    fx_rates: pd.DataFrame,
    as_of: date,
    max_age_days: int = 3,
) -> dict:
    """Mark open multi-currency cash balances to account base currency.

    Unrealized FX P&L is current translated value less the ledger's weighted
    average historical base-currency cost. No cash transaction is posted.
    """
    if not isinstance(account, dict) or not isinstance(balances, list):
        raise ValueError("Account and balances must be valid mappings/lists.")
    if not isinstance(as_of, date):
        raise ValueError("As-of date must be a date.")
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
        raise ValueError("Maximum FX age must be a non-negative integer.")
    base = str(account.get("base_currency", "")).strip().upper()
    if len(base) != 3 or not base.isalpha():
        raise ValueError("Account base currency must be a three-letter code.")
    required = {"Currency", "Rate to Base", "Valuation Date"}
    if not isinstance(fx_rates, pd.DataFrame) or not required.issubset(fx_rates.columns):
        raise ValueError("FX rates require Currency, Rate to Base and Valuation Date columns.")
    rates = fx_rates[list(required)].copy()
    rates["Currency"] = rates["Currency"].astype(str).str.strip().str.upper()
    if rates["Currency"].eq("").any() or rates["Currency"].duplicated().any():
        raise ValueError("FX rate currencies must be non-empty and unique.")
    if rates["Rate to Base"].map(lambda x: isinstance(x, bool)).any():
        raise ValueError("FX rates cannot be boolean.")
    rates["Rate to Base"] = pd.to_numeric(rates["Rate to Base"], errors="coerce")
    parsed = pd.to_datetime(rates["Valuation Date"], errors="coerce", utc=True)
    if parsed.isna().any() or (parsed.dt.date > as_of).any():
        raise ValueError("FX dates must be valid and cannot be after the valuation date.")
    rate_values = rates["Rate to Base"].to_numpy(dtype=float)
    if not all(math.isfinite(float(x)) and x > 0 for x in rate_values):
        raise ValueError("FX rates must be finite and greater than zero.")
    rates["Valuation Date"] = parsed.dt.date.astype(str)
    if base not in set(rates["Currency"]):
        raise ValueError(f"FX rates must include base currency {base}.")
    base_row = rates.loc[rates["Currency"].eq(base)].iloc[0]
    if not math.isclose(float(base_row["Rate to Base"]), 1.0, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Base-currency FX rate must equal 1.")
    rates["Rate Age (Days)"] = [(as_of - date.fromisoformat(x)).days for x in rates["Valuation Date"]]
    rates["FX Status"] = rates["Rate Age (Days)"].map(lambda age: "STALE" if age > max_age_days else "CURRENT")
    rate_map = rates.set_index("Currency").to_dict("index")

    rows = []
    for row in balances:
        if not isinstance(row, dict):
            raise ValueError("Balance rows must be dictionaries.")
        currency = str(row.get("currency", "")).strip().upper()
        if len(currency) != 3 or not currency.isalpha():
            raise ValueError("Balance currency must be a three-letter code.")
        if currency not in rate_map:
            raise ValueError(f"Missing FX rate for {currency}.")
        quantity_raw, cost_raw = row.get("quantity"), row.get("base_cost")
        if isinstance(quantity_raw, bool) or isinstance(cost_raw, bool):
            raise ValueError("Balance quantity and base cost cannot be boolean.")
        try:
            quantity, cost = float(quantity_raw), float(cost_raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Balance quantity/cost invalid for {currency}.") from exc
        if not math.isfinite(quantity) or not math.isfinite(cost) or quantity < 0 or cost < 0:
            raise ValueError(f"Balance quantity/cost must be finite and non-negative for {currency}.")
        rate = float(rate_map[currency]["Rate to Base"])
        current_value = quantity * rate
        pnl = current_value - cost
        if not math.isfinite(current_value) or not math.isfinite(pnl):
            raise ValueError(f"FX cash valuation overflow for {currency}.")
        rows.append({
            "Currency": currency, "Quantity": quantity,
            "Average Cost Rate to Base": cost / quantity if quantity > 0 else 0.0,
            "Current FX Rate to Base": rate, "Base Cost": cost,
            "Current Base Value": current_value, "Unrealized FX P&L": pnl,
            "FX Date": rate_map[currency]["Valuation Date"],
            "FX Age (Days)": rate_map[currency]["Rate Age (Days)"],
            "FX Status": rate_map[currency]["FX Status"],
        })
    detail = pd.DataFrame(rows)
    total_cost = float(detail["Base Cost"].sum()) if not detail.empty else 0.0
    total_value = float(detail["Current Base Value"].sum()) if not detail.empty else 0.0
    total_pnl = float(detail["Unrealized FX P&L"].sum()) if not detail.empty else 0.0
    if not all(math.isfinite(x) for x in (total_cost, total_value, total_pnl)):
        raise ValueError("FX cash valuation totals overflowed.")
    if not math.isclose(total_value - total_cost, total_pnl, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("FX cash valuation bridge does not reconcile.")
    return {
        "base_currency": base, "base_cost": total_cost,
        "current_base_value": total_value, "unrealized_fx_pnl": total_pnl,
        "stale_currency_count": int(detail["FX Status"].eq("STALE").sum()) if not detail.empty else 0,
        "positions": detail, "fx_rates": rates.sort_values("Currency").reset_index(drop=True),
    }
