"""OMS-to-EMS paper execution planning bridge.

Creates auditable child-order schedules from active OMS parent orders. This is
an execution simulation/planning layer only: it never routes orders to brokers.
"""
from __future__ import annotations

import math
import pandas as pd

ACTIVE_PARENT_STATUSES = {"PAPER NEW", "PAPER OPEN", "PAPER PARTIALLY FILLED", "PAPER TRIGGERED"}


def build_ems_plan(
    order: dict,
    market_bars: pd.DataFrame,
    algorithm: str = "TWAP",
    participation: float = 0.10,
    half_spread_bps: float = 2.0,
    impact_bps: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """Build child slices for the unfilled quantity of one active OMS paper order."""
    if not isinstance(order, dict):
        raise ValueError("OMS parent order must be a dictionary.")
    order_id = str(order.get("Order ID", "")).strip()
    symbol = str(order.get("Symbol", "")).strip().upper()
    side = str(order.get("Side", "")).strip().upper()
    status = str(order.get("Status", "")).strip().upper()
    if not order_id or not symbol:
        raise ValueError("Parent order ID and symbol are required.")
    if status not in ACTIVE_PARENT_STATUSES:
        raise ValueError("Only active paper parent orders can be planned by EMS.")
    if side not in {"BUY", "SELL"}:
        raise ValueError("Parent order side must be BUY or SELL.")
    raw_remaining = order.get("Remaining Quantity")
    if isinstance(raw_remaining, bool):
        raise ValueError("Parent remaining quantity must be numeric, not boolean.")
    try:
        remaining = float(raw_remaining)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Parent remaining quantity must be numeric.") from exc
    if not math.isfinite(remaining) or remaining <= 0:
        raise ValueError("Parent remaining quantity must be finite and positive.")
    if not isinstance(market_bars, pd.DataFrame) or market_bars.empty:
        raise ValueError("EMS requires a non-empty market-bar DataFrame.")
    if not market_bars.columns.is_unique:
        raise ValueError("Market-bar columns must be unique.")
    bars = market_bars.copy()
    if "Symbol" in bars.columns:
        symbols = bars["Symbol"].astype(str).str.strip().str.upper()
        if symbols.isna().any() or not symbols.eq(symbol).all():
            raise ValueError("All uploaded market bars must match the OMS parent symbol.")
    # Import lazily so OMS-only tests do not require charting dependencies.
    try:
        from .execution_intelligence import build_execution_schedule, execution_summary
    except ImportError:
        from execution_intelligence import build_execution_schedule, execution_summary
    schedule = build_execution_schedule(
        bars, side=side, quantity=remaining, algorithm=algorithm,
        participation=participation, half_spread_bps=half_spread_bps,
        impact_bps=impact_bps,
    )
    schedule.insert(0, "Parent Order ID", order_id)
    schedule.insert(1, "Parent Symbol", symbol)
    schedule.insert(2, "Child Sequence", range(1, len(schedule) + 1))
    schedule.insert(3, "Child Order ID", [f"{order_id}-CHILD-{i:03d}" for i in range(1, len(schedule) + 1)])
    summary = execution_summary(schedule)
    summary.update({
        "Parent Order ID": order_id,
        "Parent Symbol": symbol,
        "Parent Status": status,
        "Algorithm": str(algorithm).strip().upper(),
        "Child Orders": len(schedule),
        "Execution Mode": "PAPER PLAN ONLY",
        "Broker Routed": False,
    })
    return schedule, summary


def apply_pretrade_gate(
    schedule: pd.DataFrame,
    holdings: pd.DataFrame,
    *,
    cash_available: float,
    max_order_notional: float,
    max_gross_exposure: float,
    max_symbol_concentration_pct: float = 25.0,
    max_adv_participation_pct: float = 10.0,
    restricted_symbols: list[str] | None = None,
    allowed_symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Run sequential institutional policy checks over every proposed EMS child.

    Rejected children do not reserve cash or portfolio exposure for subsequent
    checks. The function is an approval simulation, never a broker instruction.
    """
    if not isinstance(schedule, pd.DataFrame) or schedule.empty:
        raise ValueError("A non-empty EMS child schedule is required.")
    if not schedule.columns.is_unique:
        raise ValueError("EMS schedule columns must be unique.")
    required = {"Parent Symbol", "Side", "Filled Qty", "Simulated Fill Price", "Bar Volume"}
    missing = required.difference(schedule.columns)
    if missing:
        raise ValueError("EMS schedule missing columns: " + ", ".join(sorted(missing)))
    children = pd.DataFrame({
        "Symbol": schedule["Parent Symbol"],
        "Side": schedule["Side"],
        "Quantity": schedule["Filled Qty"],
        "Reference Price": schedule["Simulated Fill Price"],
        "ADV": schedule["Bar Volume"],
    })
    try:
        from .pretrade_risk import evaluate_pretrade
    except ImportError:
        from pretrade_risk import evaluate_pretrade
    decisions, report = evaluate_pretrade(
        holdings, children, cash_available=cash_available,
        max_order_notional=max_order_notional,
        max_gross_exposure=max_gross_exposure,
        max_symbol_concentration_pct=max_symbol_concentration_pct,
        max_adv_participation_pct=max_adv_participation_pct,
        restricted_symbols=restricted_symbols,
        allowed_symbols=allowed_symbols,
    )
    result = schedule.reset_index(drop=True).copy()
    for column in ("Decision", "Reasons", "Warnings", "Projected Gross Exposure",
                   "Projected Symbol Concentration %", "Projected Available Cash"):
        result[f"Risk {column}"] = decisions[column].to_numpy()
    report = dict(report)
    report["Gate Status"] = "PASS" if report["Rejected"] == 0 else "BLOCKED"
    report["Broker Routed"] = False
    return result, report


def reconcile_ems_fills(schedule: pd.DataFrame, fills: pd.DataFrame,
                         quantity_tolerance: float = 1e-8,
                         price_tolerance_bps: float = 5.0) -> tuple[pd.DataFrame, dict]:
    """Reconcile broker/execution-report fills against planned EMS child orders.

    Fill data is treated as external evidence only. The function never mutates
    OMS orders, posts portfolio transactions, or routes further instructions.
    """
    import numpy as np

    if not isinstance(schedule, pd.DataFrame) or schedule.empty or not schedule.columns.is_unique:
        raise ValueError("A non-empty EMS schedule with unique columns is required.")
    required_plan = {"Child Order ID", "Parent Order ID", "Parent Symbol", "Side",
                     "Filled Qty", "Simulated Fill Price"}
    missing_plan = required_plan.difference(schedule.columns)
    if missing_plan:
        raise ValueError("EMS plan missing columns: " + ", ".join(sorted(missing_plan)))
    if schedule["Child Order ID"].isna().any() or schedule["Child Order ID"].astype(str).str.strip().eq("").any():
        raise ValueError("Every planned child must have a populated Child Order ID.")
    if schedule["Child Order ID"].astype(str).duplicated().any():
        raise ValueError("Child Order ID values must be unique in the EMS plan.")
    if not isinstance(fills, pd.DataFrame) or not fills.columns.is_unique:
        raise ValueError("Execution fills must be a DataFrame with unique columns.")
    required_fills = {"Child Order ID", "Fill Qty", "Fill Price"}
    missing_fills = required_fills.difference(fills.columns)
    if missing_fills:
        raise ValueError("Execution fills missing columns: " + ", ".join(sorted(missing_fills)))
    try:
        quantity_tolerance = float(quantity_tolerance)
        price_tolerance_bps = float(price_tolerance_bps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Reconciliation tolerances must be numeric and finite.") from exc
    if (not np.isfinite([quantity_tolerance, price_tolerance_bps]).all()
            or quantity_tolerance < 0 or price_tolerance_bps < 0):
        raise ValueError("Reconciliation tolerances must be finite and non-negative.")

    f = fills.copy()
    if f[["Child Order ID", "Fill Qty", "Fill Price"]].isna().any().any():
        raise ValueError("Fill identifiers, quantities and prices cannot be empty.")
    f["Child Order ID"] = f["Child Order ID"].astype(str).str.strip()
    if f["Child Order ID"].eq("").any():
        raise ValueError("Fill Child Order ID cannot be empty.")
    for column in ("Fill Qty", "Fill Price"):
        if f[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} cannot contain boolean values.")
        f[column] = pd.to_numeric(f[column], errors="coerce")
    values = f[["Fill Qty", "Fill Price"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Fill quantities and prices must be finite and positive.")
    if "Execution ID" in f.columns:
        if f["Execution ID"].isna().any() or f["Execution ID"].astype(str).str.strip().eq("").any():
            raise ValueError("Execution ID cannot be empty when supplied.")
        f["Execution ID"] = f["Execution ID"].astype(str).str.strip()
        if f["Execution ID"].duplicated().any():
            raise ValueError("Duplicate Execution ID detected; remove duplicate reports before reconciliation.")
    else:
        f["Execution ID"] = ""
    f["Fill Notional"] = f["Fill Qty"] * f["Fill Price"]
    if not np.isfinite(f["Fill Notional"].to_numpy(dtype=float)).all():
        raise ValueError("Fill notional overflowed.")

    plan = schedule.copy().reset_index(drop=True)
    plan["Child Order ID"] = plan["Child Order ID"].astype(str).str.strip()
    for column in ("Filled Qty", "Simulated Fill Price"):
        if plan[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Planned {column} cannot contain boolean values.")
        plan[column] = pd.to_numeric(plan[column], errors="coerce")
    planned_values = plan[["Filled Qty", "Simulated Fill Price"]].to_numpy(dtype=float)
    if not np.isfinite(planned_values).all() or (planned_values <= 0).any():
        raise ValueError("Planned child quantities and prices must be finite and positive.")

    grouped = f.groupby("Child Order ID", sort=False).agg(
        **{"Actual Filled Qty": ("Fill Qty", "sum"),
           "Actual Fill Notional": ("Fill Notional", "sum"),
           "Execution Count": ("Fill Qty", "size"),
           "Execution IDs": ("Execution ID", lambda values: "|".join(sorted(values[values.ne("")].unique())))}
    )
    grouped["Actual Average Fill Price"] = grouped["Actual Fill Notional"] / grouped["Actual Filled Qty"]
    if not np.isfinite(grouped[["Actual Filled Qty", "Actual Fill Notional", "Actual Average Fill Price"]].to_numpy(dtype=float)).all():
        raise ValueError("Aggregated execution fills are not finite.")
    rows = []
    known_ids = set(plan["Child Order ID"])
    for _, child in plan.iterrows():
        child_id = child["Child Order ID"]
        actual = grouped.loc[child_id] if child_id in grouped.index else None
        planned_qty = float(child["Filled Qty"])
        actual_qty = float(actual["Actual Filled Qty"]) if actual is not None else 0.0
        avg_price = float(actual["Actual Average Fill Price"]) if actual is not None else None
        if actual is None:
            status = "NOT_REPORTED"
            price_diff = None
        else:
            price_diff = (avg_price / float(child["Simulated Fill Price"]) - 1.0) * 10000
            if actual_qty > planned_qty + quantity_tolerance:
                status = "OVERFILLED"
            elif abs(actual_qty - planned_qty) <= quantity_tolerance:
                status = "FILLED" if abs(price_diff) <= price_tolerance_bps else "PRICE_VARIANCE"
            else:
                status = "PARTIAL"
        rows.append({
            "Parent Order ID": child["Parent Order ID"], "Child Order ID": child_id,
            "Symbol": child["Parent Symbol"], "Side": child["Side"],
            "Planned Qty": planned_qty, "Actual Filled Qty": actual_qty,
            "Unfilled Qty": max(planned_qty - actual_qty, 0.0),
            "Planned Price": float(child["Simulated Fill Price"]),
            "Actual Average Fill Price": avg_price,
            "Price Difference (bps)": price_diff,
            "Execution Count": int(actual["Execution Count"]) if actual is not None else 0,
            "Execution IDs": str(actual["Execution IDs"]) if actual is not None else "",
            "Status": status,
        })
    result = pd.DataFrame(rows)
    unknown = sorted(set(grouped.index) - known_ids)
    for child_id in unknown:
        actual = grouped.loc[child_id]
        result.loc[len(result)] = {
            "Parent Order ID": None, "Child Order ID": child_id, "Symbol": None, "Side": None,
            "Planned Qty": 0.0, "Actual Filled Qty": float(actual["Actual Filled Qty"]),
            "Unfilled Qty": 0.0, "Planned Price": None,
            "Actual Average Fill Price": float(actual["Actual Average Fill Price"]),
            "Price Difference (bps)": None, "Execution Count": int(actual["Execution Count"]),
            "Execution IDs": str(actual["Execution IDs"]), "Status": "UNKNOWN_CHILD",
        }
    status_counts = result["Status"].value_counts()
    report = {
        "Planned Child Orders": len(plan),
        "Reported Child Orders": int(result["Execution Count"].gt(0).sum()),
        "Matched Filled": int(status_counts.get("FILLED", 0)),
        "Partial": int(status_counts.get("PARTIAL", 0)),
        "Not Reported": int(status_counts.get("NOT_REPORTED", 0)),
        "Price Variance": int(status_counts.get("PRICE_VARIANCE", 0)),
        "Overfilled": int(status_counts.get("OVERFILLED", 0)),
        "Unknown Child IDs": len(unknown),
        "Execution IDs Present": bool(f["Execution ID"].ne("").all() and f["Execution ID"].nunique() == len(f)),
        "Execution ID Count": int(f["Execution ID"].ne("").sum()),
        "Gate Status": ("MATCHED" if result["Status"].eq("FILLED").all() else ("EXCEPTION" if any(status_counts.get(k, 0) for k in ("OVERFILLED", "UNKNOWN_CHILD", "PRICE_VARIANCE")) else "INCOMPLETE")),
        "Broker Routed": False,
    }
    return result, report


def summarize_parent_fill(reconciliation: pd.DataFrame, parent_order: dict) -> dict:
    """Prepare one parent OMS fill from reconciled child reports; never posts it."""
    import numpy as np
    import hashlib
    import json

    if not isinstance(parent_order, dict):
        raise ValueError("OMS parent order must be a dictionary.")
    order_id = str(parent_order.get("Order ID", "")).strip()
    symbol = str(parent_order.get("Symbol", "")).strip().upper()
    side = str(parent_order.get("Side", "")).strip().upper()
    status = str(parent_order.get("Status", "")).strip().upper()
    if not order_id or not symbol or side not in {"BUY", "SELL"}:
        raise ValueError("OMS parent identity, symbol and side are required.")
    if status not in ACTIVE_PARENT_STATUSES:
        raise ValueError("Only active paper parent orders can receive reconciled fills.")
    if not isinstance(reconciliation, pd.DataFrame) or reconciliation.empty:
        raise ValueError("A non-empty child execution reconciliation is required.")
    if not reconciliation.columns.is_unique:
        raise ValueError("Reconciliation columns must be unique.")
    required = {"Parent Order ID", "Symbol", "Side", "Actual Filled Qty",
                "Actual Average Fill Price", "Status"}
    missing = required.difference(reconciliation.columns)
    if missing:
        raise ValueError("Reconciliation missing columns: " + ", ".join(sorted(missing)))
    if not reconciliation["Parent Order ID"].dropna().astype(str).eq(order_id).all():
        raise ValueError("Reconciliation contains child fills for a different parent order.")
    if not reconciliation["Symbol"].dropna().astype(str).str.upper().eq(symbol).all():
        raise ValueError("Reconciliation contains a different symbol.")
    if not reconciliation["Side"].dropna().astype(str).str.upper().eq(side).all():
        raise ValueError("Reconciliation contains a different side.")
    blocked = {"OVERFILLED", "UNKNOWN_CHILD", "PRICE_VARIANCE"}
    if reconciliation["Status"].isin(blocked).any():
        raise ValueError("Cannot post: reconciliation contains overfill, unknown child, or price variance.")
    allowed = {"FILLED", "PARTIAL", "NOT_REPORTED"}
    if not reconciliation["Status"].isin(allowed).all():
        raise ValueError("Cannot post: unsupported reconciliation status.")
    actual_qty = pd.to_numeric(reconciliation["Actual Filled Qty"], errors="coerce")
    if not np.isfinite(actual_qty.to_numpy(dtype=float)).all() or (actual_qty < 0).any():
        raise ValueError("Actual fill quantities must be finite and non-negative.")
    total_qty = float(actual_qty.sum())
    remaining = float(parent_order.get("Remaining Quantity", 0))
    if not math.isfinite(remaining) or remaining <= 0 or total_qty <= 0:
        raise ValueError("There is no valid positive parent remaining quantity or reported fill.")
    if total_qty > remaining + 1e-8:
        raise ValueError("Aggregated child fills exceed the OMS parent remaining quantity.")
    prices = pd.to_numeric(reconciliation["Actual Average Fill Price"], errors="coerce")
    valid = actual_qty.gt(0)
    if prices[valid].isna().any() or not np.isfinite(prices[valid].to_numpy(dtype=float)).all() or (prices[valid] <= 0).any():
        raise ValueError("Every reported fill quantity must have a finite positive average fill price.")
    notional = float((actual_qty[valid] * prices[valid]).sum())
    if not math.isfinite(notional) or notional <= 0:
        raise ValueError("Aggregated execution notional must be finite and positive.")
    if "Execution IDs" not in reconciliation.columns:
        raise ValueError("Cannot post an aggregate EMS fill without unique Execution IDs; use an incremental execution report.")
    execution_ids = reconciliation.loc[actual_qty.gt(0), "Execution IDs"].fillna("").astype(str)
    if execution_ids.eq("").any():
        raise ValueError("Every reported fill must carry Execution IDs before portfolio posting.")
    flattened_ids = [item for group in execution_ids for item in group.split("|") if item]
    if not flattened_ids or len(flattened_ids) != len(set(flattened_ids)):
        raise ValueError("Execution IDs must be present and unique across the complete incremental report.")
    identity_rows = reconciliation[[
        "Parent Order ID", "Child Order ID", "Symbol", "Side", "Planned Qty",
        "Planned Price", "Actual Filled Qty", "Actual Average Fill Price", "Execution IDs", "Status",
    ]].copy()
    identity_rows = identity_rows.sort_values("Child Order ID", kind="stable")
    identity_payload = identity_rows.to_dict("records")
    reconciliation_key = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    return {
        "Order ID": order_id, "Symbol": symbol, "Side": side,
        "Fill Quantity": total_qty, "Fill Price": notional / total_qty,
        "Remaining After Fill": max(0.0, remaining - total_qty),
        "Execution IDs": flattened_ids,
        "Execution Count": len(flattened_ids),
        "Reconciliation Key": reconciliation_key,
        "Execution Mode": "PAPER LEDGER POST PREVIEW",
        "Broker Routed": False,
    }
