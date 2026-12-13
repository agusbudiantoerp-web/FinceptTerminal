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
