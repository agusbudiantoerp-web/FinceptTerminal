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
