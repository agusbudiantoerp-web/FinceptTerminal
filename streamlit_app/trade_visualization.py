from __future__ import annotations

from collections import deque
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"Date", "Side", "Quantity", "Price"}


def build_trade_blotter_analytics(trades: pd.DataFrame, mark_price: float,
                                  fee_bps: float = 0.0) -> tuple[pd.DataFrame, dict]:
    """Validate a long-only trade blotter and calculate FIFO realized/open P&L.

    SELL quantities cannot exceed prior BUY inventory. Fees are charged on both
    sides using notional * fee_bps / 10,000. This is an analytical ledger only.
    """
    if not isinstance(trades, pd.DataFrame) or not REQUIRED_COLUMNS.issubset(trades.columns):
        raise ValueError("Trade blotter must contain Date, Side, Quantity and Price.")
    if not np.isfinite(mark_price) or mark_price <= 0:
        raise ValueError("mark_price must be a finite positive number.")
    if not np.isfinite(fee_bps) or fee_bps < 0 or fee_bps > 5000:
        raise ValueError("fee_bps must be finite and between 0 and 5,000.")
    frame = trades.loc[:, ["Date", "Side", "Quantity", "Price"]].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce", utc=True)
    frame["Side"] = frame["Side"].astype(str).str.strip().str.upper()
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["Price"] = pd.to_numeric(frame["Price"], errors="coerce")
    if frame.empty or frame[["Date", "Quantity", "Price"]].isna().any().any():
        raise ValueError("Trade blotter is empty or contains invalid dates/numbers.")
    if not frame["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Side must be BUY or SELL.")
    numeric = frame[["Quantity", "Price"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError("Quantity and Price must be finite and positive.")
    frame = frame.sort_values("Date", kind="stable").reset_index(drop=True)
    lots: deque[list[float]] = deque()
    realized = 0.0
    total_fees = 0.0
    rows = []
    for row in frame.itertuples(index=False):
        qty, price = float(row.Quantity), float(row.Price)
        fee = qty * price * fee_bps / 10000.0
        total_fees += fee
        realized_trade = 0.0
        if row.Side == "BUY":
            lots.append([qty, price])
        else:
            available = sum(lot[0] for lot in lots)
            if qty > available + 1e-10:
                raise ValueError(f"SELL on {row.Date.date()} exceeds prior BUY inventory.")
            remaining = qty
            while remaining > 1e-10:
                lot_qty, lot_price = lots[0]
                matched = min(remaining, lot_qty)
                realized_trade += matched * (price - lot_price)
                lot_qty -= matched
                remaining -= matched
                if lot_qty <= 1e-10:
                    lots.popleft()
                else:
                    lots[0][0] = lot_qty
            realized += realized_trade
        rows.append({"Date": row.Date, "Side": row.Side, "Quantity": qty,
                     "Price": price, "Notional": qty * price, "Fee": fee,
                     "Realized P&L": realized_trade})
    open_qty = sum(lot[0] for lot in lots)
    open_cost = sum(lot[0] * lot[1] for lot in lots)
    unrealized = sum(lot[0] * (mark_price - lot[1]) for lot in lots)
    summary = {
        "Trades": len(frame), "Open quantity": open_qty,
        "Open cost basis": open_cost, "Mark price": float(mark_price),
        "Open market value": open_qty * float(mark_price),
        "Realized P&L (gross)": realized,
        "Unrealized P&L (gross)": unrealized,
        "Fees": total_fees,
        "Net P&L after fees": realized + unrealized - total_fees,
    }
    return pd.DataFrame(rows), summary
