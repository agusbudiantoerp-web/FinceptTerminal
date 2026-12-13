"""Strict, read-only normalization of broker acknowledgement reports.

This module validates external broker acknowledgements against known OMS orders.
It does not submit, amend, cancel, or otherwise route live orders.
"""
from __future__ import annotations

import math
import pandas as pd

STATUS_MAP = {
    "PENDINGNEW": "PENDING",
    "PENDING": "PENDING",
    "NEW": "ACKNOWLEDGED",
    "ACCEPTED": "ACKNOWLEDGED",
    "OPEN": "ACKNOWLEDGED",
    "PARTIALLYFILLED": "PARTIALLY_FILLED",
    "PARTIAL": "PARTIALLY_FILLED",
    "FILLED": "FILLED",
    "CANCELED": "CANCELLED",
    "CANCELLED": "CANCELLED",
    "REJECTED": "REJECTED",
    "EXPIRED": "EXPIRED",
    "PENDINGCANCEL": "CANCEL_PENDING",
    "CANCELPENDING": "CANCEL_PENDING",
}


def normalize_broker_acknowledgements(
    acknowledgements: pd.DataFrame,
    expected_orders: pd.DataFrame,
    *,
    quantity_tolerance: float = 1e-8,
    previous_acknowledgements: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Validate broker ACK rows against OMS client order IDs and order quantities."""
    import numpy as np

    if not isinstance(acknowledgements, pd.DataFrame) or acknowledgements.empty:
        raise ValueError("A non-empty broker acknowledgement report is required.")
    if not isinstance(expected_orders, pd.DataFrame) or expected_orders.empty:
        raise ValueError("A non-empty OMS order register is required.")
    if not acknowledgements.columns.is_unique or not expected_orders.columns.is_unique:
        raise ValueError("Broker and OMS input columns must be unique.")
    required_ack = {"Client Order ID", "Broker Order ID", "Status"}
    required_oms = {"Order ID", "Quantity", "Symbol", "Side"}
    missing_ack = required_ack.difference(acknowledgements.columns)
    missing_oms = required_oms.difference(expected_orders.columns)
    if missing_ack or missing_oms:
        raise ValueError(
            "Missing columns: " + ", ".join(sorted(missing_ack | missing_oms))
        )
    try:
        quantity_tolerance = float(quantity_tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Quantity tolerance must be numeric.") from exc
    if not math.isfinite(quantity_tolerance) or quantity_tolerance < 0:
        raise ValueError("Quantity tolerance must be finite and non-negative.")

    oms = expected_orders.copy()
    ack = acknowledgements.copy()
    for frame, column in ((oms, "Order ID"), (ack, "Client Order ID"),
                          (ack, "Broker Order ID"), (ack, "Status")):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{column} values cannot be empty.")
        frame[column] = frame[column].astype(str).str.strip()
    if oms["Order ID"].duplicated().any():
        raise ValueError("OMS Order ID values must be unique.")
    if ack["Client Order ID"].duplicated().any():
        raise ValueError("Duplicate Client Order ID acknowledgement rows detected.")
    if ack["Broker Order ID"].duplicated().any():
        raise ValueError("Duplicate Broker Order ID values detected.")
    unknown = sorted(set(ack["Client Order ID"]) - set(oms["Order ID"]))
    if unknown:
        raise ValueError("Unknown Client Order ID(s): " + ", ".join(unknown[:10]))

    oms["Quantity"] = pd.to_numeric(oms["Quantity"], errors="coerce")
    if (not np.isfinite(oms["Quantity"].to_numpy(dtype=float)).all()
            or (oms["Quantity"] <= 0).any()):
        raise ValueError("OMS quantities must be finite and positive.")
    lookup = oms.set_index("Order ID")
    ack["Normalized Status"] = ack["Status"].map(
        lambda value: STATUS_MAP.get("".join(ch for ch in value.upper() if ch.isalnum()))
    )
    if ack["Normalized Status"].isna().any():
        bad = sorted(ack.loc[ack["Normalized Status"].isna(), "Status"].unique())
        raise ValueError("Unsupported broker status value(s): " + ", ".join(bad))

    if "Cumulative Filled Qty" not in ack.columns:
        ack["Cumulative Filled Qty"] = 0.0
    if "Leaves Qty" not in ack.columns:
        ack["Leaves Qty"] = pd.NA
    if "Average Fill Price" not in ack.columns:
        ack["Average Fill Price"] = pd.NA

    for column in ("Cumulative Filled Qty", "Leaves Qty", "Average Fill Price"):
        raw = ack[column]
        if raw.dropna().map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} cannot contain boolean values.")
        ack[column] = pd.to_numeric(raw, errors="coerce")
        if raw.notna().any() and ack.loc[raw.notna(), column].isna().any():
            raise ValueError(f"{column} contains non-numeric values.")
    ack["Cumulative Filled Qty"] = ack["Cumulative Filled Qty"].fillna(0.0)

    if (not np.isfinite(ack["Cumulative Filled Qty"].to_numpy(dtype=float)).all()
            or (ack["Cumulative Filled Qty"] < 0).any()):
        raise ValueError("Cumulative filled quantities must be finite and non-negative.")
    price_values = ack["Average Fill Price"].dropna().to_numpy(dtype=float)
    if price_values.size and (not np.isfinite(price_values).all() or (price_values <= 0).any()):
        raise ValueError("Reported average fill prices must be finite and positive.")
    leaves_values = ack["Leaves Qty"].dropna().to_numpy(dtype=float)
    if leaves_values.size and (not np.isfinite(leaves_values).all() or (leaves_values < 0).any()):
        raise ValueError("Leaves quantities must be finite and non-negative.")

    rows = []
    for _, item in ack.iterrows():
        order = lookup.loc[item["Client Order ID"]]
        quantity = float(order["Quantity"])
        filled = float(item["Cumulative Filled Qty"])
        status = item["Normalized Status"]
        if filled > quantity + quantity_tolerance:
            raise ValueError(f"Broker cumulative fill exceeds OMS quantity for {item['Client Order ID']}.")
        expected_leaves = max(0.0, quantity - filled)
        if pd.notna(item["Leaves Qty"]) and abs(float(item["Leaves Qty"]) - expected_leaves) > quantity_tolerance:
            raise ValueError(f"Leaves Qty does not reconcile for {item['Client Order ID']}.")
        if status == "FILLED" and abs(filled - quantity) > quantity_tolerance:
            raise ValueError(f"FILLED acknowledgement must equal OMS quantity for {item['Client Order ID']}.")
        if status == "PARTIALLY_FILLED" and not (0 < filled < quantity):
            raise ValueError(f"PARTIALLY_FILLED acknowledgement requires a partial cumulative fill for {item['Client Order ID']}.")
        if status in {"PENDING", "ACKNOWLEDGED"} and filled > quantity_tolerance:
            raise ValueError(f"{status} acknowledgement cannot report a cumulative fill.")
        if filled > quantity_tolerance and pd.isna(item["Average Fill Price"]):
            raise ValueError(f"A positive cumulative fill requires Average Fill Price for {item['Client Order ID']}.")
        if status == "CANCEL_PENDING" and filled >= quantity - quantity_tolerance:
            raise ValueError(f"CANCEL_PENDING cannot already be fully filled for {item['Client Order ID']}.")
        rows.append({
            "Client Order ID": item["Client Order ID"],
            "Broker Order ID": item["Broker Order ID"],
            "Symbol": str(order["Symbol"]).strip().upper(),
            "Side": str(order["Side"]).strip().upper(),
            "OMS Quantity": quantity,
            "Cumulative Filled Qty": filled,
            "Leaves Qty": expected_leaves,
            "Average Fill Price": item["Average Fill Price"],
            "Broker Status": item["Status"],
            "Normalized Status": status,
            "Acknowledgement": "VALIDATED",
        })
    result = pd.DataFrame(rows)
    result["Transition Check"] = "NO PRIOR SNAPSHOT"
    if previous_acknowledgements is not None:
        previous = previous_acknowledgements.copy()
        required_previous = {"Client Order ID", "Broker Order ID", "Normalized Status", "Cumulative Filled Qty"}
        if not isinstance(previous, pd.DataFrame) or not previous.columns.is_unique:
            raise ValueError("Previous acknowledgement snapshot must be a DataFrame with unique columns.")
        missing_previous = required_previous.difference(previous.columns)
        if missing_previous:
            raise ValueError("Previous acknowledgement snapshot missing columns: " + ", ".join(sorted(missing_previous)))
        for column in ("Client Order ID", "Broker Order ID", "Normalized Status"):
            if previous[column].isna().any() or previous[column].astype(str).str.strip().eq("").any():
                raise ValueError(f"Previous {column} values cannot be empty.")
            previous[column] = previous[column].astype(str).str.strip()
        if previous["Client Order ID"].duplicated().any():
            raise ValueError("Previous acknowledgement Client Order ID values must be unique.")
        previous["Cumulative Filled Qty"] = pd.to_numeric(previous["Cumulative Filled Qty"], errors="coerce")
        if (not np.isfinite(previous["Cumulative Filled Qty"].to_numpy(dtype=float)).all()
                or (previous["Cumulative Filled Qty"] < 0).any()):
            raise ValueError("Previous cumulative fill quantities must be finite and non-negative.")
        prior = previous.set_index("Client Order ID")
        allowed = {
            "PENDING": {"PENDING", "ACKNOWLEDGED", "PARTIALLY_FILLED", "FILLED", "CANCEL_PENDING", "CANCELLED", "REJECTED", "EXPIRED"},
            "ACKNOWLEDGED": {"ACKNOWLEDGED", "PARTIALLY_FILLED", "FILLED", "CANCEL_PENDING", "CANCELLED", "REJECTED", "EXPIRED"},
            "PARTIALLY_FILLED": {"PARTIALLY_FILLED", "FILLED", "CANCEL_PENDING", "CANCELLED", "REJECTED", "EXPIRED"},
            "CANCEL_PENDING": {"CANCEL_PENDING", "PARTIALLY_FILLED", "FILLED", "CANCELLED"},
            "FILLED": {"FILLED"}, "CANCELLED": {"CANCELLED"},
            "REJECTED": {"REJECTED"}, "EXPIRED": {"EXPIRED"},
        }
        checks = []
        for _, current in result.iterrows():
            client_id = current["Client Order ID"]
            if client_id not in prior.index:
                checks.append("NEW BROKER ORDER")
                continue
            old = prior.loc[client_id]
            old_status = str(old["Normalized Status"]).strip().upper()
            new_status = str(current["Normalized Status"]).strip().upper()
            if str(old["Broker Order ID"]).strip() != str(current["Broker Order ID"]).strip():
                raise ValueError(f"Broker Order ID changed for existing Client Order ID {client_id}.")
            if new_status not in allowed.get(old_status, set()):
                raise ValueError(f"Broker status regression or invalid terminal transition for {client_id}: {old_status} -> {new_status}.")
            if float(current["Cumulative Filled Qty"]) + quantity_tolerance < float(old["Cumulative Filled Qty"]):
                raise ValueError(f"Cumulative filled quantity decreased for {client_id}.")
            checks.append("MONOTONIC")
        result["Transition Check"] = checks
    counts = result["Normalized Status"].value_counts().to_dict()
    return result, {
        "Acknowledgements": len(result),
        "Validated": len(result),
        "Unknown Orders": 0,
        "Status Counts": counts,
        "Execution Mode": "READ-ONLY ACKNOWLEDGEMENT IMPORT",
        "Broker Routed": False,
    }
