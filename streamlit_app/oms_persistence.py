from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from typing import Any


def database_path() -> Path:
    configured = os.environ.get("ULIL_OMS_DB", "").strip()
    return Path(configured).expanduser() if configured else Path(".ulil_oms") / "oms.sqlite3"


def _connect(path: str | Path | None = None) -> sqlite3.Connection:
    target = Path(path) if path is not None else database_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(target), timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize_database(path: str | Path | None = None) -> None:
    with _connect(path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS oms_orders (
                order_id TEXT PRIMARY KEY,
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS oms_order_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL,
                action TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(order_id) REFERENCES oms_orders(order_id)
            );
            CREATE TABLE IF NOT EXISTS oms_ems_artifacts (
                parent_order_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                artifact_key TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY(parent_order_id, artifact_type, artifact_key),
                FOREIGN KEY(parent_order_id) REFERENCES oms_orders(order_id)
            );
            CREATE INDEX IF NOT EXISTS idx_oms_ems_latest
                ON oms_ems_artifacts(parent_order_id, artifact_type, created_utc DESC);

            CREATE INDEX IF NOT EXISTS idx_oms_events_order
                ON oms_order_events(order_id, event_id);
            CREATE INDEX IF NOT EXISTS idx_oms_events_timestamp
                ON oms_order_events(timestamp_utc, event_id);
        """)


def save_order(order: dict[str, Any], path: str | Path | None = None) -> None:
    order_id = str(order.get("Order ID", "")).strip()
    if not order_id:
        raise ValueError("Order ID wajib tersedia untuk penyimpanan OMS.")
    created = str(order.get("Created UTC", ""))
    updated = str(order.get("Updated UTC", created))
    payload = json.dumps(order, ensure_ascii=False, allow_nan=False)
    initialize_database(path)
    with _connect(path) as db:
        db.execute("""
            INSERT INTO oms_orders(order_id, created_utc, updated_utc, payload_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(order_id) DO UPDATE SET
                updated_utc=excluded.updated_utc,
                payload_json=excluded.payload_json
        """, (order_id, created, updated, payload))


def save_order_event(order: dict[str, Any], event: dict[str, Any], path: str | Path | None = None) -> None:
    """Atomically persist the current order snapshot and its audit event."""
    order_id = str(order.get("Order ID", "")).strip()
    event_order_id = str(event.get("Order ID", "")).strip()
    if not order_id or event_order_id != order_id:
        raise ValueError("Order and audit event must have the same non-empty Order ID.")
    created = str(order.get("Created UTC", ""))
    updated = str(order.get("Updated UTC", created))
    timestamp = str(event.get("Timestamp UTC", ""))
    action = str(event.get("Action", "UNKNOWN"))
    order_payload = json.dumps(order, ensure_ascii=False, allow_nan=False)
    event_payload = json.dumps(event, ensure_ascii=False, allow_nan=False)
    initialize_database(path)
    with _connect(path) as db:
        db.execute(
            """INSERT INTO oms_orders(order_id, created_utc, updated_utc, payload_json)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(order_id) DO UPDATE SET
                 updated_utc=excluded.updated_utc,
                 payload_json=excluded.payload_json""",
            (order_id, created, updated, order_payload),
        )
        db.execute(
            """INSERT INTO oms_order_events(order_id, timestamp_utc, action, payload_json)
               VALUES (?, ?, ?, ?)""",
            (order_id, timestamp, action, event_payload),
        )



def save_order_events_batch(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    path: str | Path | None = None,
) -> None:
    """Persist a group of OMS order snapshots and CREATE events in one SQLite transaction."""
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("OMS batch must contain at least one order/event pair.")
    prepared = []
    seen_ids: set[str] = set()
    for order, event in pairs:
        if not isinstance(order, dict) or not isinstance(event, dict):
            raise ValueError("Every OMS batch item must contain an order and event mapping.")
        order_id = str(order.get("Order ID", "")).strip()
        event_order_id = str(event.get("Order ID", "")).strip()
        if not order_id or event_order_id != order_id:
            raise ValueError("Order and audit event must have the same non-empty Order ID.")
        if order_id in seen_ids:
            raise ValueError("OMS batch cannot contain duplicate Order IDs.")
        seen_ids.add(order_id)
        created = str(order.get("Created UTC", ""))
        updated = str(order.get("Updated UTC", created))
        timestamp = str(event.get("Timestamp UTC", ""))
        action = str(event.get("Action", "UNKNOWN"))
        order_payload = json.dumps(order, ensure_ascii=False, allow_nan=False)
        event_payload = json.dumps(event, ensure_ascii=False, allow_nan=False)
        prepared.append((order_id, created, updated, order_payload, timestamp, action, event_payload))
    initialize_database(path)
    with _connect(path) as db:
        db.executemany(
            """INSERT INTO oms_orders(order_id, created_utc, updated_utc, payload_json)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(order_id) DO UPDATE SET
                 updated_utc=excluded.updated_utc,
                 payload_json=excluded.payload_json""",
            [(row[0], row[1], row[2], row[3]) for row in prepared],
        )
        db.executemany(
            """INSERT INTO oms_order_events(order_id, timestamp_utc, action, payload_json)
               VALUES (?, ?, ?, ?)""",
            [(row[0], row[4], row[5], row[6]) for row in prepared],
        )


def save_ems_artifact(
    parent_order_id: str,
    artifact_type: str,
    artifact_key: str,
    payload: dict[str, Any],
    path: str | Path | None = None,
) -> bool:
    """Persist an immutable EMS plan/reconciliation artifact; return False on exact duplicate."""
    import datetime as dt

    parent_id = str(parent_order_id).strip()
    kind = str(artifact_type).strip().upper()
    key = str(artifact_key).strip()
    if not parent_id or kind not in {"PLAN", "RECONCILIATION"} or not key:
        raise ValueError("Parent order, supported EMS artifact type and artifact key are required.")
    if not isinstance(payload, dict):
        raise ValueError("EMS artifact payload must be a dictionary.")
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True)
    created = dt.datetime.now(dt.timezone.utc).isoformat()
    initialize_database(path)
    with _connect(path) as db:
        exists = db.execute(
            "SELECT 1 FROM oms_orders WHERE order_id=?", (parent_id,)
        ).fetchone()
        if not exists:
            raise ValueError(f"OMS parent order {parent_id} is not persisted.")
        cursor = db.execute(
            """INSERT OR IGNORE INTO oms_ems_artifacts
               (parent_order_id, artifact_type, artifact_key, created_utc, payload_json)
               VALUES (?, ?, ?, ?, ?)""",
            (parent_id, kind, key, created, serialized),
        )
        return cursor.rowcount == 1


def load_latest_ems_artifact(
    parent_order_id: str,
    artifact_type: str,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load the newest persisted EMS artifact for one parent order and artifact type."""
    parent_id = str(parent_order_id).strip()
    kind = str(artifact_type).strip().upper()
    if not parent_id or kind not in {"PLAN", "RECONCILIATION"}:
        raise ValueError("Parent order and supported EMS artifact type are required.")
    initialize_database(path)
    with _connect(path) as db:
        row = db.execute(
            """SELECT artifact_key, created_utc, payload_json
               FROM oms_ems_artifacts
               WHERE parent_order_id=? AND artifact_type=?
               ORDER BY created_utc DESC, rowid DESC LIMIT 1""",
            (parent_id, kind),
        ).fetchone()
    if row is None:
        return None
    return {
        "artifact_key": row["artifact_key"],
        "created_utc": row["created_utc"],
        "payload": json.loads(row["payload_json"]),
    }


def append_event(event: dict[str, Any], path: str | Path | None = None) -> None:
    order_id = str(event.get("Order ID", "")).strip()
    if not order_id:
        raise ValueError("Order ID wajib tersedia pada event OMS.")
    timestamp = str(event.get("Timestamp UTC", ""))
    action = str(event.get("Action", "UNKNOWN"))
    payload = json.dumps(event, ensure_ascii=False, allow_nan=False)
    initialize_database(path)
    with _connect(path) as db:
        exists = db.execute("SELECT 1 FROM oms_orders WHERE order_id=?", (order_id,)).fetchone()
        if not exists:
            raise ValueError(f"Order {order_id} belum tersimpan; event ditolak.")
        db.execute("""
            INSERT INTO oms_order_events(order_id, timestamp_utc, action, payload_json)
            VALUES (?, ?, ?, ?)
        """, (order_id, timestamp, action, payload))


def load_state(path: str | Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    initialize_database(path)
    with _connect(path) as db:
        orders = [
            json.loads(row["payload_json"])
            for row in db.execute(
                "SELECT payload_json FROM oms_orders ORDER BY created_utc DESC, order_id DESC"
            ).fetchall()
        ]
        events = [
            json.loads(row["payload_json"])
            for row in db.execute(
                "SELECT payload_json FROM oms_order_events ORDER BY event_id ASC"
            ).fetchall()
        ]
    return orders, events
