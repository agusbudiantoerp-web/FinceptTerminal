from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MAX_SPEC_BYTES = 1_000_000


def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_mapping_store(db_path: str | Path) -> None:
    with _connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS data_mapping_revisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mapping_name TEXT NOT NULL,
                revision INTEGER NOT NULL CHECK (revision > 0),
                spec_json TEXT NOT NULL,
                spec_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(mapping_name, revision)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_mapping_revisions_name
            ON data_mapping_revisions(mapping_name, revision DESC)
        """)


def save_mapping_revision(db_path: str | Path, mapping_name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Append an immutable, versioned mapping spec to a local SQLite store."""
    import hashlib

    name = str(mapping_name or "").strip()
    if not name or len(name) > 120:
        raise ValueError("Mapping name must contain 1–120 characters.")
    if not isinstance(spec, dict) or not spec:
        raise ValueError("Mapping specification must be a non-empty object.")
    try:
        serialized = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Mapping specification must contain JSON-safe finite values.") from exc
    if len(serialized.encode("utf-8")) > MAX_SPEC_BYTES:
        raise ValueError("Mapping specification exceeds the 1 MB limit.")
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    initialize_mapping_store(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(revision), 0) AS current_revision FROM data_mapping_revisions WHERE mapping_name = ?",
            (name,),
        ).fetchone()
        revision = int(row["current_revision"]) + 1
        created_at = datetime.now(timezone.utc).isoformat()
        cursor = conn.execute(
            """INSERT INTO data_mapping_revisions
               (mapping_name, revision, spec_json, spec_sha256, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (name, revision, serialized, digest, created_at),
        )
        return {"id": int(cursor.lastrowid), "mapping_name": name, "revision": revision,
                "spec_sha256": digest, "created_at": created_at}


def list_mapping_revisions(db_path: str | Path, mapping_name: str | None = None,
                           limit: int = 100) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise ValueError("limit must be an integer from 1 to 500.")
    initialize_mapping_store(db_path)
    with _connect(db_path) as conn:
        if mapping_name is None:
            rows = conn.execute(
                """SELECT id, mapping_name, revision, spec_sha256, created_at
                   FROM data_mapping_revisions ORDER BY mapping_name, revision DESC LIMIT ?""", (limit,)
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT id, mapping_name, revision, spec_sha256, created_at
                   FROM data_mapping_revisions WHERE mapping_name = ?
                   ORDER BY revision DESC LIMIT ?""", (str(mapping_name).strip(), limit)
            ).fetchall()
    return [dict(row) for row in rows]


def load_mapping_revision(db_path: str | Path, revision_id: int) -> dict[str, Any]:
    import hashlib

    if isinstance(revision_id, bool) or not isinstance(revision_id, int) or revision_id < 1:
        raise ValueError("revision_id must be a positive integer.")
    initialize_mapping_store(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM data_mapping_revisions WHERE id = ?", (revision_id,)
        ).fetchone()
    if row is None:
        raise KeyError(f"Mapping revision {revision_id} was not found.")
    raw = row["spec_json"]
    actual = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if actual != row["spec_sha256"]:
        raise ValueError("Stored mapping revision failed its SHA-256 integrity check.")
    return {"id": int(row["id"]), "mapping_name": row["mapping_name"],
            "revision": int(row["revision"]), "spec": json.loads(raw),
            "spec_sha256": actual, "created_at": row["created_at"]}
