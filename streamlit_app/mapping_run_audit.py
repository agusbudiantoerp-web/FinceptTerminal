from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


GENESIS_HASH = "0" * 64


def default_audit_path() -> Path:
    configured = os.environ.get("ULIL_DATA_MAPPING_AUDIT_DB", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.cwd() / ".ulil_data_mapping" / "run_audit.sqlite3"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def dataframe_fingerprint(frame: pd.DataFrame) -> str:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("A DataFrame with unique columns is required.")
    payload = {
        "columns": [str(column) for column in frame.columns],
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "csv": frame.to_csv(index=False, lineterminator="\n"),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _entry_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


class MappingRunAuditStore:
    """Append-only SQLite mapping-run audit with a verifiable SHA-256 hash chain."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else default_audit_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mapping_run_audit (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    source_label TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    target_schema TEXT NOT NULL,
                    spec_sha256 TEXT NOT NULL,
                    rows_in INTEGER NOT NULL,
                    rows_out INTEGER NOT NULL,
                    invalid_rows INTEGER NOT NULL,
                    error_cells INTEGER NOT NULL,
                    duplicate_rows INTEGER NOT NULL,
                    schema_issues INTEGER NOT NULL,
                    mapping_issues INTEGER NOT NULL,
                    previous_sha256 TEXT NOT NULL,
                    entry_sha256 TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_mapping_run_audit_created "
                "ON mapping_run_audit(created_at DESC)"
            )

    @staticmethod
    def _validate_count(value: Any, field: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{field} must be a non-negative integer.")
        return value

    def append_run(
        self,
        *,
        source_label: str,
        source_sha256: str,
        target_schema: str,
        spec: dict[str, Any],
        rows_in: int,
        rows_out: int,
        invalid_rows: int,
        error_cells: int,
        duplicate_rows: int,
        schema_issues: int,
        mapping_issues: int,
    ) -> dict[str, Any]:
        source_label = str(source_label or "").strip()[:240]
        target_schema = str(target_schema or "").strip()[:120]
        if not source_label or not target_schema:
            raise ValueError("Source label and target schema are required.")
        if not isinstance(source_sha256, str) or len(source_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in source_sha256.casefold()
        ):
            raise ValueError("source_sha256 must be a 64-character SHA-256 hex digest.")
        if not isinstance(spec, dict):
            raise ValueError("Mapping specification must be an object.")
        counts = {
            key: self._validate_count(value, key)
            for key, value in {
                "rows_in": rows_in, "rows_out": rows_out, "invalid_rows": invalid_rows,
                "error_cells": error_cells, "duplicate_rows": duplicate_rows,
                "schema_issues": schema_issues, "mapping_issues": mapping_issues,
            }.items()
        }
        if counts["rows_out"] > counts["rows_in"]:
            raise ValueError("rows_out cannot exceed rows_in for a field-mapping run.")
        if counts["invalid_rows"] > counts["rows_in"]:
            raise ValueError("invalid_rows cannot exceed rows_in.")
        if counts["duplicate_rows"] > counts["rows_in"]:
            raise ValueError("duplicate_rows cannot exceed rows_in.")
        spec_sha256 = hashlib.sha256(_canonical_json(spec).encode("utf-8")).hexdigest()
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        run_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute(
                "SELECT entry_sha256 FROM mapping_run_audit ORDER BY sequence DESC LIMIT 1"
            ).fetchone()
            previous_sha256 = previous["entry_sha256"] if previous else GENESIS_HASH
            payload = {
                "run_id": run_id, "created_at": created_at, "source_label": source_label,
                "source_sha256": source_sha256, "target_schema": target_schema,
                "spec_sha256": spec_sha256, **counts, "previous_sha256": previous_sha256,
            }
            entry_sha256 = _entry_hash(payload)
            conn.execute(
                """
                INSERT INTO mapping_run_audit (
                    run_id, created_at, source_label, source_sha256, target_schema,
                    spec_sha256, rows_in, rows_out, invalid_rows, error_cells,
                    duplicate_rows, schema_issues, mapping_issues, previous_sha256, entry_sha256
                ) VALUES (
                    :run_id, :created_at, :source_label, :source_sha256, :target_schema,
                    :spec_sha256, :rows_in, :rows_out, :invalid_rows, :error_cells,
                    :duplicate_rows, :schema_issues, :mapping_issues, :previous_sha256, :entry_sha256
                )
                """,
                {**payload, "entry_sha256": entry_sha256},
            )
        return {**payload, "entry_sha256": entry_sha256}

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer between 1 and 500.")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id,created_at,source_label,source_sha256,target_schema,spec_sha256,"
                "rows_in,rows_out,invalid_rows,error_cells,duplicate_rows,schema_issues,"
                "mapping_issues,previous_sha256,entry_sha256 "
                "FROM mapping_run_audit ORDER BY sequence DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def verify_chain(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM mapping_run_audit ORDER BY sequence ASC"
            ).fetchall()
        previous = GENESIS_HASH
        for row in rows:
            payload = {
                key: row[key] for key in (
                    "run_id", "created_at", "source_label", "source_sha256",
                    "target_schema", "spec_sha256", "rows_in", "rows_out",
                    "invalid_rows", "error_cells", "duplicate_rows", "schema_issues",
                    "mapping_issues", "previous_sha256",
                )
            }
            if row["previous_sha256"] != previous:
                return {
                    "valid": False, "entries": len(rows), "failed_run_id": row["run_id"],
                    "reason": "previous-hash mismatch", "head_sha256": previous,
                }
            expected = _entry_hash(payload)
            if row["entry_sha256"] != expected:
                return {
                    "valid": False, "entries": len(rows), "failed_run_id": row["run_id"],
                    "reason": "entry-hash mismatch", "head_sha256": previous,
                }
            previous = row["entry_sha256"]
        return {"valid": True, "entries": len(rows), "failed_run_id": None,
                "reason": None, "head_sha256": previous}
