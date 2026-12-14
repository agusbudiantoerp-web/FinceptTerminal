from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
_FORBIDDEN_KEY = re.compile(r"(?:token|password|secret|api[_-]?key|authorization|cookie)", re.I)


def default_store_path() -> Path:
    configured = os.environ.get("ULIL_DATA_MAPPING_DB", "").strip()
    return Path(configured).expanduser() if configured else Path.cwd() / ".ulil_data_mapping" / "mappings.sqlite3"


def _reject_secrets(value: Any, path: str = "spec") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if _FORBIDDEN_KEY.search(str(key)):
                raise ValueError(f"Credential-like field is not allowed in saved mapping specs: {path}.{key}")
            _reject_secrets(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_secrets(item, f"{path}[{index}]")


def validate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError("Mapping spec must be an object.")
    version = spec.get("version", 1)
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported mapping spec version: {version}")
    name = str(spec.get("name", "")).strip()
    if not name or len(name) > 120:
        raise ValueError("Mapping name must contain 1–120 characters.")
    mapping = spec.get("mapping")
    types = spec.get("field_types", {})
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Mapping spec requires at least one target-to-source field.")
    if len({str(k).casefold() for k in mapping}) != len(mapping):
        raise ValueError("Target fields must be unique.")
    if any(not str(k).strip() or not isinstance(v, str) or (v != "" and not v.strip()) for k, v in mapping.items()):
        raise ValueError("Each mapping must have a target and source column.")
    if not isinstance(types, dict) or set(types) - set(mapping):
        raise ValueError("Field types must only reference mapped target fields.")
    allowed_types = {"string", "number", "integer", "boolean", "date", "period", "json"}
    if any(value not in allowed_types for value in types.values()):
        raise ValueError("Mapping spec contains an unsupported field type.")
    target_schema = spec.get("target_schema")
    if target_schema is not None:
        from target_schema_engine import get_schema
        schema = get_schema(target_schema)
        schema_fields = {field.name for field in schema.fields}
        if set(mapping) - schema_fields:
            raise ValueError("Mapping fields must belong to the selected native target schema.")
    for key in ("defaults", "date_formats", "transforms", "scales"):
        values = spec.get(key, {})
        if not isinstance(values, dict) or set(values) - set(mapping):
            raise ValueError(f"{key} must reference mapped target fields only.")
    allowed_transforms = {"upper", "lower", "trim", "abs", "abs_value"}
    if any(value is not None and value not in allowed_transforms for value in spec.get("transforms", {}).values()):
        raise ValueError("Mapping spec contains an unsupported field transform.")
    for value in spec.get("date_formats", {}).values():
        if value is not None and (not isinstance(value, str) or len(value) > 80):
            raise ValueError("Date formats must be strings of at most 80 characters.")
    for value in spec.get("scales", {}).values():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not __import__("math").isfinite(value):
            raise ValueError("Numeric scales must be finite numbers.")
    options = spec.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("Mapping options must be an object.")
    if options.get("decimal", "auto") not in {"auto", "dot", "comma"}:
        raise ValueError("Invalid decimal convention.")
    if options.get("duplicate_policy", "flag") not in {"keep", "flag", "drop"}:
        raise ValueError("Invalid duplicate policy.")
    for key in ("required_fields", "key_fields"):
        values = options.get(key, [])
        if not isinstance(values, list) or not set(values).issubset(mapping):
            raise ValueError(f"{key} must contain mapped target fields only.")
    if not isinstance(options.get("drop_invalid_rows", False), bool):
        raise ValueError("drop_invalid_rows must be boolean.")
    _reject_secrets(spec)
    # Round-trip with allow_nan=False to guarantee portable, finite JSON.
    clean = json.loads(json.dumps(spec, ensure_ascii=False, allow_nan=False))
    clean["version"] = SCHEMA_VERSION
    clean["name"] = name
    return clean


class MappingSpecStore:
    """SQLite-backed, revisioned mapping-spec store. Credentials are never persisted."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else default_store_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS mapping_specs (
                    mapping_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    current_revision INTEGER NOT NULL,
                    spec_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS mapping_spec_revisions (
                    mapping_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    spec_json TEXT NOT NULL,
                    saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (mapping_id, revision),
                    FOREIGN KEY (mapping_id) REFERENCES mapping_specs(mapping_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_mapping_specs_updated
                    ON mapping_specs(updated_at DESC);
            """)

    def save(self, spec: dict[str, Any], mapping_id: str | None = None) -> dict[str, Any]:
        import uuid
        clean = validate_spec(spec)
        identity = str(mapping_id or uuid.uuid4()).strip()
        if not identity or len(identity) > 80:
            raise ValueError("Invalid mapping identifier.")
        payload = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT current_revision FROM mapping_specs WHERE mapping_id=?", (identity,)
            ).fetchone()
            revision = int(existing["current_revision"]) + 1 if existing else 1
            if existing:
                conn.execute(
                    "UPDATE mapping_specs SET name=?, current_revision=?, spec_json=?, updated_at=CURRENT_TIMESTAMP WHERE mapping_id=?",
                    (clean["name"], revision, payload, identity),
                )
            else:
                conn.execute(
                    "INSERT INTO mapping_specs(mapping_id,name,current_revision,spec_json) VALUES(?,?,?,?)",
                    (identity, clean["name"], revision, payload),
                )
            conn.execute(
                "INSERT INTO mapping_spec_revisions(mapping_id,revision,spec_json) VALUES(?,?,?)",
                (identity, revision, payload),
            )
        return {"mapping_id": identity, "name": clean["name"], "revision": revision, "spec": clean}

    def list_specs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT mapping_id,name,current_revision,updated_at FROM mapping_specs ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get(self, mapping_id: str, revision: int | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if revision is None:
                row = conn.execute(
                    "SELECT mapping_id,name,current_revision,spec_json FROM mapping_specs WHERE mapping_id=?",
                    (mapping_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT mapping_id,revision,spec_json FROM mapping_spec_revisions WHERE mapping_id=? AND revision=?",
                    (mapping_id, int(revision)),
                ).fetchone()
        if row is None:
            return None
        spec = json.loads(row["spec_json"])
        return {"mapping_id": mapping_id, "revision": int(row["current_revision"] if revision is None else row["revision"]),
                "spec": spec}

    def revisions(self, mapping_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT revision,saved_at FROM mapping_spec_revisions WHERE mapping_id=? ORDER BY revision DESC",
                (mapping_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete(self, mapping_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM mapping_specs WHERE mapping_id=?", (mapping_id,))
            return cursor.rowcount > 0
