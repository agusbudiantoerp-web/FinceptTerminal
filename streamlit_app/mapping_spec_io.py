from __future__ import annotations

import json
from typing import Any

from mapping_spec_store import validate_spec

MAX_SPEC_BYTES = 1_000_000


def parse_mapping_spec_json(payload: bytes | str) -> dict[str, Any]:
    """Parse and validate a portable mapping spec; reject oversized or unsafe JSON."""
    if isinstance(payload, bytes):
        if len(payload) > MAX_SPEC_BYTES:
            raise ValueError("Mapping specification exceeds the 1 MB size limit.")
        try:
            raw = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Mapping specification must be UTF-8 JSON.") from exc
    elif isinstance(payload, str):
        if len(payload.encode("utf-8")) > MAX_SPEC_BYTES:
            raise ValueError("Mapping specification exceeds the 1 MB size limit.")
        raw = payload
    else:
        raise TypeError("Mapping specification must be UTF-8 bytes or text.")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid mapping specification JSON: {exc.msg}.") from exc
    return validate_spec(parsed)


def serialize_mapping_spec_json(spec: dict[str, Any]) -> str:
    """Validate and serialize a portable mapping spec without credentials or non-finite values."""
    clean = validate_spec(spec)
    return json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
