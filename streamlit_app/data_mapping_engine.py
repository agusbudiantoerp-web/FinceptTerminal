from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Iterable

import pandas as pd


NULL_TOKENS = {"", "null", "none", "nan", "n/a", "na", "-", "--", "."}


def parse_number(value: Any, decimal: str = "auto") -> float:
    """Parse financial number text without silently accepting malformed grouping."""
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        raise ValueError("empty numeric value")
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric observation")
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        text = str(value).strip()
        if text.casefold() in NULL_TOKENS:
            raise ValueError("empty numeric value")
        negative = text.startswith("(") and text.endswith(")")
        if negative:
            text = text[1:-1].strip()
        text = re.sub(r"(?i)(USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY|IDR)", "", text)
        text = re.sub(r"[\s\u00a0\u202f$€£¥₹%_']", "", text)
        if text.startswith(("+", "-")):
            if text[0] == "-":
                negative = not negative
            text = text[1:]
        if not text or not re.fullmatch(r"\d[\d.,]*", text):
            raise ValueError("invalid numeric text")
        mode = decimal.casefold()
        if mode not in {"auto", "dot", "comma"}:
            raise ValueError("decimal mode must be auto, dot, or comma")
        if mode == "auto":
            if "." in text and "," in text:
                mode = "comma" if text.rfind(",") > text.rfind(".") else "dot"
            elif "," in text:
                mode = "dot" if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d*)?", text) else "comma"
            elif text.count(".") > 1:
                mode = "comma" if re.fullmatch(r"\d{1,3}(\.\d{3})+", text) else "dot"
            else:
                mode = "dot"
        if mode == "comma":
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
        try:
            result = float(text)
        except ValueError as exc:
            raise ValueError("invalid numeric text") from exc
        if negative:
            result = -result
    if not math.isfinite(result):
        raise ValueError("numeric value must be finite")
    return result


def _cast(value: Any, kind: str, *, decimal: str, date_format: str | None,
          transform: str | None, scale: float) -> Any:
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text.casefold() in NULL_TOKENS:
        return None
    if transform:
        transform = transform.casefold()
        if transform == "upper":
            value = text.upper()
        elif transform == "lower":
            value = text.lower()
        elif transform == "trim":
            value = text
        elif transform not in {"abs", "abs_value"}:
            raise ValueError(f"unsupported transform: {transform}")
    kind = kind.casefold()
    if kind in {"string", "text"}:
        return str(value).strip()
    if kind in {"number", "float", "numeric", "integer", "int"}:
        number = parse_number(value, decimal=decimal) * float(scale)
        if not math.isfinite(number):
            raise ValueError("scaled numeric value must be finite")
        if transform in {"abs", "abs_value"}:
            number = abs(number)
        if kind in {"integer", "int"}:
            if not number.is_integer():
                raise ValueError("value is not a whole number")
            return int(number)
        return number
    if kind in {"bool", "boolean"}:
        if isinstance(value, bool):
            return value
        lookup = {"true": True, "yes": True, "y": True, "1": True, "on": True,
                  "false": False, "no": False, "n": False, "0": False, "off": False}
        key = str(value).strip().casefold()
        if key not in lookup:
            raise ValueError("expected yes/no, true/false, 1/0, or on/off")
        return lookup[key]
    if kind in {"date", "datetime"}:
        parsed = pd.to_datetime(value, format=date_format, errors="coerce", utc=True)
        if pd.isna(parsed):
            raise ValueError("invalid date/time or ambiguous date format")
        return parsed.isoformat()
    if kind == "period":
        raw = str(value).strip().upper().replace(" ", "")
        match = re.fullmatch(r"(?:FY)?(\d{4})(?:[-/]?Q([1-4]))?", raw)
        if match:
            return match.group(1) if not match.group(2) else f"{match.group(1)}-Q{match.group(2)}"
        match = re.fullmatch(r"(\d{4})[-/]?(\d{2})", raw)
        if match and 1 <= int(match.group(2)) <= 12:
            return f"{match.group(1)}-{match.group(2)}"
        raise ValueError("unsupported period; use YYYY, YYYY-Qn, or YYYY-MM")
    if kind == "json":
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        return json.dumps(json.loads(str(value)), ensure_ascii=False, allow_nan=False)
    raise ValueError(f"unsupported target type: {kind}")


def frame_fingerprint(frame: pd.DataFrame) -> str:
    """Return a deterministic SHA-256 fingerprint for a tabular evidence snapshot."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("A DataFrame is required for fingerprinting.")
    payload = {
        "columns": [str(column) for column in frame.columns],
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "data": json.loads(frame.to_json(orient="split", date_format="iso",
                                        date_unit="ns", default_handler=str)),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def apply_mapping(
    source: pd.DataFrame,
    mapping: dict[str, str],
    *,
    field_types: dict[str, str] | None = None,
    defaults: dict[str, Any] | None = None,
    required_fields: Iterable[str] = (),
    decimal: str = "auto",
    date_formats: dict[str, str] | None = None,
    transforms: dict[str, str] | None = None,
    scales: dict[str, float] | None = None,
    key_fields: Iterable[str] = (),
    duplicate_policy: str = "flag",
    drop_invalid_rows: bool = False,
) -> dict[str, Any]:
    """Apply an explicit field mapping and return data, cell diagnostics and field statistics."""
    if not isinstance(source, pd.DataFrame) or source.empty:
        raise ValueError("A non-empty source DataFrame is required.")
    if not source.columns.is_unique:
        raise ValueError("Source columns must be unique.")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("At least one target-to-source field mapping is required.")
    if any(not isinstance(v, str) for v in mapping.values()):
        raise ValueError("Source column references must be strings.")
    if any(not isinstance(k, str) or not k.strip() for k in mapping):
        raise ValueError("Target field names must be non-empty strings.")
    if any(v != "" and v not in source.columns for v in mapping.values()):
        raise ValueError("Every mapping needs an existing source column.")
    if len({k.casefold() for k in mapping}) != len(mapping):
        raise ValueError("Target field names must be unique.")
    if duplicate_policy not in {"keep", "flag", "drop"}:
        raise ValueError("duplicate_policy must be keep, flag, or drop.")
    if decimal not in {"auto", "dot", "comma"}:
        raise ValueError("decimal mode must be auto, dot, or comma")

    if any(not isinstance(target, str) or not target.strip() for target in mapping):
        raise ValueError("Target field names must be non-empty strings.")
    if any(not isinstance(source_col, str) for source_col in mapping.values()):
        raise ValueError("Source column references must be strings.")
    if not isinstance(decimal, str) or decimal not in {"auto", "dot", "comma"}:
        raise ValueError("decimal mode must be auto, dot, or comma")
    if not isinstance(duplicate_policy, str) or duplicate_policy not in {"keep", "flag", "drop"}:
        raise ValueError("duplicate_policy must be keep, flag, or drop.")
    field_types = {} if field_types is None else field_types
    defaults = {} if defaults is None else defaults
    date_formats = {} if date_formats is None else date_formats
    transforms = {} if transforms is None else transforms
    scales = {} if scales is None else scales
    for label, options in (("field_types", field_types), ("defaults", defaults),
                           ("date_formats", date_formats), ("transforms", transforms),
                           ("scales", scales)):
        if not isinstance(options, dict):
            raise ValueError(f"{label} must be a target-to-value dictionary.")
        if not set(options).issubset(mapping):
            raise ValueError(f"{label} contains targets that are not mapped.")
    if isinstance(required_fields, (str, bytes)) or isinstance(key_fields, (str, bytes)):
        raise ValueError("Required and duplicate key fields must be collections of target names.")
    try:
        required = set(required_fields)
        keys = list(dict.fromkeys(key_fields))
    except TypeError as exc:
        raise ValueError("Required and duplicate key fields must be valid target names.") from exc
    if not required.issubset(mapping):
        raise ValueError("Required fields must be present in the target mapping.")
    if not set(keys).issubset(mapping):
        raise ValueError("Duplicate key fields must be mapped target fields.")
    allowed_transforms = {None, "none", "upper", "lower", "trim", "abs", "abs_value"}
    for target, transform in transforms.items():
        if not isinstance(transform, str) or transform.casefold() not in allowed_transforms:
            raise ValueError(f"Unsupported transform for {target}.")
    normalized_scales = {}
    for target, scale in scales.items():
        if isinstance(scale, bool):
            raise ValueError(f"Scale for {target} must be a finite number.")
        try:
            numeric_scale = float(scale)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Scale for {target} must be a finite number.") from exc
        if not math.isfinite(numeric_scale):
            raise ValueError(f"Scale for {target} must be a finite number.")
        normalized_scales[target] = numeric_scale
    scales = normalized_scales

    output = pd.DataFrame(index=source.index)
    diagnostics: list[dict[str, Any]] = []
    field_stats: dict[str, dict[str, Any]] = {}
    row_has_error = pd.Series(False, index=source.index)

    for target, source_col in mapping.items():
        kind = field_types.get(target, "string")
        values: list[Any] = []
        ok = empty = errors = 0
        first_error = ""
        raw_series = source[source_col] if source_col else pd.Series([None] * len(source), index=source.index)
        for idx, raw in raw_series.items():
            try:
                casted = _cast(raw, kind, decimal=decimal, date_format=date_formats.get(target),
                               transform=transforms.get(target), scale=scales.get(target, 1.0))
                if casted is None and target in defaults and defaults[target] is not None:
                    casted = _cast(defaults[target], kind, decimal=decimal,
                                   date_format=date_formats.get(target), transform=transforms.get(target),
                                   scale=scales.get(target, 1.0))
                if casted is None and target in required:
                    raise ValueError("required value is empty")
                if casted is None:
                    empty += 1
                else:
                    ok += 1
                values.append(casted)
            except (ValueError, TypeError, OverflowError) as exc:
                errors += 1
                row_has_error.loc[idx] = True
                message = str(exc)
                if not first_error:
                    first_error = f"row {idx}: {message}"
                diagnostics.append({"source_row": idx, "field": target, "source_column": source_col,
                                    "source_value": str(raw)[:200], "issue": message})
                values.append(None)
        output[target] = values
        field_stats[target] = {"ok": ok, "empty": empty, "errors": errors, "first_error": first_error}

    duplicate_mask = pd.Series(False, index=source.index)
    if keys:
        duplicate_mask = output.duplicated(subset=keys, keep="first")
    if duplicate_policy == "flag" and keys:
        for idx in output.index[duplicate_mask]:
            diagnostics.append({"source_row": idx, "field": ",".join(keys), "source_column": "",
                                "source_value": "", "issue": "duplicate key"})
    if duplicate_policy == "drop" and keys:
        output = output.loc[~duplicate_mask]
    if drop_invalid_rows:
        output = output.loc[~row_has_error]
    output.insert(0, "Source Row", output.index)
    issue_frame = pd.DataFrame(diagnostics, columns=[
        "source_row", "field", "source_column", "source_value", "issue"
    ])
    final_output = output.reset_index(drop=True)
    source_fingerprint = frame_fingerprint(source)
    output_fingerprint = frame_fingerprint(final_output)
    mapping_payload = {
        "mapping": mapping, "field_types": field_types, "defaults": defaults,
        "required_fields": sorted(required), "decimal": decimal,
        "date_formats": date_formats, "transforms": transforms,
        "scales": scales, "key_fields": keys,
        "duplicate_policy": duplicate_policy, "drop_invalid_rows": bool(drop_invalid_rows),
    }
    mapping_fingerprint = hashlib.sha256(json.dumps(
        mapping_payload, sort_keys=True, ensure_ascii=False, default=str,
        separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    quality_summary = {
        "rows_in": int(len(source)),
        "rows_out": int(len(final_output)),
        "invalid_rows": int(row_has_error.sum()),
        "error_cells": int(sum(item["errors"] for item in field_stats.values())),
        "duplicate_rows": int(duplicate_mask.sum()),
        "issue_count": int(len(issue_frame)),
        "invalid_row_rate": float(row_has_error.mean()) if len(row_has_error) else 0.0,
        "output_retention_rate": float(len(final_output) / len(source)) if len(source) else 0.0,
    }
    return {
        "data": final_output,
        "issues": issue_frame,
        "field_stats": pd.DataFrame.from_dict(field_stats, orient="index").rename_axis("field").reset_index(),
        "rows_in": len(source),
        "rows_out": len(output),
        "error_cells": int(sum(item["errors"] for item in field_stats.values())),
        "duplicate_rows": int(duplicate_mask.sum()),
        "invalid_rows": int(row_has_error.sum()),
        "clean": not diagnostics,
        "quality_summary": quality_summary,
        "source_fingerprint": source_fingerprint,
        "output_fingerprint": output_fingerprint,
        "mapping_fingerprint": mapping_fingerprint,
    }
