from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def data_mapping_page():
    st.title("DATA MAPPING & IMPORT STUDIO")
    st.caption("Map files or native connector results into nine normalized schemas with validation, transformations and revisioned specifications.")
    handoff_frame = st.session_state.get("mapping_handoff_frame")
    source_mode = "Upload file"
    if isinstance(handoff_frame, pd.DataFrame) and not handoff_frame.empty:
        source_mode = st.radio(
            "Input source",
            ["Upload file", "Use latest native connector result"],
            horizontal=True,
            key="mapping_input_source",
        )
    if source_mode != "Use latest native connector result":
        st.session_state.pop("mapping_handoff_provenance", None)
    if source_mode == "Use latest native connector result":
        source = handoff_frame.copy()
        source_label = str(st.session_state.get("mapping_handoff_label", "Native connector"))
        st.success(f"Using connector result: {source_label} · {len(source):,} rows.")
        if st.button("CLEAR CONNECTOR HANDOFF", key="clear_mapping_handoff"):
            st.session_state.pop("mapping_handoff_frame", None)
            st.session_state.pop("mapping_handoff_label", None)
            st.rerun()
    else:
        upload = st.file_uploader("Upload CSV, JSON or Excel workbook", type=["csv", "json", "xlsx"], key="mapping_upload")
        if upload is None:
            st.info("Upload a CSV, JSON or XLSX file, or send a tabular result from Native Data Connectors.")
            st.code("date,symbol,close,volume\n2026-01-02,BBCA.JK,9000,12500000\n2026-01-05,BBCA.JK,9100,13000000", language="csv")
            return
        try:
            source_label = upload.name
            suffix = Path(upload.name).suffix.casefold()
            if suffix == ".csv":
                source = pd.read_csv(upload)
            elif suffix == ".json":
                source = pd.read_json(upload)
            elif suffix == ".xlsx":
                workbook = pd.ExcelFile(upload)
                sheet_name = st.selectbox("Excel worksheet", workbook.sheet_names, key="mapping_excel_sheet")
                source = pd.read_excel(workbook, sheet_name=sheet_name)
            else:
                raise ValueError("Unsupported file format.")
        except Exception as exc:
            st.error(f"Source file could not be parsed: {type(exc).__name__}: {exc}")
            return
    if source.empty or len(source.columns) == 0:
        st.warning("The uploaded CSV contains no data rows or columns.")
        return
    st.subheader("Source preview")
    st.caption(f"{len(source):,} rows · {len(source.columns)} columns")
    st.dataframe(source.head(30), use_container_width=True, hide_index=True)
    from target_schema_engine import get_schema, schema_names, suggest_columns, validate_schema_output

    st.subheader("Import / export mapping specification")
    mapping_spec_upload = st.file_uploader(
        "Import a reusable mapping specification (JSON)",
        type=["json"],
        key="mapping_spec_json_upload",
    )
    if st.button(
        "IMPORT MAPPING SPECIFICATION",
        key="import_mapping_spec_json",
        disabled=mapping_spec_upload is None,
    ):
        try:
            from mapping_spec_io import parse_mapping_spec_json
            imported_spec = parse_mapping_spec_json(mapping_spec_upload.getvalue())
            st.session_state["_mapping_spec_load_pending"] = {
                "mapping_id": None, "revision": None, "spec": imported_spec
            }
            st.success(f"Imported specification: {imported_spec['name']}. Review the mapping before applying.")
            st.rerun()
        except (ValueError, TypeError, UnicodeError) as exc:
            st.error(f"Mapping specification import rejected: {exc}")

    pending_spec = st.session_state.pop("_mapping_spec_load_pending", None)
    if pending_spec:
        pending_saved = pending_spec.get("spec", {})
        if pending_saved.get("target_schema") in schema_names():
            st.session_state["mapping_target_schema"] = pending_saved["target_schema"]

    target_schema_name = st.selectbox(
        "Native Fincept target schema",
        schema_names(),
        index=0,
        key="mapping_target_schema",
        help="Choose one of the nine normalized schemas used by Fincept Data Mapping.",
    )
    target_schema = get_schema(target_schema_name)
    st.caption(f"{target_schema.name} · {target_schema.description}")
    schema = {
        field.name: list(field.aliases)
        for field in target_schema.fields
    }
    suggestions = suggest_columns(target_schema, list(source.columns))
    # Apply a selected saved mapping before rendering widgets so Streamlit state is set safely.
    if pending_spec:
        from mapping_spec_io import reconcile_source_columns
        saved = pending_spec.get("spec", {})
        resolution = reconcile_source_columns(
            saved, list(source.columns), suggestions=suggestions
        )
        resolved_mapping = resolution["mapping"]
        valid_targets = set(resolved_mapping)
        for target in schema:
            st.session_state[f"map_{target}"] = "— Not mapped —"
        schema_types = {field.name: field.kind for field in target_schema.fields}
        for target in schema:
            st.session_state[f"map_type_{target}"] = schema_types.get(target, "string")
        for target, source_col in resolved_mapping.items():
            if target in valid_targets:
                st.session_state[f"map_{target}"] = "— Constant / default —" if source_col == "" else source_col
        if resolution["remapped"]:
            details = "; ".join(
                f"{target}: {old} → {new}"
                for target, (old, new) in resolution["remapped"].items()
            )
            st.info(f"Source columns automatically matched by native schema aliases. Review these suggestions before applying: {details}")
        if resolution["missing"]:
            details = "; ".join(
                f"{target} expected '{old}'"
                for target, old in resolution["missing"].items()
            )
            st.warning(f"Some saved source columns are unavailable and were left unmapped: {details}")
        for target, kind in saved.get("field_types", {}).items():
            if target in valid_targets:
                st.session_state[f"map_type_{target}"] = kind
        for target in schema:
            st.session_state[f"map_default_{target}"] = saved.get("defaults", {}).get(target, "")
            st.session_state[f"map_date_format_{target}"] = saved.get("date_formats", {}).get(target) or ""
            st.session_state[f"map_transform_{target}"] = saved.get("transforms", {}).get(target) or "none"
            st.session_state[f"map_scale_{target}"] = float(saved.get("scales", {}).get(target, 1.0))
        options_saved = saved.get("options", {})
        st.session_state["mapping_required_fields"] = [
            item for item in options_saved.get("required_fields", []) if item in valid_targets
        ]
        st.session_state["mapping_key_fields"] = [
            item for item in options_saved.get("key_fields", []) if item in valid_targets
        ]
        st.session_state["mapping_decimal_mode"] = options_saved.get("decimal", "auto")
        st.session_state["mapping_duplicate_policy"] = options_saved.get("duplicate_policy", "flag")
        st.session_state["mapping_drop_invalid"] = options_saved.get("drop_invalid_rows", False)
        st.session_state["mapping_spec_id"] = pending_spec.get("mapping_id")
        st.session_state["mapping_spec_name"] = saved.get("name", "")
    st.subheader("Saved mapping specifications")
    try:
        from mapping_spec_store import MappingSpecStore
        spec_store = MappingSpecStore()
        saved_specs = spec_store.list_specs()
    except Exception as exc:
        spec_store = None
        saved_specs = []
        st.warning(f"Saved mapping store is unavailable: {type(exc).__name__}")
    if saved_specs and spec_store is not None:
        saved_labels = {
            f"{item['name']} · r{item['current_revision']} · {item['updated_at']}": item["mapping_id"]
            for item in saved_specs
        }
        selected_saved_label = st.selectbox(
            "Available saved mappings", list(saved_labels), key="mapping_saved_selection"
        )
        selected_mapping_id = saved_labels[selected_saved_label]
        revision_rows = spec_store.revisions(selected_mapping_id)
        revision_options = [int(item["revision"]) for item in revision_rows]
        selected_revision = st.selectbox(
            "Revision history", revision_options, index=0, key="mapping_saved_revision"
        )
        if st.button("LOAD SELECTED MAPPING SPEC", key="load_mapping_spec"):
            selected_spec = spec_store.get(selected_mapping_id, revision=selected_revision)
            if selected_spec:
                st.session_state["_mapping_spec_load_pending"] = selected_spec
                st.rerun()
        st.caption(f"{len(saved_specs)} saved specification(s); each save creates an immutable revision.")
    else:
        st.info("No saved mapping specifications yet. Save a mapping below to reuse its field rules and validation settings.")
    st.subheader("Field mapping")
    mapping = {}
    options = ["— Not mapped —", "— Constant / default —"] + [str(c) for c in source.columns]
    for target, suggested in suggestions.items():
        default = str(suggested) if suggested is not None else "— Not mapped —"
        idx = options.index(default) if default in options else 0
        chosen = st.selectbox(f"{target}", options, index=idx, key=f"map_{target}")
        if chosen != "— Not mapped —":
            mapping[target] = "" if chosen == "— Constant / default —" else chosen
    selected_sources = list(mapping.values())
    if len(selected_sources) != len(set(selected_sources)):
        st.warning("One source column is mapped to multiple targets. Confirm this is intentional before exporting.")
    st.subheader("Target field types and transformation")
    type_options = ["string", "number", "integer", "boolean", "date", "period", "json"]
    field_types, defaults, date_formats, transforms, scales = {}, {}, {}, {}, {}
    for target in mapping:
        default_type = next(
            (field.kind for field in target_schema.fields if field.name == target),
            "string",
        )
        type_idx = type_options.index(default_type)
        field_types[target] = st.selectbox(
            f"Type · {target}", type_options, index=type_idx, key=f"map_type_{target}"
        )
        with st.expander(f"Advanced field rules · {target}", expanded=(mapping[target] == "")):
            default_value = st.text_input(
                f"Default / constant value · {target}",
                value="",
                key=f"map_default_{target}",
                help="Used when the source cell is empty; also supplies a constant when no source column is selected.",
            )
            if default_value != "":
                defaults[target] = default_value
            date_format = st.text_input(
                f"Date format · {target}",
                value="",
                key=f"map_date_format_{target}",
                placeholder="auto or e.g. %d/%m/%Y",
            ).strip()
            date_formats[target] = None if not date_format or date_format.casefold() == "auto" else date_format
            transforms[target] = st.selectbox(
                f"Transform · {target}",
                ["none", "upper", "lower", "trim", "abs"],
                key=f"map_transform_{target}",
            )
            scales[target] = st.number_input(
                f"Numeric scale · {target}",
                min_value=0.000000001,
                value=1.0,
                step=0.1,
                format="%.9f",
                key=f"map_scale_{target}",
            )
            if transforms[target] == "none":
                transforms[target] = None
    mandatory_schema_fields = [
        field.name for field in target_schema.fields if field.required and field.name in mapping
    ]
    default_keys = [field for field in target_schema.key_fields if field in mapping]
    required_fields = st.multiselect(
        "Required target fields (native mandatory fields are always enforced)",
        list(mapping),
        default=list(dict.fromkeys(mandatory_schema_fields)),
        key="mapping_required_fields",
    )
    required_fields = list(dict.fromkeys(required_fields + mandatory_schema_fields))
    key_fields = st.multiselect(
        "Duplicate-detection key fields",
        list(mapping),
        default=default_keys,
        key="mapping_key_fields",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        decimal_mode = st.selectbox("Number convention", ["auto", "dot", "comma"], key="mapping_decimal_mode")
    with c2:
        duplicate_policy = st.selectbox("Duplicate policy", ["flag", "keep", "drop"], key="mapping_duplicate_policy")
    with c3:
        drop_invalid = st.checkbox("Exclude rows with invalid cells", value=False, key="mapping_drop_invalid")
    try:
        from data_mapping_engine import apply_mapping
        result = apply_mapping(
            source, mapping, field_types=field_types, defaults=defaults,
            date_formats=date_formats, transforms=transforms, scales=scales,
            required_fields=required_fields, decimal=decimal_mode, key_fields=key_fields,
            duplicate_policy=duplicate_policy,
            drop_invalid_rows=drop_invalid,
        )
    except (ValueError, TypeError) as exc:
        st.error(f"Mapping specification is invalid: {exc}")
        return
    mapped = result["data"]
    stats = result["field_stats"]
    issues_frame = result["issues"]
    schema_issues = validate_schema_output(mapped, target_schema_name)
    if "__ulil_target_schema" not in mapped.columns:
        mapped.insert(0, "__ulil_target_schema", target_schema_name)
    if "__ulil_source_label" not in mapped.columns:
        mapped.insert(1, "__ulil_source_label", source_label)
    st.subheader("Native schema validation")
    if schema_issues.empty:
        st.success(f"{target_schema_name}: no cross-field or domain integrity issues detected.")
    else:
        st.warning(f"{len(schema_issues):,} native schema integrity issue(s) detected.")
        st.dataframe(schema_issues.head(500), use_container_width=True, hide_index=True)
        issues_frame = pd.concat([issues_frame, schema_issues.assign(
            source_column="", source_value=""
        )[["source_row","field","source_column","source_value","issue"]]], ignore_index=True)
    st.subheader("Mapping quality and diagnostics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Input rows", f"{result['rows_in']:,}")
    c2.metric("Output rows", f"{result['rows_out']:,}")
    c3.metric("Invalid rows", f"{result['invalid_rows']:,}")
    c4.metric("Error cells", f"{result['error_cells']:,}")
    c5.metric("Duplicate keys", f"{result['duplicate_rows']:,}")
    with st.expander("Evidence provenance & reproducibility", expanded=False):
        st.caption("SHA-256 fingerprints identify the exact source snapshot, mapping rules and mapped output. They are provenance checks, not digital signatures.")
        st.code(
            "Source: " + result["source_fingerprint"] + "\n"
            + "Mapping rules: " + result["mapping_fingerprint"] + "\n"
            + "Mapped output: " + result["output_fingerprint"],
            language="text",
        )
        st.json(result["quality_summary"])
    if issues_frame.empty:
        st.success("No mapping or duplicate-key issues detected.")
    else:
        st.warning(f"{len(issues_frame):,} mapping diagnostics require review.")
        st.dataframe(issues_frame.head(500), use_container_width=True, hide_index=True)
        st.download_button(
            "EXPORT MAPPING DIAGNOSTICS CSV", issues_frame.to_csv(index=False).encode("utf-8"),
            "ulil_mapping_diagnostics.csv", "text/csv",
        )
    st.subheader("Per-field conversion statistics")
    st.dataframe(stats, use_container_width=True, hide_index=True)
    st.subheader("Mapped data preview")
    st.dataframe(mapped.head(50), use_container_width=True, hide_index=True)
    st.download_button(
        "EXPORT MAPPED CSV", mapped.to_csv(index=False).encode("utf-8"),
        "ulil_mapped_dataset.csv", "text/csv", disabled=mapped.empty,
    )
    if not mapped.empty:
        from core_workflow_handoff import publish_dataset_handoff
        h1, h2 = st.columns(2)
        with h1:
            if st.button("SEND MAPPED DATASET TO EXCEL WORKBENCH", key="mapping_send_excel", disabled=not issues_frame.empty or not schema_issues.empty):
                try:
                    publish_dataset_handoff(st.session_state, mapped, source_label, ("excel",),
                                            {"workflow": "Data Mapping", "target_schema": target_schema_name,
                                             "source_fingerprint": result.get("source_fingerprint", ""),
                                             "mapping_fingerprint": result.get("mapping_fingerprint", ""),
                                             "output_fingerprint": result.get("output_fingerprint", ""),
                                             "upstream_mcp": ({**st.session_state.get("mapping_handoff_provenance", {}), "mapping_validation_status": "passed", "human_mapping_review_required": False, "mapping_fingerprint": result.get("mapping_fingerprint", ""), "mapped_output_fingerprint": result.get("output_fingerprint", "")} if st.session_state.get("mapping_handoff_provenance") else None)})
                    st.success("Validated dataset handed to Excel Workbench. Open Excel to continue editing.")
                except ValueError as exc:
                    st.error(str(exc))
        with h2:
            if st.button("SEND MAPPED DATASET TO REPORT BUILDER", key="mapping_send_report", disabled=not issues_frame.empty or not schema_issues.empty):
                try:
                    publish_dataset_handoff(st.session_state, mapped, source_label, ("report",),
                                            {"workflow": "Data Mapping", "target_schema": target_schema_name,
                                             "source_fingerprint": result.get("source_fingerprint", ""),
                                             "mapping_fingerprint": result.get("mapping_fingerprint", ""),
                                             "output_fingerprint": result.get("output_fingerprint", ""),
                                             "upstream_mcp": ({**st.session_state.get("mapping_handoff_provenance", {}), "mapping_validation_status": "passed", "human_mapping_review_required": False, "mapping_fingerprint": result.get("mapping_fingerprint", ""), "mapped_output_fingerprint": result.get("output_fingerprint", "")} if st.session_state.get("mapping_handoff_provenance") else None)})
                    st.success("Validated dataset handed to Report Builder. Open Report Builder to create Markdown, HTML and PDF outputs.")
                except ValueError as exc:
                    st.error(str(exc))
    if target_schema_name == "OHLCV":
        st.subheader("Market Data Warehouse handoff")
        st.caption("Publish only schema-clean OHLCV rows into the shared historical warehouse. Invalid rows and duplicate symbol/timestamp keys are blocked; this does not trigger trades.")
        if st.button(
            "ARCHIVE MAPPED OHLCV TO MARKET DATA WAREHOUSE",
            type="primary",
            key="mapping_archive_ohlcv",
            disabled=mapped.empty or not schema_issues.empty,
        ):
            try:
                from market_data_hub import prepare_mapped_ohlcv_for_warehouse, archive_market_history_to_warehouse
                warehouse_frame = prepare_mapped_ohlcv_for_warehouse(mapped)
                archived = archive_market_history_to_warehouse(
                    warehouse_frame, interval="1d", provider="ULIL Data Mapping"
                )
                st.success(
                    f"Archived {archived['bars_validated']:,} validated bars across "
                    f"{archived['instruments']} instruments; "
                    f"{archived['rows_inserted_or_updated']:,} rows inserted or updated."
                )
            except Exception as exc:
                st.error(f"Warehouse handoff blocked: {type(exc).__name__}: {exc}")
    st.subheader("Save reusable mapping specification")
    spec_name = st.text_input(
        "Mapping specification name",
        value=st.session_state.get("mapping_spec_name", "New Data Mapping"),
        key="mapping_spec_name",
        max_chars=120,
    )
    spec_payload = {
        "version": 1,
        "name": spec_name,
        "target_schema": target_schema_name,
        "mapping": mapping,
        "field_types": field_types,
        "defaults": defaults,
        "date_formats": date_formats,
        "transforms": transforms,
        "scales": scales,
        "options": {
            "decimal": decimal_mode,
            "required_fields": required_fields,
            "key_fields": key_fields,
            "duplicate_policy": duplicate_policy,
            "drop_invalid_rows": drop_invalid,
        },
    }
    try:
        from mapping_spec_io import serialize_mapping_spec_json
        spec_json = serialize_mapping_spec_json(spec_payload)
        spec_export_error = ""
    except (ValueError, TypeError) as exc:
        spec_json = ""
        spec_export_error = str(exc)
    st.download_button(
        "EXPORT MAPPING SPECIFICATION JSON",
        spec_json.encode("utf-8") if spec_json else b"",
        "ulil_mapping_specification.json",
        "application/json",
        disabled=not bool(spec_json),
        key="export_mapping_spec_json",
    )
    if spec_export_error:
        st.caption(f"JSON export unavailable until the specification is valid: {spec_export_error}")
    st.subheader("Persistent mapping execution audit")
    st.caption("Record an explicit mapping run with source/specification fingerprints, quality counts and a verifiable hash-linked audit entry. No source rows or credentials are stored in the audit log.")
    if st.button(
        "COMMIT CURRENT MAPPING RUN TO AUDIT TRAIL",
        key="commit_mapping_run_audit",
        disabled=not bool(mapping) or mapped.empty,
    ):
        try:
            from mapping_run_audit import MappingRunAuditStore, dataframe_fingerprint
            audit_store = MappingRunAuditStore()
            audit_entry = audit_store.append_run(
                source_label=source_label,
                source_sha256=dataframe_fingerprint(source),
                target_schema=target_schema_name,
                spec=spec_payload,
                rows_in=int(result["rows_in"]),
                rows_out=int(result["rows_out"]),
                invalid_rows=int(result["invalid_rows"]),
                error_cells=int(result["error_cells"]),
                duplicate_rows=int(result["duplicate_rows"]),
                schema_issues=int(len(schema_issues)),
                mapping_issues=int(len(issues_frame)),
            )
            st.success(
                f"Audit run {audit_entry['run_id']} recorded · "
                f"SHA-256 {audit_entry['entry_sha256'][:16]}…"
            )
        except Exception as exc:
            st.error(f"Could not record mapping audit: {type(exc).__name__}: {exc}")
    try:
        from mapping_run_audit import MappingRunAuditStore
        audit_store = MappingRunAuditStore()
        audit_rows = audit_store.list_runs(limit=25)
        audit_check = audit_store.verify_chain()
        if audit_check["valid"]:
            st.success(
                f"Audit chain verified · {audit_check['entries']:,} entries · "
                f"head {audit_check['head_sha256'][:16] if audit_check['head_sha256'] else 'empty'}"
            )
        else:
            st.error(
                f"Audit chain integrity failure at entry {audit_check['failed_run_id']}: "
                f"{audit_check['reason']}"
            )
        if audit_rows:
            audit_frame = pd.DataFrame(audit_rows)
            st.dataframe(audit_frame, use_container_width=True, hide_index=True)
            st.download_button(
                "EXPORT MAPPING RUN AUDIT CSV",
                audit_frame.to_csv(index=False).encode("utf-8"),
                "ulil_mapping_run_audit.csv",
                "text/csv",
                key="export_mapping_run_audit",
            )
        else:
            st.info("No mapping execution has been committed to the audit trail yet.")
    except Exception as exc:
        st.warning(f"Mapping audit store is unavailable: {type(exc).__name__}: {exc}")
    if st.button("SAVE MAPPING SPECIFICATION + NEW REVISION", key="save_mapping_spec", disabled=not bool(mapping)):
        try:
            saved = spec_store.save(
                spec_payload, mapping_id=st.session_state.get("mapping_spec_id")
            ) if spec_store is not None else None
            if saved:
                st.session_state["mapping_spec_id"] = saved["mapping_id"]
                st.session_state["mapping_spec_name"] = saved["name"]
                st.success(f"Saved {saved['name']} · revision {saved['revision']}.")
                st.rerun()
            else:
                st.error("Mapping specification store is unavailable.")
        except (ValueError, TypeError, OSError) as exc:
            st.error(f"Could not save mapping specification: {exc}")
    st.caption("Specifications store field rules and options only. API keys, passwords, tokens and authorization headers are rejected and are never saved. On hosted ephemeral filesystems, configure ULIL_DATA_MAPPING_DB to a persistent disk path to retain saved mappings across restarts.")
    st.caption("The engine supports explicit string, numeric, integer, boolean, date/time, period and JSON casts; configurable decimal conventions; required-field checks; per-cell diagnostics; and duplicate-key flag/keep/drop policies. It does not independently verify source provenance, accounting definitions, corporate actions or market-data entitlements.")


def build_research_report(
    frame: pd.DataFrame,
    title: str,
    commentary: str = "",
    metric_col: str | None = None,
    dimension: str | None = None,
    source_name: str = "uploaded dataset",
    provenance: dict | None = None,
) -> dict[str, bytes | str]:
    """Build consistent Markdown, HTML and PDF research outputs from a supplied dataset."""
    from datetime import datetime, timezone
    from html import escape
    from io import BytesIO
    import hashlib
    import json

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("A non-empty DataFrame is required to build a report.")
    if not frame.columns.is_unique:
        raise ValueError("Dataset columns must be unique before report generation.")
    clean_title = str(title or "").strip()
    if not clean_title or len(clean_title) > 180:
        raise ValueError("Report title must contain 1–180 characters.")
    commentary = str(commentary or "").strip()
    source_name = str(source_name or "uploaded dataset").strip()[:240]
    provenance = provenance if isinstance(provenance, dict) else {}
    provenance_json = __import__("json").dumps(provenance, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if len(provenance_json.encode("utf-8")) > 20_000:
        raise ValueError("Report provenance exceeds the 20 KB safety limit.")
    if metric_col not in (None, "—") and metric_col not in frame.columns:
        raise ValueError("Selected numeric metric does not exist in the dataset.")
    if dimension not in (None, "—") and dimension not in frame.columns:
        raise ValueError("Selected grouping field does not exist in the dataset.")

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    missing_cells = int(frame.isna().sum().sum())
    duplicate_rows = int(frame.duplicated().sum())
    profile = pd.DataFrame({
        "Field": [str(column) for column in frame.columns],
        "Data type": [str(frame[column].dtype) for column in frame.columns],
        "Missing": [int(frame[column].isna().sum()) for column in frame.columns],
        "Missing %": [float(frame[column].isna().mean() * 100) for column in frame.columns],
        "Distinct": [int(frame[column].nunique(dropna=True)) for column in frame.columns],
    })
    fingerprint_payload = {
        "columns": [str(column) for column in frame.columns],
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "values_sha256": hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest(),
    }
    dataset_sha256 = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    numeric_summary = pd.DataFrame()
    group_summary = pd.DataFrame()
    if metric_col not in (None, "—"):
        values = pd.to_numeric(frame[metric_col], errors="coerce")
        finite_values = values.where(values.map(lambda value: pd.notna(value) and __import__("math").isfinite(float(value))))
        if finite_values.notna().any():
            numeric_summary = finite_values.describe().rename("Value").to_frame()
        if dimension not in (None, "—", metric_col):
            grouped = pd.DataFrame({
                "Group": frame[dimension].astype("string").fillna("(missing)"),
                "Value": finite_values,
            }).dropna(subset=["Value"])
            group_summary = (grouped.groupby("Group")["Value"].agg(["count", "mean", "min", "max"])
                             .reset_index().sort_values("mean", ascending=False).head(30))

    fields = [str(column) for column in frame.columns]
    markdown = [
        f"# {clean_title}", "", f"Generated: {generated}", f"Source file: {source_name}",
        f"Rows: {len(frame):,} · Columns: {len(frame.columns)} · Missing cells: {missing_cells:,} · Duplicate rows: {duplicate_rows:,}",
        f"Dataset SHA-256: {dataset_sha256}", "", "## Source provenance", provenance_json if provenance else "No upstream handoff manifest supplied.", "", "## Analyst commentary", commentary or "No analyst commentary supplied.",
        "", "## Dataset fields", ", ".join(fields), "", "## Field-level data quality",
        profile.to_csv(index=False), "", "## Numeric summary",
        numeric_summary.to_csv() if not numeric_summary.empty else "No valid numeric metric selected.",
        "", "## Group summary",
        group_summary.to_csv(index=False) if not group_summary.empty else "No grouping summary selected.",
        "", "## Data limitations",
        "This report summarizes only the uploaded dataset. It does not independently verify source provenance, accounting definitions, market-data entitlements, corporate actions, or investment suitability. It is not an investment recommendation.",
    ]
    markdown_text = "\n".join(markdown)

    preview_html = frame.head(100).to_html(index=False, border=0, escape=True, classes="data-table")
    numeric_html = numeric_summary.to_html(escape=True, border=0) if not numeric_summary.empty else "<p>No valid numeric metric selected.</p>"
    group_html = group_summary.to_html(index=False, escape=True, border=0) if not group_summary.empty else "<p>No grouping summary selected.</p>"
    profile_html = profile.to_html(index=False, escape=True, border=0, float_format=lambda value: f"{value:.2f}")
    html_text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(clean_title)}</title><style>body{{font:15px/1.55 Arial,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#172033}}h1,h2{{color:#10243a}}.meta{{color:#536273}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}}th,td{{border:1px solid #d9e0e8;padding:7px;text-align:left}}th{{background:#eef3f8}}.note{{white-space:pre-wrap;background:#f6f8fa;padding:14px;border-left:3px solid #64748b}}.limit{{color:#596579;font-size:13px}}</style></head><body><h1>{escape(clean_title)}</h1><p class="meta">Generated {escape(generated)} · Source: {escape(source_name)}</p><p>{len(frame):,} rows · {len(frame.columns)} columns · {missing_cells:,} missing cells · {duplicate_rows:,} duplicate rows</p><p>Dataset SHA-256: <code>{dataset_sha256}</code></p><h2>Source provenance</h2><pre>{escape(provenance_json if provenance else "No upstream handoff manifest supplied.")}</pre><h2>Field-level data quality</h2>{profile_html}<h2>Analyst commentary</h2><div class="note">{escape(commentary or 'No analyst commentary supplied.')}</div><h2>Numeric summary</h2>{numeric_html}<h2>Group summary</h2>{group_html}<h2>Dataset preview (first 100 rows)</h2>{preview_html}<h2>Data limitations</h2><p class="limit">This report summarizes only the uploaded dataset. It does not independently verify source provenance, accounting definitions, market-data entitlements, corporate actions, or investment suitability. It is not an investment recommendation.</p></body></html>"""

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, LongTable
    from xml.sax.saxutils import escape as xml_escape

    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=landscape(A4), rightMargin=14*mm, leftMargin=14*mm,
                            topMargin=14*mm, bottomMargin=14*mm, title=clean_title, author="ULIL Terminal",
                            subject=provenance_json if provenance else "No upstream handoff manifest supplied.")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallCell", parent=styles["BodyText"], fontSize=7, leading=9, alignment=TA_LEFT))
    story = [Paragraph(xml_escape(clean_title), styles["Title"]),
             Paragraph(f"Generated {xml_escape(generated)} · Source: {xml_escape(source_name)}", styles["Italic"]),
             Paragraph(f"{len(frame):,} rows · {len(frame.columns)} columns · {missing_cells:,} missing cells · {duplicate_rows:,} duplicate rows", styles["BodyText"]),
             Paragraph(f"Dataset SHA-256: {dataset_sha256}", styles["SmallCell"]),
             Spacer(1, 8), Paragraph("Field-level data quality", styles["Heading2"]),
             LongTable([profile.columns.tolist()] + profile.astype(str).values.tolist(), repeatRows=1, style=TableStyle([
                 ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e8eef5")),
                 ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#aab6c4")),
                 ("FONTSIZE", (0,0), (-1,-1), 7), ("PADDING", (0,0), (-1,-1), 4),
             ])), Spacer(1, 8), Paragraph("Analyst commentary", styles["Heading2"]),
             Paragraph(xml_escape(commentary or "No analyst commentary supplied.").replace("\\n", "<br/>"), styles["BodyText"]),
             Spacer(1, 8), Paragraph("Numeric summary", styles["Heading2"])]
    if not numeric_summary.empty:
        data = [["Statistic", "Value"]] + [[str(index), f"{float(row['Value']):,.6g}"] for index, row in numeric_summary.iterrows()]
        story.append(Table(data, hAlign="LEFT", style=TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e8eef5")),
            ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#aab6c4")),
            ("PADDING", (0,0), (-1,-1), 5),
        ])))
    else:
        story.append(Paragraph("No valid numeric metric selected.", styles["BodyText"]))
    if not group_summary.empty:
        story.extend([Spacer(1, 8), Paragraph("Group summary", styles["Heading2"])])
        data = [[str(column) for column in group_summary.columns]]
        data.extend([[xml_escape(str(value)) for value in row] for row in group_summary.itertuples(index=False, name=None)])
        story.append(LongTable(data, repeatRows=1, style=TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e8eef5")),
            ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#aab6c4")),
            ("FONTSIZE", (0,0), (-1,-1), 7), ("PADDING", (0,0), (-1,-1), 4),
        ])))
    story.extend([Spacer(1, 8), Paragraph("Dataset preview · first 100 rows", styles["Heading2"])])
    sample = frame.head(100).copy().astype("string").fillna("")
    headers = [Paragraph(xml_escape(str(column)), styles["SmallCell"]) for column in sample.columns]
    rows = [[Paragraph(xml_escape(str(value))[:500], styles["SmallCell"]) for value in row]
            for row in sample.itertuples(index=False, name=None)]
    if headers:
        story.append(LongTable([headers] + rows, repeatRows=1, style=TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e8eef5")),
            ("GRID", (0,0), (-1,-1), 0.25, colors.HexColor("#b7c1cc")),
            ("VALIGN", (0,0), (-1,-1), "TOP"), ("FONTSIZE", (0,0), (-1,-1), 6),
            ("PADDING", (0,0), (-1,-1), 3),
        ])))
    story.extend([Spacer(1, 10), Paragraph("Data limitations", styles["Heading2"]),
                  Paragraph("This report summarizes only the uploaded dataset. It does not independently verify source provenance, accounting definitions, market-data entitlements, corporate actions, or investment suitability. It is not an investment recommendation.", styles["BodyText"])])
    story.extend([Spacer(1, 8), Paragraph("Source provenance", styles["Heading2"]),
                  Paragraph(xml_escape(provenance_json if provenance else "No upstream handoff manifest supplied."), styles["SmallCell"])])
    doc.build(story)
    return {"markdown": markdown_text, "html": html_text, "pdf": pdf_buffer.getvalue(),
            "dataset_sha256": dataset_sha256, "quality_profile": profile, "duplicate_rows": duplicate_rows,
            "provenance": provenance}


def report_builder_page():
    st.title("RESEARCH REPORT BUILDER")
    st.caption("Build Markdown, HTML and PDF research reports from an uploaded dataset. No external data or unsupported claims are added.")
    from core_workflow_handoff import consume_dataset_handoff, get_dataset_handoff_provenance
    handoff = consume_dataset_handoff(st.session_state, "report")
    handoff_provenance = get_dataset_handoff_provenance(st.session_state, "report")
    source_options = ["Upload CSV"] + (["Use latest workspace dataset"] if handoff else [])
    source_mode = st.radio("Report data source", source_options, horizontal=True, key="report_data_source")
    handoff_provenance = get_dataset_handoff_provenance(st.session_state, "report") if source_mode == "Use latest workspace dataset" else {}
    if source_mode == "Use latest workspace dataset" and handoff_provenance:
        with st.expander("Upstream source lineage", expanded=True):
            st.json(handoff_provenance)
            st.caption("Lineage identifies the upstream worksheet snapshot and mapping manifest; it does not independently authenticate the original external source.")
    upload = None
    if source_mode == "Use latest workspace dataset" and handoff:
        frame, source_label = handoff
        st.success(f"Using workspace dataset: {source_label} · {len(frame):,} rows.")
    else:
        upload = st.file_uploader("Upload report dataset (CSV)", type=["csv"], key="report_builder_upload")
        if upload is None:
            st.info("Upload a CSV or send a validated dataset from Data Mapping / Excel Workbench.")
            return
        try:
            frame = pd.read_csv(upload)
            source_label = upload.name
        except Exception as exc:
            st.error(f"Unable to read CSV: {exc}")
            return
    if frame.empty:
        st.warning("Dataset is empty.")
        return
    title = st.text_input("Report title", "Market / Portfolio Research Note", key="report_title")
    description = st.text_area("Analyst commentary", "", height=100, key="report_commentary")
    numeric = frame.select_dtypes(include="number").columns.tolist()
    a, b = st.columns(2)
    with a:
        metric_col = st.selectbox("Numeric field for analysis", ["—"] + numeric, key="report_metric")
    with b:
        dimension = st.selectbox("Grouping / category field", ["—"] + [str(col) for col in frame.columns], key="report_dimension")
    st.subheader("Dataset profile")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(frame):,}")
    c2.metric("Columns", len(frame.columns))
    c3.metric("Missing cells", f"{int(frame.isna().sum().sum()):,}")
    st.dataframe(frame.head(25), use_container_width=True, hide_index=True)
    if metric_col != "—":
        series = pd.to_numeric(frame[metric_col], errors="coerce")
        finite = series.where(series.map(lambda value: pd.notna(value) and __import__("math").isfinite(float(value))))
        if finite.notna().any():
            a, b, c, d = st.columns(4)
            a.metric("Mean", f"{finite.mean():,.4g}")
            b.metric("Median", f"{finite.median():,.4g}")
            c.metric("Minimum", f"{finite.min():,.4g}")
            d.metric("Maximum", f"{finite.max():,.4g}")
            if dimension != "—" and dimension != metric_col:
                grouped = pd.DataFrame({"Group": frame[dimension].astype("string").fillna("(missing)"), "Value": finite}).dropna(subset=["Value"])
                grouped = grouped.groupby("Group", as_index=False)["Value"].mean().sort_values("Value", ascending=False).head(30)
                fig = px.bar(grouped, x="Group", y="Value", title=f"Average {metric_col} by {dimension}")
                fig.update_layout(template="plotly_dark", height=380)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("The selected numeric field contains no finite numeric observations.")
    try:
        artifacts = build_research_report(frame, title, description, metric_col, dimension, source_label,
                                          provenance=handoff_provenance)
    except (ValueError, TypeError, ImportError) as exc:
        st.error(f"Report generation failed: {exc}")
        return
    st.subheader("Export research report")
    x, y, z = st.columns(3)
    x.download_button("EXPORT MARKDOWN", artifacts["markdown"].encode("utf-8"), "ulil_research_report.md", "text/markdown")
    y.download_button("EXPORT HTML", artifacts["html"].encode("utf-8"), "ulil_research_report.html", "text/html")
    z.download_button("EXPORT PDF", artifacts["pdf"], "ulil_research_report.pdf", "application/pdf")
    st.download_button("EXPORT SOURCE DATA CSV", frame.to_csv(index=False).encode("utf-8"), "ulil_research_source_data.csv", "text/csv")
    st.caption("Reports contain only supplied data and analyst commentary. The PDF preview includes up to 100 source rows; download the CSV for the full dataset. No external validation or investment recommendation is provided.")
