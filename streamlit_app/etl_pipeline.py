from __future__ import annotations

from typing import Any
import pandas as pd
import streamlit as st


def execute_pipeline(frame: pd.DataFrame, steps: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run an allow-listed, deterministic tabular ETL pipeline; never executes user code."""
    if frame is None or not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    result = frame.copy()
    audit = []
    for number, step in enumerate(steps, 1):
        operation = str(step.get("operation", "")).strip().lower()
        before = len(result)
        detail = ""
        if operation == "rename":
            old, new = str(step.get("from", "")), str(step.get("to", "")).strip()
            if old not in result.columns or not new:
                raise ValueError(f"Step {number}: rename source/target is invalid.")
            if new in result.columns and new != old:
                raise ValueError(f"Step {number}: target column already exists.")
            result = result.rename(columns={old: new})
            detail = f"{old} -> {new}"
        elif operation == "cast_numeric":
            column = str(step.get("column", ""))
            if column not in result.columns:
                raise ValueError(f"Step {number}: unknown column {column}.")
            result[column] = pd.to_numeric(result[column], errors="coerce")
            detail = f"coerce {column} to numeric"
        elif operation == "drop_duplicates":
            subset = step.get("subset")
            if subset:
                unknown = set(subset) - set(result.columns)
                if unknown:
                    raise ValueError(f"Step {number}: unknown duplicate keys: {sorted(unknown)}")
            result = result.drop_duplicates(subset=subset, keep="first")
            detail = "all columns" if not subset else ", ".join(subset)
        elif operation == "drop_missing":
            columns = step.get("columns") or list(result.columns)
            unknown = set(columns) - set(result.columns)
            if unknown:
                raise ValueError(f"Step {number}: unknown required columns: {sorted(unknown)}")
            result = result.dropna(subset=columns)
            detail = ", ".join(columns)
        elif operation == "filter_numeric":
            column = str(step.get("column", ""))
            if column not in result.columns:
                raise ValueError(f"Step {number}: unknown column {column}.")
            values = pd.to_numeric(result[column], errors="coerce")
            lower = step.get("min")
            upper = step.get("max")
            if lower is not None and upper is not None and float(lower) > float(upper):
                raise ValueError(f"Step {number}: minimum exceeds maximum.")
            mask = values.notna()
            if lower is not None:
                mask &= values >= float(lower)
            if upper is not None:
                mask &= values <= float(upper)
            result = result.loc[mask].copy()
            detail = f"{column} within [{lower}, {upper}]"
        elif operation == "trim_text":
            columns = step.get("columns") or list(result.select_dtypes(include=["object", "string"]).columns)
            unknown = set(columns) - set(result.columns)
            if unknown:
                raise ValueError(f"Step {number}: unknown text columns: {sorted(unknown)}")
            for column in columns:
                result[column] = result[column].map(lambda x: x.strip() if isinstance(x, str) else x)
            detail = ", ".join(columns)
        elif operation == "sort":
            column = str(step.get("column", ""))
            if column not in result.columns:
                raise ValueError(f"Step {number}: unknown sort column {column}.")
            result = result.sort_values(column, ascending=bool(step.get("ascending", True)), kind="mergesort")
            detail = f"{column} ({'ascending' if step.get('ascending', True) else 'descending'})"
        else:
            raise ValueError(f"Step {number}: unsupported operation '{operation}'.")
        audit.append({"Step": number, "Operation": operation, "Details": detail,
                      "Rows Before": before, "Rows After": len(result),
                      "Rows Removed": before - len(result)})
    return result.reset_index(drop=True), pd.DataFrame(audit)


def etl_pipeline_page():
    st.title("DATA PIPELINE & ETL ORCHESTRATOR")
    st.caption("Build repeatable CSV transformation pipelines with validation, step-level audit and downloadable outputs. No arbitrary Python, SQL or shell execution.")
    uploaded = st.file_uploader("Upload source CSV", type=["csv"], key="etl_source_csv")
    if uploaded is None:
        st.info("Upload a CSV to configure and run a pipeline.")
        st.code("timestamp,symbol,close,volume\n2026-01-02,BBCA.JK,9000,12500000\n2026-01-02,BBCA.JK,9000,12500000", language="csv")
        return
    try:
        source = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"CSV read failed: {exc}")
        return
    if source.empty:
        st.warning("Source CSV has no rows.")
        return
    st.subheader("Source profile")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(source):,}")
    b.metric("Columns", len(source.columns))
    c.metric("Missing cells", f"{int(source.isna().sum().sum()):,}")
    st.dataframe(source.head(20), use_container_width=True, hide_index=True)
    columns = source.columns.tolist()
    steps = []
    with st.expander("1 · Rename column", expanded=False):
        old = st.selectbox("Source column", columns, key="etl_rename_old")
        new = st.text_input("New column name", key="etl_rename_new")
        if st.checkbox("Add rename step", key="etl_add_rename") and new.strip():
            steps.append({"operation": "rename", "from": old, "to": new.strip()})
    with st.expander("2 · Type and text cleanup", expanded=True):
        numeric = st.multiselect("Convert to numeric", columns, key="etl_numeric_cols")
        trim = st.multiselect("Trim surrounding whitespace", columns, key="etl_trim_cols")
        if numeric:
            steps.extend({"operation": "cast_numeric", "column": col} for col in numeric)
        if trim:
            steps.append({"operation": "trim_text", "columns": trim})
    with st.expander("3 · Deduplicate and required fields", expanded=True):
        dedupe = st.checkbox("Remove duplicate records", value=True, key="etl_dedupe")
        dedupe_keys = st.multiselect("Duplicate key columns (empty = all columns)", columns, key="etl_dedupe_keys")
        required = st.multiselect("Drop rows missing required values", [], default=[], options=columns, key="etl_required")
        if dedupe:
            steps.append({"operation": "drop_duplicates", "subset": dedupe_keys or None})
        if required:
            steps.append({"operation": "drop_missing", "columns": required})
    with st.expander("4 · Numeric filter and sorting", expanded=False):
        filter_col = st.selectbox("Numeric filter column", ["— None —"] + columns, key="etl_filter_col")
        lower = st.text_input("Minimum (optional)", key="etl_filter_min")
        upper = st.text_input("Maximum (optional)", key="etl_filter_max")
        sort_col = st.selectbox("Sort column", ["— None —"] + columns, key="etl_sort_col")
        ascending = st.checkbox("Ascending sort", value=True, key="etl_sort_asc")
        if filter_col != "— None —" and (lower.strip() or upper.strip()):
            steps.append({"operation": "filter_numeric", "column": filter_col,
                          "min": float(lower) if lower.strip() else None,
                          "max": float(upper) if upper.strip() else None})
        if sort_col != "— None —":
            steps.append({"operation": "sort", "column": sort_col, "ascending": ascending})
    if st.button("RUN ETL PIPELINE", type="primary", use_container_width=True, key="etl_run"):
        try:
            output, audit = execute_pipeline(source, steps)
            st.session_state["etl_pipeline_output"] = output
            st.session_state["etl_pipeline_audit"] = audit
            st.success("Pipeline completed.")
        except Exception as exc:
            st.error(f"Pipeline stopped safely: {exc}")
    output = st.session_state.get("etl_pipeline_output")
    audit = st.session_state.get("etl_pipeline_audit")
    if isinstance(output, pd.DataFrame):
        st.subheader("Pipeline results")
        a, b, c = st.columns(3)
        a.metric("Output rows", f"{len(output):,}")
        b.metric("Rows removed", f"{max(0, len(source)-len(output)):,}")
        c.metric("Pipeline steps", len(audit) if isinstance(audit, pd.DataFrame) else 0)
        if isinstance(audit, pd.DataFrame) and not audit.empty:
            st.dataframe(audit, use_container_width=True, hide_index=True)
            st.download_button("EXPORT PIPELINE AUDIT", audit.to_csv(index=False).encode("utf-8"),
                               "ulil_etl_pipeline_audit.csv", "text/csv")
        st.dataframe(output.head(100), use_container_width=True, hide_index=True)
        st.download_button("EXPORT TRANSFORMED DATA", output.to_csv(index=False).encode("utf-8"),
                           "ulil_etl_output.csv", "text/csv")
    st.caption("Pipeline is session-scoped. Preserve the exported source, configuration and audit together for reproducibility; it does not write to the market warehouse or external systems.")
