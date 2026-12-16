from __future__ import annotations

from io import BytesIO
import ast
import hashlib
import json
import operator
import re

import numpy as np

import pandas as pd
import streamlit as st


_INVALID_SHEET_CHARS = re.compile(r"[\[\]:*?/\\]")


def _safe_sheet_name(name: str, existing=()) -> str:
    value = str(name).strip()
    if not value or len(value) > 31 or _INVALID_SHEET_CHARS.search(value):
        raise ValueError("Worksheet name must be 1-31 characters and cannot contain []:*?/\\\\.")
    if value.startswith("'") or value.endswith("'"):
        raise ValueError("Worksheet names cannot begin or end with an apostrophe.")
    if any(str(item).casefold() == value.casefold() for item in existing):
        raise ValueError("A worksheet with that name already exists.")
    return value


def _read_workbook(payload: bytes, filename: str) -> dict[str, pd.DataFrame]:
    if filename.lower().endswith(".csv"):
        return {"CSV": pd.read_csv(BytesIO(payload))}
    book = pd.ExcelFile(BytesIO(payload), engine="openpyxl")
    return {name: pd.read_excel(BytesIO(payload), sheet_name=name, engine="openpyxl")
            for name in book.sheet_names}


def _export_workbook(sheets: dict[str, pd.DataFrame]) -> bytes:
    if not sheets:
        raise ValueError("At least one worksheet is required.")
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        used = []
        for name, frame in sheets.items():
            safe = _safe_sheet_name(name, used)
            used.append(safe)
            frame.to_excel(writer, sheet_name=safe, index=False)
    return output.getvalue()


def _profile_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(frame)
    for column in frame.columns:
        series = frame[column]
        missing = int(series.isna().sum())
        rows.append({
            "Column": str(column),
            "Data type": str(series.dtype),
            "Rows": total,
            "Missing": missing,
            "Missing %": (missing / total * 100) if total else 0.0,
            "Distinct": int(series.nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


_FORMULA_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_FORMULA_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FORMULA_FUNCTIONS = {
    "abs": np.abs, "sqrt": np.sqrt, "log": np.log, "log10": np.log10,
    "exp": np.exp, "round": np.round, "minimum": np.minimum,
    "maximum": np.maximum,
}


def _calculate_formula_column(frame: pd.DataFrame, expression: str,
                              new_column: str) -> pd.DataFrame:
    """Evaluate a restricted vector formula without eval/exec or arbitrary code."""
    expression = str(expression).strip()
    new_column = str(new_column).strip()
    if not expression or len(expression) > 500:
        raise ValueError("Formula must contain 1-500 characters.")
    if not new_column or len(new_column) > 128:
        raise ValueError("Calculated column name must contain 1-128 characters.")
    if new_column in frame.columns:
        raise ValueError(f"Calculated column already exists: {new_column}")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Formula syntax is invalid.") from exc

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if not np.isfinite(node.value):
                raise ValueError("Formula constants must be finite.")
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in frame.columns:
                raise ValueError(f"Unknown formula field: {node.id}")
            return pd.to_numeric(frame[node.id], errors="coerce")
        if isinstance(node, ast.BinOp) and type(node.op) in _FORMULA_BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow):
                exponent = float(right) if np.isscalar(right) else None
                if exponent is None or abs(exponent) > 8:
                    raise ValueError("Exponent must be a scalar between -8 and 8.")
            with np.errstate(all="ignore"):
                result = _FORMULA_BINARY[type(node.op)](left, right)
            if np.isscalar(result) and not np.isfinite(result):
                raise ValueError("Formula produced a non-finite result.")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in _FORMULA_UNARY:
            return _FORMULA_UNARY[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name not in _FORMULA_FUNCTIONS or node.keywords:
                raise ValueError(f"Unsupported formula function: {name}")
            args = [visit(arg) for arg in node.args]
            if not args or len(args) > 2:
                raise ValueError("Formula functions accept one or two arguments.")
            with np.errstate(all="ignore"):
                return _FORMULA_FUNCTIONS[name](*args)
        raise ValueError(f"Unsupported formula expression: {type(node).__name__}")

    referenced_columns = sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
                                 and node.id in frame.columns})
    with np.errstate(all="ignore"):
        result = visit(tree)
    if np.isscalar(result):
        result = pd.Series(result, index=frame.index)
    result = pd.Series(result, index=frame.index, name=new_column)
    finite = result.dropna().map(lambda value: bool(np.isfinite(value)))
    if not finite.all():
        raise ValueError("Formula produced infinite values; check division, logarithms or powers.")
    if referenced_columns:
        missing_inputs = frame[referenced_columns].isna().any(axis=1)
        invalid_math = result.isna() & ~missing_inputs
        if invalid_math.any():
            raise ValueError(f"Formula produced {int(invalid_math.sum())} invalid mathematical result(s); check square roots, logarithms or powers.")
    output = frame.copy()
    output[new_column] = result
    return output


def _build_pivot(frame: pd.DataFrame, index_columns: list[str],
                 value_columns: list[str], aggfunc: str,
                 column_field: str | None = None) -> pd.DataFrame:
    allowed = {"sum", "mean", "median", "min", "max", "count"}
    if aggfunc not in allowed:
        raise ValueError("Unsupported pivot aggregation.")
    if not index_columns or not value_columns:
        raise ValueError("Select at least one pivot index and value field.")
    required = index_columns + value_columns + ([column_field] if column_field else [])
    if any(column not in frame.columns for column in required):
        raise ValueError("A selected pivot field is no longer available.")
    result = pd.pivot_table(
        frame, index=index_columns, columns=column_field,
        values=value_columns, aggfunc=aggfunc, fill_value=0,
        dropna=False, observed=False,
    )
    return result.reset_index()


def _merge_sheets(left: pd.DataFrame, right: pd.DataFrame,
                  left_key: str, right_key: str, how: str = "inner",
                  validate: str | None = None) -> pd.DataFrame:
    if left_key not in left.columns or right_key not in right.columns:
        raise ValueError("Join keys must exist in both worksheets.")
    if how not in {"inner", "left", "right", "outer"}:
        raise ValueError("Unsupported join type.")
    if validate not in {None, "one_to_one", "one_to_many", "many_to_one", "many_to_many"}:
        raise ValueError("Unsupported join cardinality.")
    if left[left_key].isna().any() or right[right_key].isna().any():
        raise ValueError("Join keys contain missing values; resolve them before joining.")
    try:
        return left.merge(right, how=how, left_on=left_key, right_on=right_key,
                          suffixes=("_left", "_right"), indicator=True,
                          validate=validate)
    except pd.errors.MergeError as exc:
        raise ValueError(f"Join cardinality check failed ({validate}): {exc}") from exc


def _join_quality_summary(left: pd.DataFrame, right: pd.DataFrame,
                          left_key: str, right_key: str,
                          result: pd.DataFrame) -> dict[str, int]:
    """Summarize key uniqueness and unmatched rows without mutating inputs."""
    left_values = left[left_key]
    right_values = right[right_key]
    left_unique = set(left_values.dropna().tolist())
    right_unique = set(right_values.dropna().tolist())
    return {
        "left_rows": int(len(left)),
        "right_rows": int(len(right)),
        "left_duplicate_key_rows": int(left_values.duplicated(keep=False).sum()),
        "right_duplicate_key_rows": int(right_values.duplicated(keep=False).sum()),
        "left_unmatched_keys": int(len(left_unique - right_unique)),
        "right_unmatched_keys": int(len(right_unique - left_unique)),
        "matched_output_rows": int((result["_merge"] == "both").sum()),
        "left_only_output_rows": int((result["_merge"] == "left_only").sum()),
        "right_only_output_rows": int((result["_merge"] == "right_only").sum()),
        "output_rows": int(len(result)),
    }


def _worksheet_fingerprint(frame: pd.DataFrame) -> str:
    payload = frame.to_json(orient="split", date_format="iso", date_unit="ns", default_handler=str)
    schema = json.dumps({"columns": [str(c) for c in frame.columns],
                         "dtypes": [str(d) for d in frame.dtypes]}, sort_keys=True)
    return hashlib.sha256((schema + payload).encode("utf-8")).hexdigest()


def _validate_join_output(result: pd.DataFrame, expected_columns: list[str]) -> dict[str, int]:
    if not isinstance(result, pd.DataFrame) or "_merge" not in result.columns:
        raise ValueError("Join output is missing its reconciliation indicator.")
    missing_columns = [column for column in expected_columns if column not in result.columns]
    if missing_columns:
        raise ValueError("Join output is missing expected columns: " + ", ".join(missing_columns))
    counts = result["_merge"].value_counts()
    summary = {key: int(counts.get(key, 0)) for key in ("both", "left_only", "right_only")}
    if sum(summary.values()) != len(result):
        raise ValueError("Join reconciliation counts do not equal the output row count.")
    return summary


def excel_workbench_page() -> None:
    st.title("EXCEL & SPREADSHEET WORKBENCH")
    st.caption("Multi-sheet XLSX/CSV editing, data profiling, calculated columns, pivot tables, worksheet joins and workbook export. All changes remain in the active Streamlit session.")
    from core_workflow_handoff import (consume_dataset_handoff, publish_dataset_handoff,
                                       get_dataset_handoff_provenance)
    handoff = consume_dataset_handoff(st.session_state, "excel")
    handoff_provenance = get_dataset_handoff_provenance(st.session_state, "excel")
    source_options = ["Upload workbook / CSV"] + (["Use latest mapped dataset"] if handoff else [])
    source_mode = st.radio("Workbook input", source_options, horizontal=True, key="excel_input_source")
    active_handoff_provenance = handoff_provenance if source_mode == "Use latest mapped dataset" else {}
    upload = None
    if source_mode == "Use latest mapped dataset" and handoff:
        handoff_frame, handoff_label = handoff
        if st.button("LOAD LATEST MAPPED DATASET AS WORKSHEET", key="excel_load_mapping_handoff"):
            st.session_state["ulil_excel_sheets"] = {"Mapped Data": handoff_frame}
            st.session_state["ulil_excel_filename"] = handoff_label
            st.success(f"Loaded mapped dataset from {handoff_label}.")
            st.rerun()
        st.caption(f"Available handoff: {handoff_label} · {len(handoff_frame):,} rows.")
        if handoff_provenance:
            with st.expander("Upstream dataset lineage", expanded=False):
                st.json(handoff_provenance)
    else:
        upload = st.file_uploader("Import Excel workbook or CSV", type=["xlsx", "xlsm", "csv"], key="excel_upload")
        if upload is not None:
            try:
                loaded = _read_workbook(upload.getvalue(), upload.name)
                st.session_state["ulil_excel_sheets"] = loaded
                st.session_state["ulil_excel_filename"] = upload.name
                st.success(f"Loaded {len(loaded)} worksheet(s) from {upload.name}.")
            except Exception as exc:
                st.error(f"Workbook could not be opened: {type(exc).__name__}: {exc}")
    sheets = st.session_state.get("ulil_excel_sheets", {})
    if not sheets:
        st.info("Upload a workbook to start. The workbench operates on the uploaded copy in this Streamlit session.")
        return

    with st.expander("Worksheet management", expanded=False):
        with st.form("ulil_excel_add_sheet"):
            new_sheet = st.text_input("New worksheet name", "New Sheet")
            add_sheet = st.form_submit_button("ADD WORKSHEET")
        if add_sheet:
            try:
                clean = _safe_sheet_name(new_sheet, sheets.keys())
                sheets[clean] = pd.DataFrame()
                st.session_state["ulil_excel_sheets"] = sheets
                st.success(f"Worksheet {clean} added.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        rename_target = st.selectbox("Worksheet to rename", list(sheets), key="excel_rename_target")
        with st.form("ulil_excel_rename_sheet"):
            rename_value = st.text_input("New worksheet name", rename_target)
            rename_sheet = st.form_submit_button("RENAME WORKSHEET")
        if rename_sheet:
            try:
                clean = _safe_sheet_name(rename_value, [n for n in sheets if n != rename_target])
                rebuilt = {clean if n == rename_target else n: df for n, df in sheets.items()}
                st.session_state["ulil_excel_sheets"] = rebuilt
                st.success("Worksheet renamed.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if len(sheets) > 1:
            delete_target = st.selectbox("Worksheet to delete", list(sheets), key="excel_delete_target")
            if st.button("DELETE WORKSHEET", key="excel_delete_sheet"):
                del sheets[delete_target]
                st.session_state["ulil_excel_sheets"] = sheets
                st.success("Worksheet deleted from this session.")
                st.rerun()

    sheet_names = list(sheets)
    selected = st.selectbox("Active worksheet", sheet_names, key="excel_active_sheet")
    source = sheets[selected].copy()
    a, b, c = st.columns(3)
    with a: st.metric("ROWS", f"{len(source):,}")
    with b: st.metric("COLUMNS", len(source.columns))
    with c: st.metric("WORKSHEET", selected)
    st.subheader("Worksheet editor")
    edited = st.data_editor(source, num_rows="dynamic", use_container_width=True,
                             key=f"excel_editor_{selected}")
    if st.button("SAVE EDITS TO WORKBOOK SESSION", type="primary"):
        sheets[selected] = edited
        st.session_state["ulil_excel_sheets"] = sheets
        st.success("Edits saved to the current session workbook.")

    with st.expander("Data quality profile"):
        profile = _profile_frame(edited)
        st.dataframe(profile, use_container_width=True, hide_index=True)
        st.metric("DUPLICATE ROWS", int(edited.duplicated().sum()))
        if st.button("REMOVE EXACT DUPLICATE ROWS", key=f"excel_deduplicate_{selected}"):
            sheets[selected] = edited.drop_duplicates().reset_index(drop=True)
            st.session_state["ulil_excel_sheets"] = sheets
            st.success("Exact duplicate rows removed.")
            st.rerun()

    with st.expander("Calculated columns & formula engine"):
        cols = list(edited.columns)
        st.caption("Safe vector formulas: use column identifiers and +, -, *, /, //, %, **, parentheses, and abs/sqrt/log/log10/exp/round/minimum/maximum. No Python eval, imports or arbitrary code.")
        formula = st.text_input("Formula expression", "Close * Volume", key="excel_formula")
        new_name = st.text_input("New field name", "Calculated", key="excel_new_name")
        if st.button("CREATE FORMULA COLUMN", disabled=not cols):
            try:
                calculated = _calculate_formula_column(edited, formula, new_name)
                sheets[selected] = calculated
                st.session_state["ulil_excel_sheets"] = sheets
                st.success(f"Calculated column {new_name} added.")
                st.rerun()
            except Exception as exc:
                st.error(f"Formula could not be applied: {type(exc).__name__}: {exc}")
        if cols:
            st.caption("Available column identifiers: " + ", ".join(str(col) for col in cols if str(col).isidentifier()))

    with st.expander("Pivot table builder"):
        if len(edited.columns) >= 2 and not edited.empty:
            p1, p2 = st.columns(2)
            with p1:
                index_fields = st.multiselect("Pivot row fields", list(edited.columns),
                                              default=[edited.columns[0]], key="excel_pivot_index")
                value_fields = st.multiselect("Pivot value fields", list(edited.columns),
                                              default=[edited.columns[-1]], key="excel_pivot_values")
            with p2:
                column_field = st.selectbox("Optional pivot column field", ["(None)"] + list(edited.columns),
                                            key="excel_pivot_column")
                aggregation = st.selectbox("Aggregation", ["sum", "mean", "median", "min", "max", "count"],
                                           key="excel_pivot_agg")
            if st.button("BUILD PIVOT TABLE", key="excel_build_pivot"):
                try:
                    pivot = _build_pivot(edited, index_fields, value_fields, aggregation,
                                         None if column_field == "(None)" else column_field)
                    st.session_state["ulil_excel_pivot"] = pivot
                except Exception as exc:
                    st.error(f"Pivot could not be built: {type(exc).__name__}: {exc}")
            pivot = st.session_state.get("ulil_excel_pivot")
            if pivot is not None:
                st.dataframe(pivot, use_container_width=True, hide_index=True)
                st.download_button("DOWNLOAD PIVOT CSV", pivot.to_csv(index=False).encode("utf-8"),
                                   "ulil_pivot_table.csv", "text/csv")
        else:
            st.info("A pivot table requires at least two columns and one row.")

    with st.expander("Join two worksheets"):
        if len(sheets) >= 2:
            left_sheet = st.selectbox("Left worksheet", list(sheets), key="excel_join_left_sheet")
            right_options = [n for n in sheets if n != left_sheet]
            right_sheet = st.selectbox("Right worksheet", right_options, key="excel_join_right_sheet")
            left_cols, right_cols = list(sheets[left_sheet].columns), list(sheets[right_sheet].columns)
            if left_cols and right_cols:
                j1, j2, j3 = st.columns(3)
                with j1: left_key = st.selectbox("Left join key", left_cols, key="excel_join_left_key")
                with j2: right_key = st.selectbox("Right join key", right_cols, key="excel_join_right_key")
                with j3: join_type = st.selectbox("Join type", ["inner", "left", "right", "outer"], key="excel_join_type")
                cardinality = st.selectbox(
                    "Expected key cardinality",
                    ["many_to_many (allow)", "one_to_one", "one_to_many", "many_to_one"],
                    help="Choose the relationship expected between left and right keys. Strict modes reject duplicate-key relationships.",
                    key="excel_join_cardinality",
                )
                if st.button("RUN WORKSHEET JOIN", key="excel_run_join"):
                    try:
                        left_frame, right_frame = sheets[left_sheet], sheets[right_sheet]
                        joined = _merge_sheets(
                            left_frame, right_frame, left_key, right_key,
                            join_type, None if cardinality.startswith("many_to_many") else cardinality,
                        )
                        reconciliation = _validate_join_output(joined, list(joined.columns))
                        st.session_state["ulil_excel_join_result"] = joined.copy(deep=True)
                        st.session_state["ulil_excel_join_quality"] = _join_quality_summary(
                            left_frame, right_frame, left_key, right_key, joined
                        )
                        st.session_state["ulil_excel_join_reconciliation"] = reconciliation
                        st.session_state["ulil_excel_join_signature"] = (
                            _worksheet_fingerprint(left_frame), _worksheet_fingerprint(right_frame),
                            left_sheet, right_sheet, left_key, right_key, join_type, cardinality,
                        )
                    except Exception as exc:
                        st.error(f"Worksheet join failed: {type(exc).__name__}: {exc}")
                joined = st.session_state.get("ulil_excel_join_result")
                signature = st.session_state.get("ulil_excel_join_signature")
                current_signature = (
                    _worksheet_fingerprint(sheets[left_sheet]), _worksheet_fingerprint(sheets[right_sheet]),
                    left_sheet, right_sheet, left_key, right_key, join_type, cardinality,
                )
                if joined is not None and signature != current_signature:
                    st.warning("Join result is stale because a source worksheet or join setting changed. Run the join again before exporting or sending it to Report Builder.")
                    joined = None
                if joined is not None:
                    quality = st.session_state.get("ulil_excel_join_quality", {})
                    reconciliation = st.session_state.get("ulil_excel_join_reconciliation", {})
                    st.caption("Reconciliation check: {:,} classified rows of {:,} output rows.".format(sum(reconciliation.values()), len(joined)))
                    st.caption(
                        f"Join output: {quality.get('output_rows', len(joined)):,} rows · "
                        f"matched: {quality.get('matched_output_rows', 0):,} · "
                        f"left-only: {quality.get('left_only_output_rows', 0):,} · "
                        f"right-only: {quality.get('right_only_output_rows', 0):,}"
                    )
                    q1, q2, q3, q4 = st.columns(4)
                    q1.metric("LEFT DUPLICATE KEY ROWS", quality.get("left_duplicate_key_rows", 0))
                    q2.metric("RIGHT DUPLICATE KEY ROWS", quality.get("right_duplicate_key_rows", 0))
                    q3.metric("LEFT UNMATCHED KEYS", quality.get("left_unmatched_keys", 0))
                    q4.metric("RIGHT UNMATCHED KEYS", quality.get("right_unmatched_keys", 0))
                    st.dataframe(joined, use_container_width=True, hide_index=True)
                    st.download_button("DOWNLOAD JOIN RESULT CSV",
                                       joined.to_csv(index=False).encode("utf-8"),
                                       "ulil_worksheet_join.csv", "text/csv")
                    if st.button("SEND VALIDATED JOIN TO REPORT BUILDER", key="excel_send_join_report"):
                        try:
                            clean_join = joined.drop(columns=["_merge"]).copy(deep=True)
                            provenance = {
                                "workflow": "Excel Workbench · Validated Join",
                                "left_worksheet": left_sheet,
                                "right_worksheet": right_sheet,
                                "left_key": left_key,
                                "right_key": right_key,
                                "join_type": join_type,
                                "cardinality": cardinality,
                                "reconciliation": reconciliation,
                                "left_fingerprint": current_signature[0],
                                "right_fingerprint": current_signature[1],
                            }
                            publish_dataset_handoff(
                                st.session_state, clean_join,
                                "Excel Join · {} + {}".format(left_sheet, right_sheet),
                                ("report",), provenance,
                            )
                            st.success("Validated join result sent to Report Builder with source fingerprints and reconciliation evidence.")
                        except ValueError as exc:
                            st.error(str(exc))
            else:
                st.info("Both worksheets need at least one column.")
        else:
            st.info("Import or create at least two worksheets to join them.")

    st.subheader("Workbook export")
    st.download_button("DOWNLOAD EDITED XLSX", _export_workbook(sheets),
                       "ulil_terminal_workbook.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)
    st.download_button("DOWNLOAD ACTIVE SHEET CSV", edited.to_csv(index=False).encode("utf-8"),
                       f"{selected.lower().replace(' ', '_')}.csv", "text/csv")
    if not edited.empty and st.button("SEND ACTIVE WORKSHEET TO REPORT BUILDER", key="excel_send_report"):
        try:
            publish_dataset_handoff(st.session_state, edited, f"{st.session_state.get('ulil_excel_filename', 'Workbook')} · {selected}", ("report",),
                                    {"workflow": "Excel Workbench", "upstream": active_handoff_provenance,
                                     "upstream_dataset_sha256": active_handoff_provenance.get("dataset_sha256", "")})
            st.success("Active worksheet sent to Report Builder.")
        except ValueError as exc:
            st.error(str(exc))
    st.caption("This is a spreadsheet data workbench, not a full Microsoft Excel formula engine. Macros, VBA and external links are not executed or preserved. Session data is temporary until downloaded.")
