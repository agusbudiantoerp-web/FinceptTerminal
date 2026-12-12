from __future__ import annotations

from io import BytesIO
import re

import pandas as pd
import streamlit as st


_INVALID_SHEET_CHARS = re.compile(r"[\\[\\]:*?/\\\\]")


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
                  left_key: str, right_key: str, how: str = "inner") -> pd.DataFrame:
    if left_key not in left.columns or right_key not in right.columns:
        raise ValueError("Join keys must exist in both worksheets.")
    if how not in {"inner", "left", "right", "outer"}:
        raise ValueError("Unsupported join type.")
    return left.merge(right, how=how, left_on=left_key, right_on=right_key,
                      suffixes=("_left", "_right"), indicator=True)


def excel_workbench_page() -> None:
    st.title("EXCEL & SPREADSHEET WORKBENCH")
    st.caption("Multi-sheet XLSX/CSV editing, data profiling, calculated columns, pivot tables, worksheet joins and workbook export. All changes remain in the active Streamlit session.")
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

    with st.expander("Calculated column"):
        cols = list(edited.columns)
        if len(cols) >= 2:
            x, y, z = st.columns(3)
            with x: left = st.selectbox("Left numeric field", cols, key="excel_left")
            with y: operator = st.selectbox("Operation", ["Add", "Subtract", "Multiply", "Divide"], key="excel_op")
            with z: right = st.selectbox("Right numeric field", cols, key="excel_right")
            new_name = st.text_input("New field name", "Calculated", key="excel_new_name")
            if st.button("CREATE CALCULATED COLUMN"):
                if not new_name.strip():
                    st.error("Enter a calculated column name.")
                else:
                    l = pd.to_numeric(edited[left], errors="coerce")
                    r = pd.to_numeric(edited[right], errors="coerce")
                    if operator == "Add": result = l + r
                    elif operator == "Subtract": result = l - r
                    elif operator == "Multiply": result = l * r
                    else: result = l / r.where(r != 0)
                    edited[new_name.strip()] = result
                    sheets[selected] = edited
                    st.session_state["ulil_excel_sheets"] = sheets
                    st.success("Calculated column added.")
                    st.rerun()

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
                if st.button("RUN WORKSHEET JOIN", key="excel_run_join"):
                    try:
                        joined = _merge_sheets(sheets[left_sheet], sheets[right_sheet],
                                               left_key, right_key, join_type)
                        st.session_state["ulil_excel_join_result"] = joined
                    except Exception as exc:
                        st.error(f"Worksheet join failed: {type(exc).__name__}: {exc}")
                joined = st.session_state.get("ulil_excel_join_result")
                if joined is not None:
                    st.dataframe(joined, use_container_width=True, hide_index=True)
                    st.download_button("DOWNLOAD JOIN RESULT CSV",
                                       joined.to_csv(index=False).encode("utf-8"),
                                       "ulil_worksheet_join.csv", "text/csv")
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
    st.caption("This is a spreadsheet data workbench, not a full Microsoft Excel formula engine. Macros, VBA and external links are not executed or preserved. Session data is temporary until downloaded.")
