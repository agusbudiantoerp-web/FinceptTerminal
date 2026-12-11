from __future__ import annotations

from io import BytesIO
import pandas as pd
import streamlit as st


def _read_workbook(payload: bytes, filename: str) -> dict[str, pd.DataFrame]:
    if filename.lower().endswith(".csv"):
        return {"CSV": pd.read_csv(BytesIO(payload))}
    book = pd.ExcelFile(BytesIO(payload), engine="openpyxl")
    return {name: pd.read_excel(BytesIO(payload), sheet_name=name, engine="openpyxl")
            for name in book.sheet_names}


def _export_workbook(sheets: dict[str, pd.DataFrame]) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            safe = str(name)[:31] or "Sheet1"
            frame.to_excel(writer, sheet_name=safe, index=False)
    return output.getvalue()


def excel_workbench_page() -> None:
    st.title("EXCEL & SPREADSHEET WORKBENCH")
    st.caption("Import XLSX/CSV, inspect worksheets, edit tabular data, build calculated columns and export a multi-sheet workbook.")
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
    sheet_names = list(sheets)
    selected = st.selectbox("Active worksheet", sheet_names)
    source = sheets[selected].copy()
    a, b, c = st.columns(3)
    with a: st.metric("ROWS", f"{len(source):,}")
    with b: st.metric("COLUMNS", len(source.columns))
    with c: st.metric("WORKSHEET", selected)
    st.subheader("Worksheet editor")
    edited = st.data_editor(source, num_rows="dynamic", use_container_width=True, key=f"excel_editor_{selected}")
    if st.button("SAVE EDITS TO WORKBOOK SESSION", type="primary"):
        sheets[selected] = edited
        st.session_state["ulil_excel_sheets"] = sheets
        st.success("Edits saved to the current session workbook.")
    with st.expander("Calculated column"):
        cols = list(edited.columns)
        if len(cols) >= 2:
            x, y, z = st.columns(3)
            with x: left = st.selectbox("Left numeric field", cols, key="excel_left")
            with y: operator = st.selectbox("Operation", ["Add", "Subtract", "Multiply", "Divide"], key="excel_op")
            with z: right = st.selectbox("Right numeric field", cols, key="excel_right")
            new_name = st.text_input("New field name", "Calculated", key="excel_new_name")
            if st.button("CREATE CALCULATED COLUMN"):
                l = pd.to_numeric(edited[left], errors="coerce")
                r = pd.to_numeric(edited[right], errors="coerce")
                if operator == "Add": result = l + r
                elif operator == "Subtract": result = l - r
                elif operator == "Multiply": result = l * r
                else: result = l / r.where(r != 0)
                edited[new_name.strip() or "Calculated"] = result
                sheets[selected] = edited
                st.session_state["ulil_excel_sheets"] = sheets
                st.success("Calculated column added.")
                st.rerun()
    st.subheader("Workbook export")
    st.download_button("DOWNLOAD EDITED XLSX", _export_workbook(sheets),
                       "ulil_terminal_workbook.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)
    st.download_button("DOWNLOAD ACTIVE SHEET CSV", edited.to_csv(index=False).encode("utf-8"),
                       f"{selected.lower().replace(' ', '_')}.csv", "text/csv")
    st.caption("This is a spreadsheet data workbench, not a full Microsoft Excel formula engine. Macros, VBA and external links are not executed.")
