from __future__ import annotations

import sqlite3
import time
from io import BytesIO

import pandas as pd
import streamlit as st


_DENIED = {
    sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_INDEX, sqlite3.SQLITE_CREATE_TEMP_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_TRIGGER, sqlite3.SQLITE_CREATE_TEMP_VIEW,
    sqlite3.SQLITE_CREATE_TRIGGER, sqlite3.SQLITE_CREATE_VIEW,
    sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_INDEX, sqlite3.SQLITE_DROP_TEMP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_TRIGGER, sqlite3.SQLITE_DROP_TEMP_VIEW,
    sqlite3.SQLITE_DROP_TRIGGER, sqlite3.SQLITE_DROP_VIEW,
    sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION,
}


def _run_readonly_query(tables: dict[str, pd.DataFrame], query: str, timeout_seconds: float = 2.0) -> pd.DataFrame:
    statement = query.strip()
    if not statement:
        raise ValueError("SQL query is empty.")
    if ";" in statement.rstrip(";"):
        raise ValueError("Only one SQL statement is allowed.")
    if not statement.rstrip().endswith(";") and ";" in statement:
        raise ValueError("Multiple SQL statements are not allowed.")
    first = statement.lstrip().split(None, 1)[0].lower()
    if first not in {"select", "with"}:
        raise ValueError("Only SELECT and WITH queries are permitted.")
    connection = sqlite3.connect(":memory:")
    try:
        for name, frame in tables.items():
            safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
            if not safe or safe[0].isdigit():
                safe = "t_" + safe
            frame.to_sql(safe, connection, index=False, if_exists="replace")
        connection.set_authorizer(
            lambda action, arg1, arg2, db, trigger:
                sqlite3.SQLITE_DENY if action in _DENIED else sqlite3.SQLITE_OK
        )
        deadline = time.monotonic() + timeout_seconds
        connection.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0, 1000
        )
        result = pd.read_sql_query(statement.rstrip(";"), connection)
        return result
    finally:
        connection.close()


def code_editor_page() -> None:
    st.title("SQL CODE EDITOR · RESEARCH SANDBOX")
    st.caption("Write SQL against uploaded CSV tables. Execution is limited to one read-only SELECT/CTE statement in an in-memory SQLite sandbox; Python, shell, filesystem access and data modification are disabled.")
    uploads = st.file_uploader("Load CSV datasets as query tables", type=["csv"], accept_multiple_files=True)
    tables = {}
    if uploads:
        for file in uploads:
            table = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in file.name.rsplit(".",1)[0])
            if table and table[0].isdigit():
                table = "t_" + table
            try:
                tables[table] = pd.read_csv(BytesIO(file.getvalue()))
            except Exception as exc:
                st.error(f"{file.name}: {type(exc).__name__}: {exc}")
    if tables:
        st.subheader("Available tables")
        st.dataframe([{"Table": name, "Rows": len(frame), "Columns": ", ".join(frame.columns.astype(str))}
                      for name, frame in tables.items()], use_container_width=True, hide_index=True)
    starter = "SELECT *\nFROM prices\nLIMIT 100;"
    query = st.text_area("SQL editor", value=starter, height=220, key="ulil_sql_editor")
    if st.button("EXECUTE READ-ONLY QUERY", type="primary", disabled=not tables):
        try:
            result = _run_readonly_query(tables, query)
            st.session_state["ulil_sql_result"] = result
            st.success(f"Query completed · {len(result):,} row(s) returned.")
        except Exception as exc:
            st.session_state.pop("ulil_sql_result", None)
            st.error(f"Query rejected or failed: {type(exc).__name__}: {exc}")
    result = st.session_state.get("ulil_sql_result")
    if result is not None:
        st.subheader("Query result")
        st.dataframe(result, use_container_width=True, hide_index=True)
        st.download_button("EXPORT RESULT CSV", result.to_csv(index=False).encode("utf-8"),
                           "ulil_sql_result.csv", "text/csv")
    st.caption("The database is recreated in memory for each query. Uploaded data and query results are not persistent after the app session ends.")
