from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import zipfile
import streamlit as st


def _safe_name(name: str) -> str:
    clean = name.replace("\\", "/").split("/")[-1].strip()
    if not clean or clean in {".", ".."}:
        raise ValueError("A valid file name is required.")
    return clean[:160]


def _archive(items: dict[str, bytes]) -> bytes:
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in items.items():
            archive.writestr(_safe_name(name), payload)
    return output.getvalue()


def file_manager_page() -> None:
    st.title("PROJECT FILE MANAGER")
    st.caption("Manage files uploaded to this active app session. This cloud workspace is temporary; download a ZIP backup before ending the session.")
    if "ulil_file_store" not in st.session_state:
        st.session_state["ulil_file_store"] = {}
    store: dict[str, bytes] = st.session_state["ulil_file_store"]
    with st.expander("Upload files", expanded=True):
        uploads = st.file_uploader("Choose files", accept_multiple_files=True, key="ulil_file_upload")
        if st.button("IMPORT SELECTED FILES") and uploads:
            for item in uploads:
                try:
                    store[_safe_name(item.name)] = item.getvalue()
                except ValueError as exc:
                    st.error(str(exc))
            st.session_state["ulil_file_store"] = store
            st.success(f"Workspace contains {len(store)} file(s).")
    if not store:
        st.info("No files in this session workspace yet.")
        return
    total = sum(len(v) for v in store.values())
    a, b, c = st.columns(3)
    with a: st.metric("FILES", len(store))
    with b: st.metric("TOTAL SIZE", f"{total/1024:,.1f} KB")
    with c: st.metric("WORKSPACE", "SESSION")
    st.dataframe([{"File": n, "Size (KB)": round(len(p)/1024, 2),
                   "Type": n.rsplit(".",1)[-1].upper() if "." in n else "FILE"}
                  for n,p in store.items()], use_container_width=True, hide_index=True)
    selected = st.selectbox("Select file", list(store))
    payload = store[selected]
    left, right = st.columns(2)
    with left:
        st.download_button("DOWNLOAD SELECTED FILE", payload, selected, use_container_width=True)
    with right:
        renamed = st.text_input("Rename selected file", value=selected, key="ulil_rename_file")
        if st.button("RENAME FILE"):
            try:
                new_name = _safe_name(renamed)
                if new_name != selected and new_name in store:
                    st.error("A file with that name already exists.")
                else:
                    store[new_name] = store.pop(selected)
                    st.session_state["ulil_file_store"] = store
                    st.success("File renamed.")
                    st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if selected.lower().endswith((".txt", ".md", ".json", ".csv", ".py", ".yaml", ".yml", ".log")):
        with st.expander("Text preview"):
            try:
                st.code(payload.decode("utf-8")[:20000], language="text")
            except UnicodeDecodeError:
                st.info("This file is not UTF-8 text.")
    if st.button("DELETE SELECTED FILE", type="secondary"):
        del store[selected]
        st.session_state["ulil_file_store"] = store
        st.success("File deleted from the active session.")
        st.rerun()
    st.download_button("BACK UP ENTIRE WORKSPACE (ZIP)", _archive(store),
                       "ulil_terminal_workspace.zip", "application/zip",
                       use_container_width=True)
    st.caption("Workspace session started/used at " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") +
               ". Files are isolated to this app session; no server filesystem or arbitrary path access is exposed.")
