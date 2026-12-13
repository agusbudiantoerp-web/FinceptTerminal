from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "fincept-qt" / "scripts"
CATALOG_PATH = ROOT / "fincept-qt" / "resources" / "data_connectors.json"


@st.cache_data(show_spinner=False)
def load_native_connector_catalog():
    with CATALOG_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload


def _param_widget(param, key):
    name = str(param.get("name", "argument"))
    kind = param.get("kind", "string")
    default = param.get("default")
    required = bool(param.get("required"))
    label = name.replace("_", " ").title() + (" *" if required else "")
    if kind == "enum":
        choices = param.get("choices") or []
        options = list(choices)
        if not required:
            options = [""] + options
        index = options.index(default) if default in options else 0
        return st.selectbox(label, options, index=index, key=key)
    if kind == "bool":
        return st.checkbox(label, value=str(default).lower() == "true", key=key)
    if kind == "int":
        try:
            value = int(default) if default is not None and default != "" else 0
        except Exception:
            value = 0
        return st.number_input(label, value=value, step=1, key=key)
    if kind == "float":
        try:
            value = float(default) if default is not None and default != "" else 0.0
        except Exception:
            value = 0.0
        return st.number_input(label, value=value, step=0.1, key=key)
    if kind == "date":
        value = str(default) if default else ""
        return st.text_input(label + " (YYYY-MM-DD)", value=value, key=key)
    value = str(default) if default is not None else ""
    help_text = param.get("help")
    return st.text_input(label, value=value, help=help_text, key=key)


def native_data_connectors_page():
    st.title("NATIVE DATA CONNECTORS CATALOG")
    st.caption("Interactive runner for the connector scripts already included in the Fincept source tree. Availability depends on each connector's dependencies, API access, rate limits and credentials.")
    try:
        catalog = load_native_connector_catalog()
    except Exception as exc:
        st.error(f"Native connector catalog could not be loaded: {exc}")
        return
    connectors = catalog.get("connectors", [])
    categories = catalog.get("categories", [])
    if not connectors:
        st.warning("No connector definitions were found.")
        return
    c1, c2 = st.columns([1, 2])
    with c1:
        category = st.selectbox("Connector category", ["All categories"] + categories, key="native_connector_category")
    with c2:
        search = st.text_input("Search connectors", "", key="native_connector_search").strip().lower()
    filtered = [
        item for item in connectors
        if (category == "All categories" or item.get("category") == category)
        and (not search or search in str(item.get("title", "")).lower() or search in str(item.get("name", "")).lower() or search in str(item.get("desc", "")).lower())
    ]
    st.metric("AVAILABLE CONNECTOR DEFINITIONS", len(filtered), f"{len(connectors)} in native catalog")
    if not filtered:
        st.info("No connectors match the selected filters.")
        return
    labels = {f"{item.get('title', item.get('name'))} · {item.get('region', 'Global')}": item for item in filtered}
    selected_label = st.selectbox("Select data connector", list(labels), key="native_connector_selected")
    connector = labels[selected_label]
    st.write(connector.get("desc", ""))
    st.caption(f"Category: {connector.get('category', '—')} · Script: {connector.get('script', '—')} · API key required: {'Yes' if connector.get('key_required') else 'No'}")
    commands = connector.get("commands", [])
    if not commands:
        st.warning("This connector has no published command definitions.")
        return
    command_names = [x.get("name", "") for x in commands]
    default_command = connector.get("default_command")
    command_index = command_names.index(default_command) if default_command in command_names else 0
    command_name = st.selectbox("Connector operation", command_names, index=command_index, key="native_connector_command")
    command = next(x for x in commands if x.get("name") == command_name)
    params = command.get("params")
    if params is None:
        st.warning("This operation has no machine-readable argument schema. It is not exposed in the safe catalog runner.")
        return
    st.subheader("Operation parameters")
    if not params:
        st.caption("This operation requires no parameters.")
    values = []
    with st.form("native_connector_run_form"):
        for index, param in enumerate(params):
            value = _param_widget(param, f"native_arg_{connector.get('name')}_{command_name}_{index}")
            values.append((param, value))
        run = st.form_submit_button("RUN CONNECTOR", type="primary", use_container_width=True)
    if run:
        script_name = str(connector.get("script", ""))
        script_path = (SCRIPTS_DIR / script_name).resolve()
        if script_path.parent != SCRIPTS_DIR.resolve() or not script_name.endswith(".py") or not script_path.is_file():
            st.error("Connector script path is not present in the approved native scripts directory.")
            return
        positional = []
        positional_params = []
        named = []
        last_positional_value = -1
        for i, (param, value) in enumerate(values):
            name = str(param.get("name", "arg"))
            kind = param.get("kind", "string")
            is_named = bool(param.get("named"))
            if kind == "bool":
                encoded = bool(value)
            else:
                encoded = str(value).strip()
            if param.get("required") and (encoded == "" or encoded is None):
                st.error(f"Required parameter is missing: {name}")
                return
            if is_named:
                if encoded == "" or encoded is None or (kind == "bool" and not encoded):
                    continue
                if kind == "bool":
                    named.append(f"--{name}")
                else:
                    named.append(f"--{name}={encoded}")
            else:
                positional_params.append(param)
                if encoded == "" or encoded is None:
                    positional.append(None)
                else:
                    positional.append(str(encoded).lower() if kind == "bool" else str(encoded))
                    last_positional_value = len(positional) - 1
        if last_positional_value >= 0:
            for index in range(last_positional_value + 1):
                if positional[index] is None:
                    param = positional_params[index]
                    default_value = param.get("default")
                    if default_value is None or default_value == "":
                        st.error(f"Parameter {param.get('name')} must be supplied because a later positional argument is set.")
                        return
                    positional[index] = str(default_value)
            positional = positional[:last_positional_value + 1]
        args = [sys.executable, str(script_path), command_name] + [x for x in positional if x is not None] + named
        env = os.environ.copy()
        for env_key in connector.get("env_keys", []) or []:
            try:
                secret_value = st.secrets.get(env_key)
                if secret_value:
                    env[env_key] = str(secret_value)
            except Exception:
                pass
        with st.spinner(f"Running {connector.get('title')} · {command_name} …"):
            try:
                result = subprocess.run(
                    args,
                    cwd=str(SCRIPTS_DIR),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                st.error("Connector timed out after 120 seconds.")
                return
            except Exception as exc:
                st.error(f"Could not start connector: {type(exc).__name__}: {exc}")
                return
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        if result.returncode != 0:
            st.error(f"Connector exited with code {result.returncode}.")
            if stderr:
                st.code(stderr[-8000:])
            if stdout:
                st.code(stdout[-8000:])
            return
        if not stdout:
            st.warning("Connector completed but returned no JSON output.")
            if stderr:
                st.code(stderr[-4000:])
            return
        try:
            payload = json.loads(stdout)
        except Exception:
            st.error("Connector output was not valid JSON. Raw output is shown for diagnosis.")
            st.code(stdout[:20000])
            if stderr:
                st.caption("Connector diagnostics")
                st.code(stderr[-4000:])
            return
        if isinstance(payload, dict) and payload.get("error"):
            st.error(str(payload["error"]))
            return
        st.success("Connector completed.")
        if isinstance(payload, list) and payload and all(isinstance(x, dict) for x in payload):
            frame = pd.DataFrame(payload)
            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button("EXPORT CONNECTOR RESULT CSV", frame.to_csv(index=False).encode(), "native_connector_result.csv", "text/csv")
            if st.button("SEND RESULT TO DATA MAPPING", key="send_connector_result_to_mapping"):
                st.session_state["mapping_handoff_frame"] = frame.copy()
                st.session_state["mapping_handoff_label"] = f"{connector.get('title', connector.get('name'))} · {command_name}"
                st.success("Connector result is ready in Data Mapping Studio. Open the Data Mapping menu and select the connector result input.")
        elif isinstance(payload, dict):
            rows = payload.get("data") or payload.get("results") or payload.get("rows")
            if isinstance(rows, list) and rows and all(isinstance(x, dict) for x in rows):
                frame = pd.DataFrame(rows)
                st.dataframe(frame, use_container_width=True, hide_index=True)
                st.download_button("EXPORT CONNECTOR RESULT CSV", frame.to_csv(index=False).encode(), "native_connector_result.csv", "text/csv")
            if st.button("SEND RESULT TO DATA MAPPING", key="send_connector_result_to_mapping"):
                st.session_state["mapping_handoff_frame"] = frame.copy()
                st.session_state["mapping_handoff_label"] = f"{connector.get('title', connector.get('name'))} · {command_name}"
                st.success("Connector result is ready in Data Mapping Studio. Open the Data Mapping menu and select the connector result input.")
            else:
                st.json(payload)
        else:
            st.write(payload)
        if stderr:
            with st.expander("Connector diagnostics"):
                st.code(stderr[-8000:])
    st.warning("This web runner invokes only catalog-listed data connector scripts. It does not enable broker order execution, wallet operations, trading daemons, or arbitrary shell commands. Some native connectors may fail on Streamlit Cloud if their optional Python packages or credentials are not installed.")
