from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


OPERATIONS = {
    "Select columns": "Keep a selected set of columns.",
    "Filter rows": "Filter rows using a numeric or text comparison.",
    "Create calculated column": "Create a derived numeric column.",
    "Sort rows": "Sort by a selected field.",
    "Group and aggregate": "Aggregate a numeric field by category.",
    "Drop missing rows": "Remove rows missing selected fields.",
}


def _apply_step(frame: pd.DataFrame, step: dict) -> pd.DataFrame:
    op = step["operation"]
    out = frame.copy()
    if op == "Select columns":
        cols = [c for c in step.get("columns", []) if c in out.columns]
        if not cols:
            raise ValueError("Select columns requires at least one valid field.")
        return out[cols]
    if op == "Filter rows":
        col = step["column"]
        if col not in out:
            raise ValueError(f"Filter field not found: {col}")
        series = out[col]
        value = step.get("value", "")
        operator = step.get("operator", "equals")
        if operator in ("greater than", "less than", "greater or equal", "less or equal"):
            numeric = pd.to_numeric(series, errors="coerce")
            target = float(value)
            if not math.isfinite(target):
                raise ValueError("Numeric filter value must be finite.")
            mask = {
                "greater than": numeric > target,
                "less than": numeric < target,
                "greater or equal": numeric >= target,
                "less or equal": numeric <= target,
            }[operator]
        elif operator == "contains":
            mask = series.astype(str).str.contains(str(value), case=False, na=False, regex=False)
        elif operator == "not empty":
            mask = series.notna() & series.astype(str).str.strip().ne("")
        elif operator == "equals":
            mask = series.astype(str).eq(str(value))
        else:
            raise ValueError(f"Unsupported filter operator: {operator}")
        return out.loc[mask].copy()
    if op == "Create calculated column":
        left, right = step["left"], step["right"]
        new_column = str(step.get("new_column", "")).strip()
        if not new_column or len(new_column) > 128:
            raise ValueError("Calculated column name must contain 1-128 characters.")
        if left not in out or right not in out:
            raise ValueError("Calculated-column input field not found.")
        a = pd.to_numeric(out[left], errors="coerce")
        b = pd.to_numeric(out[right], errors="coerce")
        operator = step["operator"]
        if operator == "add":
            result = a + b
        elif operator == "subtract":
            result = a - b
        elif operator == "multiply":
            result = a * b
        elif operator == "divide":
            result = a / b.where(b != 0)
        else:
            raise ValueError(f"Unsupported calculated-column operator: {operator}")
        out[new_column] = result
        return out
    if op == "Sort rows":
        col = step["column"]
        if col not in out:
            raise ValueError(f"Sort field not found: {col}")
        ascending = step.get("ascending", True)
        if not isinstance(ascending, bool):
            raise ValueError("Sort ascending flag must be boolean.")
        return out.sort_values(col, ascending=ascending, na_position="last")
    if op == "Group and aggregate":
        group, value = step["group"], step["value_column"]
        if group not in out or value not in out:
            raise ValueError("Group or aggregation field not found.")
        aggregation = step.get("aggregation", "sum")
        if aggregation not in {"sum", "mean", "median", "min", "max", "count"}:
            raise ValueError(f"Unsupported aggregation: {aggregation}")
        out[value] = pd.to_numeric(out[value], errors="coerce")
        return out.groupby(group, dropna=False)[value].agg(aggregation).reset_index()
    if op == "Drop missing rows":
        cols = step.get("columns") or list(out.columns)
        return out.dropna(subset=[c for c in cols if c in out.columns])
    raise ValueError(f"Unsupported operation: {op}")


def validate_workflow_config(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError("Workflow configuration must be an object.")
    if config.get("format") != "ulil-workflow-v1":
        raise ValueError("Unsupported workflow configuration format.")
    name = str(config.get("name", "")).strip()
    steps = config.get("operations")
    if not name or len(name) > 120:
        raise ValueError("Workflow name must contain 1-120 characters.")
    if not isinstance(steps, list) or len(steps) > 50:
        raise ValueError("Workflow must contain between 0 and 50 processing nodes.")
    allowed = set(OPERATIONS)
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict) or step.get("operation") not in allowed:
            raise ValueError(f"Node {index} has an unsupported operation.")
        if len(json.dumps(step, ensure_ascii=False)) > 10000:
            raise ValueError(f"Node {index} configuration is too large.")
    return {"name": name, "operations": steps, "format": "ulil-workflow-v1"}


def execute_workflow(source: pd.DataFrame, steps: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    validate_workflow_config({"name": "Workflow", "operations": steps, "format": "ulil-workflow-v1"})
    frame = source.copy()
    log = [{"Node": "01 · CSV Source", "Rows": len(frame), "Columns": len(frame.columns), "Status": "OK"}]
    for index, step in enumerate(steps, start=2):
        frame = _apply_step(frame, step)
        log.append({"Node": f"{index:02d} · {step['operation']}", "Rows": len(frame),
                    "Columns": len(frame.columns), "Status": "OK"})
    return frame, log


def node_editor_page() -> None:
    st.title("VISUAL DATA WORKFLOW EDITOR")
    st.caption("Build a repeatable tabular-data pipeline. Nodes execute in order with validation and an inspectable run log; no arbitrary shell or code execution is enabled.")
    if "workflow_steps" not in st.session_state:
        st.session_state.workflow_steps = []
    if "workflow_output" not in st.session_state:
        st.session_state.workflow_output = None

    with st.expander("Workflow configuration", expanded=True):
        st.text_input("Workflow name", value="Ulil Research Pipeline", key="workflow_name")
        workflow_upload = st.file_uploader("Import saved workflow JSON", type=["json"], key="workflow_config_upload")
        if workflow_upload is not None:
            try:
                imported = validate_workflow_config(json.loads(workflow_upload.getvalue().decode("utf-8")))
                if st.button("LOAD VALIDATED WORKFLOW", key="load_imported_workflow"):
                    st.session_state["workflow_name"] = imported["name"]
                    st.session_state["workflow_steps"] = imported["operations"]
                    st.session_state["workflow_output"] = None
                    st.success("Workflow configuration loaded. Review each node before execution.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Workflow JSON rejected: {type(exc).__name__}: {exc}")
        uploaded = st.file_uploader("CSV source node", type=["csv"], key="workflow_source_csv")
        if uploaded is not None:
            try:
                source = pd.read_csv(uploaded)
                st.session_state.workflow_source = source
                st.success(f"Source loaded: {len(source):,} rows · {len(source.columns)} columns")
            except Exception as exc:
                st.error(f"CSV read failed: {type(exc).__name__}: {exc}")
        source = st.session_state.get("workflow_source")
        if source is not None:
            st.dataframe(source.head(20), use_container_width=True, hide_index=True)
        else:
            st.info("Upload a CSV file to activate the source node.")

    st.subheader("Add processing node")
    with st.form("workflow_add_node"):
        operation = st.selectbox("Node type", list(OPERATIONS))
        st.caption(OPERATIONS[operation])
        added = st.form_submit_button("ADD NODE", type="primary")
    if added:
        step = {"operation": operation}
        st.session_state.workflow_steps.append(step)
        st.session_state.workflow_output = None
        st.rerun()

    steps = st.session_state.workflow_steps
    if steps:
        st.subheader("Workflow graph")
        labels = ["CSV Source"] + [f"{i+2:02d} · {s['operation']}" for i, s in enumerate(steps)] + ["Output"]
        x = list(range(len(labels)))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=[0]*len(x), mode="lines+markers+text",
                                 text=labels, textposition="top center",
                                 marker=dict(size=18, color="#d99a43"),
                                 line=dict(width=3, color="#49657d"), hoverinfo="text"))
        fig.update_layout(template="plotly_dark", height=210, margin=dict(l=15,r=15,t=55,b=20),
                          showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False),
                          paper_bgcolor="#080d13", plot_bgcolor="#080d13")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    source = st.session_state.get("workflow_source")
    for index, step in enumerate(steps):
        with st.expander(f"NODE {index+2:02d} · {step['operation']}", expanded=True):
            if source is None:
                st.warning("Upload a CSV source before configuring this node.")
            else:
                cols = source.columns.tolist()
                op = step["operation"]
                if op == "Select columns":
                    step["columns"] = st.multiselect("Output columns", cols, default=step.get("columns", cols), key=f"wf_cols_{index}")
                elif op == "Filter rows":
                    a,b = st.columns(2)
                    with a:
                        step["column"] = st.selectbox("Field", cols, key=f"wf_filter_col_{index}")
                        step["operator"] = st.selectbox("Condition", ["equals","contains","not empty","greater than","less than","greater or equal","less or equal"], key=f"wf_filter_op_{index}")
                    with b:
                        step["value"] = st.text_input("Comparison value", value=str(step.get("value","")), key=f"wf_filter_value_{index}")
                elif op == "Create calculated column":
                    a,b,c = st.columns(3)
                    with a:
                        step["left"] = st.selectbox("Left field", cols, key=f"wf_left_{index}")
                    with b:
                        step["operator"] = st.selectbox("Operation", ["add","subtract","multiply","divide"], key=f"wf_math_{index}")
                    with c:
                        step["right"] = st.selectbox("Right field", cols, key=f"wf_right_{index}")
                    step["new_column"] = st.text_input("New column name", value=step.get("new_column","Calculated"), key=f"wf_new_{index}")
                elif op == "Sort rows":
                    step["column"] = st.selectbox("Sort field", cols, key=f"wf_sort_col_{index}")
                    step["ascending"] = st.checkbox("Ascending", value=step.get("ascending", True), key=f"wf_sort_asc_{index}")
                elif op == "Group and aggregate":
                    a,b,c = st.columns(3)
                    with a:
                        step["group"] = st.selectbox("Group by", cols, key=f"wf_group_{index}")
                    with b:
                        numeric_cols = source.select_dtypes(include="number").columns.tolist() or cols
                        step["value_column"] = st.selectbox("Numeric field", numeric_cols, key=f"wf_value_{index}")
                    with c:
                        step["aggregation"] = st.selectbox("Aggregation", ["sum","mean","median","min","max","count"], key=f"wf_agg_{index}")
                elif op == "Drop missing rows":
                    step["columns"] = st.multiselect("Required fields", cols, default=step.get("columns", cols), key=f"wf_drop_{index}")
            if st.button("REMOVE NODE", key=f"wf_remove_{index}"):
                st.session_state.workflow_steps.pop(index)
                st.session_state.workflow_output = None
                st.rerun()

    left, right = st.columns(2)
    with left:
        if st.button("RUN WORKFLOW", type="primary", use_container_width=True, disabled=source is None):
            try:
                output, log = execute_workflow(source, steps)
                st.session_state.workflow_output = output
                st.session_state.workflow_log = log
                st.success(f"Workflow completed: {len(output):,} rows · {len(output.columns)} columns")
            except Exception as exc:
                st.session_state.workflow_output = None
                st.error(f"Workflow stopped: {type(exc).__name__}: {exc}")
    with right:
        config = {"name": st.session_state.get("workflow_name","Ulil Research Pipeline"),
                  "operations": steps, "format": "ulil-workflow-v1"}
        st.download_button("EXPORT WORKFLOW JSON", json.dumps(config, indent=2).encode("utf-8"),
                           "ulil_workflow.json", "application/json", use_container_width=True)
    output = st.session_state.workflow_output
    if output is not None:
        st.subheader("Execution log")
        st.dataframe(pd.DataFrame(st.session_state.workflow_log), use_container_width=True, hide_index=True)
        st.subheader("Workflow output")
        st.dataframe(output, use_container_width=True, hide_index=True)
        st.download_button("EXPORT OUTPUT CSV", output.to_csv(index=False).encode("utf-8"),
                           "ulil_workflow_output.csv", "text/csv")
        if len(output.columns) >= 2 and len(output) > 0:
            numeric = output.select_dtypes(include="number").columns.tolist()
            if numeric:
                y = st.selectbox("Preview numeric output", numeric, key="wf_preview_y")
                st.plotly_chart(px.line(output, y=y, title=f"Workflow output · {y}"), use_container_width=True)
    st.caption("Run time: " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") +
               " · Session state is temporary; export the JSON configuration and output to retain them.")
