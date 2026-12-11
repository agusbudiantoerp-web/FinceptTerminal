from __future__ import annotations

import math
from urllib.parse import urlparse

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


REQUIRED = ["Source", "Target", "Relationship"]


def _clean_edges(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [name for name in REQUIRED if name not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    out = frame.copy()
    for col in REQUIRED:
        out[col] = out[col].astype(str).str.strip()
    out = out[(out["Source"] != "") & (out["Target"] != "") & (out["Relationship"] != "")]
    if "Source URL" not in out:
        out["Source URL"] = ""
    out["Source URL"] = out["Source URL"].fillna("").astype(str)
    out = out[out["Source"] != out["Target"]].drop_duplicates(subset=REQUIRED + ["Source URL"])
    return out.reset_index(drop=True)


def _graph_positions(nodes: list[str]) -> dict[str, tuple[float, float]]:
    count = max(len(nodes), 1)
    return {node: (math.cos(2 * math.pi * i / count), math.sin(2 * math.pi * i / count))
            for i, node in enumerate(nodes)}


def relationship_map_page() -> None:
    st.title("ENTITY & RELATIONSHIP MAP")
    st.caption("Explore corporate, ownership, supply-chain and counterparty relationships from source-attributed data. No relationship is inferred or invented by this viewer.")
    if "relationship_edges" not in st.session_state:
        st.session_state.relationship_edges = pd.DataFrame(columns=REQUIRED + ["Source URL"])
    upload = st.file_uploader("Import relationship CSV", type=["csv"], key="relationship_csv")
    if upload is not None:
        try:
            imported = _clean_edges(pd.read_csv(upload))
            st.session_state.relationship_edges = pd.concat(
                [st.session_state.relationship_edges, imported], ignore_index=True
            ).drop_duplicates().reset_index(drop=True)
            st.success(f"Imported {len(imported)} attributed relationship records.")
        except Exception as exc:
            st.error(f"Import failed: {type(exc).__name__}: {exc}")

    with st.expander("Add a sourced relationship", expanded=True):
        with st.form("relationship_add_form"):
            a, b = st.columns(2)
            with a:
                source = st.text_input("Source entity")
                target = st.text_input("Target entity")
            with b:
                relationship = st.selectbox("Relationship type", [
                    "Owns", "Subsidiary of", "Supplies", "Customer of", "Partner of",
                    "Director of", "Invested in", "Regulated by", "Competes with", "Other"
                ])
                source_url = st.text_input("Evidence URL (optional)")
            submitted = st.form_submit_button("ADD RELATIONSHIP", type="primary")
        if submitted:
            if not source.strip() or not target.strip() or source.strip() == target.strip():
                st.error("Provide two different entity names.")
            else:
                row = pd.DataFrame([{"Source": source.strip(), "Target": target.strip(),
                                     "Relationship": relationship, "Source URL": source_url.strip()}])
                st.session_state.relationship_edges = pd.concat(
                    [st.session_state.relationship_edges, row], ignore_index=True
                ).drop_duplicates().reset_index(drop=True)
                st.success("Relationship added to this session's graph.")

    edges = _clean_edges(st.session_state.relationship_edges)
    template = pd.DataFrame(columns=REQUIRED + ["Source URL"])
    st.download_button("DOWNLOAD CSV TEMPLATE", template.to_csv(index=False).encode("utf-8"),
                       "relationship_map_template.csv", "text/csv")
    if edges.empty:
        st.info("Import a sourced CSV or add a relationship to build the entity graph.")
        return

    nodes = sorted(set(edges["Source"]).union(edges["Target"]))
    positions = _graph_positions(nodes)
    degree = {node: 0 for node in nodes}
    for _, edge in edges.iterrows():
        degree[edge["Source"]] += 1
        degree[edge["Target"]] += 1
    node_x = [positions[n][0] for n in nodes]
    node_y = [positions[n][1] for n in nodes]
    fig = go.Figure()
    for _, edge in edges.iterrows():
        x0, y0 = positions[edge["Source"]]
        x1, y1 = positions[edge["Target"]]
        fig.add_trace(go.Scatter(x=[x0, x1, None], y=[y0, y1, None], mode="lines",
                                 line=dict(width=1.5, color="#60758a"), hoverinfo="skip",
                                 showlegend=False))
        fig.add_annotation(x=(x0+x1)/2, y=(y0+y1)/2, text=edge["Relationship"],
                           showarrow=False, font=dict(size=9, color="#e7b66e"),
                           bgcolor="#111b26", borderpad=2)
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text", text=nodes, textposition="top center",
        marker=dict(size=[18 + min(degree[n], 8)*3 for n in nodes],
                    color=[degree[n] for n in nodes], colorscale="Viridis",
                    showscale=True, colorbar=dict(title="Links"), line=dict(width=1, color="#d6e0ea")),
        customdata=[[degree[n]] for n in nodes],
        hovertemplate="<b>%{text}</b><br>Connections: %{customdata[0]}<extra></extra>",
        showlegend=False
    ))
    fig.update_layout(template="plotly_dark", height=620, margin=dict(l=10,r=10,t=20,b=10),
                      paper_bgcolor="#080d13", plot_bgcolor="#080d13",
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
    st.plotly_chart(fig, use_container_width=True)
    a, b, c = st.columns(3)
    with a:
        st.metric("ENTITIES", len(nodes))
    with b:
        st.metric("RELATIONSHIPS", len(edges))
    with c:
        st.metric("ATTRIBUTED SOURCES", int(edges["Source URL"].astype(bool).sum()))
    selected = st.selectbox("Inspect entity", nodes)
    related = edges[(edges["Source"] == selected) | (edges["Target"] == selected)].copy()
    st.subheader(f"Connections · {selected}")
    st.dataframe(related, use_container_width=True, hide_index=True,
                 column_config={"Source URL": st.column_config.LinkColumn("Evidence")})
    st.download_button("EXPORT GRAPH CSV", edges.to_csv(index=False).encode("utf-8"),
                       "ulil_relationship_graph.csv", "text/csv")
    st.caption("Graph layout is a visual arrangement, not a geographic or ownership hierarchy. Validate each relationship against its cited filing, registry, company disclosure, or source document.")
