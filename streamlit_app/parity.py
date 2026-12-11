from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

_CATALOG_PATH = Path(__file__).with_name("fincept_feature_catalog.json")


def load_feature_catalog() -> pd.DataFrame:
    """Load the upstream Fincept module inventory and local implementation status."""
    payload = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    frame = pd.DataFrame(payload["modules"])
    return frame


def feature_coverage_page() -> None:
    """Transparent module-by-module parity tracker; statuses describe this Streamlit edition."""
    st.title("FINCEPT FEATURE PARITY")
    st.caption(
        "Reference inventory from the upstream Fincept component catalogue. "
        "This page tracks the Ulil Streamlit edition; a module is not considered complete "
        "just because a menu or placeholder exists."
    )
    frame = load_feature_catalog()
    total = len(frame)
    counts = frame["status"].value_counts()
    complete = int(counts.get("complete", 0))
    partial = int(counts.get("partial", 0))
    missing = int(counts.get("missing", 0))
    a, b, c, d = st.columns(4)
    a.metric("REFERENCE MODULES", total)
    b.metric("COMPLETE", complete)
    c.metric("PARTIAL", partial)
    d.metric("NOT PORTED", missing)

    status_filter = st.multiselect(
        "Implementation status",
        ["complete", "partial", "missing"],
        default=["complete", "partial", "missing"],
        format_func=lambda value: {
            "complete": "Complete",
            "partial": "Partially implemented",
            "missing": "Not yet ported",
        }[value],
    )
    categories = sorted(frame["category"].unique().tolist())
    category_filter = st.multiselect("Module category", categories, default=categories)
    filtered = frame[
        frame["status"].isin(status_filter) & frame["category"].isin(category_filter)
    ].copy()
    filtered["status"] = filtered["status"].map(
        {"complete": "Complete", "partial": "Partial", "missing": "Not yet ported"}
    )
    st.dataframe(
        filtered.rename(
            columns={
                "name": "Fincept module",
                "category": "Category",
                "scope": "Expected capability",
                "status": "Ulil Terminal status",
            }
        ),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Expected capability": st.column_config.TextColumn(width="large"),
            "Ulil Terminal status": st.column_config.TextColumn(width="medium"),
        },
    )
    st.download_button(
        "EXPORT PARITY REGISTER (CSV)",
        frame.to_csv(index=False).encode("utf-8"),
        "ulil_terminal_fincept_parity.csv",
        "text/csv",
    )
    st.warning(
        "A complete parity claim requires working data sources, calculations, workflows, "
        "persistence and tests—not only navigation. Broker execution, crypto wallet signing, "
        "MCP management and native desktop docking are intentionally not simulated here."
    )
    st.caption(
        "Upstream reference: Fincept-Corporation/FinceptTerminal, "
        "fincept-qt/resources/component_catalog.json. This is a tracking inventory, "
        "not a claim that every upstream module has been ported."
    )
