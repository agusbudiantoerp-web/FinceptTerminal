from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
LOCAL_CATALOG_PATH = APP_DIR / "fincept_feature_catalog.json"
UPSTREAM_CATALOG_PATH = ROOT / "fincept-qt" / "resources" / "component_catalog.json"

# The aliases connect upstream Fincept component IDs to the closest Ulil web
# navigation/workspace. A mapped menu is evidence of a port attempt, not proof
# of complete behavioural parity.
ALIASES = {
    "markets": ["Advanced Market Monitor", "Global Market Intelligence"],
    "watchlist": ["Advanced Market Monitor"],
    "news": ["News Aggregation"],
    "crypto_center": ["Crypto & Digital Assets"],
    "crypto_trading": ["Crypto Trading"],
    "equity_trading": ["Equity Trading"],
    "algo_trading": ["Algo Strategy Lab"],
    "backtesting": ["Backtesting", "Native Fincept Backtesting"],
    "trade_viz": ["Trade Visualizer"],
    "portfolio": ["Portfolio Analytics", "Portfolio Optimization Lab"],
    "equity_research": ["Equity Research"],
    "screener": ["Advanced Equity Screener"],
    "calendars": ["Event & Corporate Calendar"],
    "derivatives": ["Derivatives & Fixed Income", "Derivatives Quant Suite"],
    "fno": ["Native Options & Volatility Analytics"],
    "surface_analytics": ["Native Options & Volatility Analytics", "Native Gamma Exposure & OI"],
    "ma_analytics": ["Corporate Finance & M&A", "Native M&A Deal Structuring"],
    "alt_investments": ["Native Alternative Investments", "Private Markets PE VC"],
    "quantlib": ["Quantitative Finance Suite"],
    "ai_quant_lab": ["Native AI Quant Lab", "Advanced Quant Research"],
    "alpha_arena": ["Alpha Arena"],
    "agent_config": ["AI Agents"],
    "agent_workbench": ["AI Agents"],
    "mcp_servers": ["MCP Servers"],
    "ai_chat": ["AI Research Desk"],
    "economics": ["Economic Dashboard"],
    "dbnomics": ["DBnomics Economic Data"],
    "akshare": ["AkShare China Data"],
    "asia_markets": ["Asia-Pacific Markets"],
    "geopolitics": ["Geopolitics & Maritime"],
    "gov_data": ["Government Open Data"],
    "maritime": ["Geopolitics & Maritime"],
    "polymarket": ["Prediction Markets"],
    "relationship_map": ["Relationship Map"],
    "node_editor": ["Visual Node Editor"],
    "code_editor": ["Code Editor"],
    "excel": ["Excel Workbench"],
    "report_builder": ["Research Report Builder"],
    "data_sources": ["Data Sources & Connectors", "Native Data Connectors (204)"],
    "data_mapping": ["Data Mapping Studio"],
    "file_manager": ["File Manager"],
    "notes": ["Terminal Notes & Settings"],
    "profile": ["Profile"],
    "settings": ["Terminal Notes & Settings"],
    "support": ["Support"],
    "docs": [],
    "about": [],
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_feature_catalog() -> pd.DataFrame:
    """Load the full upstream Fincept component list and map local coverage."""
    local_payload = _load_json(LOCAL_CATALOG_PATH)
    local = pd.DataFrame(local_payload.get("modules", []))
    if local.empty:
        local = pd.DataFrame(columns=["name", "category", "scope", "status"])
    local_by_name = {
        str(row.get("name", "")).casefold(): row
        for row in local.to_dict("records")
    }

    if UPSTREAM_CATALOG_PATH.is_file():
        upstream = _load_json(UPSTREAM_CATALOG_PATH)
        components = upstream.get("components", [])
    else:
        # Keep the page usable in deployments that package only streamlit_app.
        components = [
            {
                "id": str(row.get("name", "")).casefold().replace(" ", "_"),
                "title": row.get("name", ""),
                "category": row.get("category", "Other"),
                "description": row.get("scope", ""),
            }
            for row in local.to_dict("records")
        ]

    rows = []
    for component in components:
        component_id = str(component.get("id", ""))
        title = str(component.get("title") or component_id)
        aliases = ALIASES.get(component_id, [title])
        mapped = [local_by_name[name.casefold()] for name in aliases if name.casefold() in local_by_name]
        # A mapped menu can still be only partial; use the most conservative status.
        status = "missing"
        if mapped:
            statuses = {str(item.get("status", "partial")) for item in mapped}
            status = "complete" if statuses == {"complete"} else "partial"
        rows.append({
            "id": component_id,
            "name": title,
            "category": component.get("category", "Other"),
            "expected_capability": component.get("description", ""),
            "ulil_menu": ", ".join(aliases) if mapped else "Not mapped",
            "ulil_status": status,
            "mapping_note": "Menu mapped; validate workflow and data parity" if mapped else "No Ulil web implementation mapped",
        })
    return pd.DataFrame(rows)


def feature_coverage_page() -> None:
    """Transparent comparison against the actual upstream component catalogue."""
    st.title("FINCEPT FEATURE PARITY")
    st.caption(
        "Reference inventory is loaded from fincept-qt/resources/component_catalog.json "
        "inside this repository. A mapped Ulil menu does not mean the upstream desktop "
        "workflow has been fully reproduced."
    )
    frame = load_feature_catalog()
    total = len(frame)
    counts = frame["ulil_status"].value_counts()
    complete = int(counts.get("complete", 0))
    partial = int(counts.get("partial", 0))
    missing = int(counts.get("missing", 0))
    a, b, c, d = st.columns(4)
    a.metric("UPSTREAM COMPONENTS", total)
    b.metric("COMPLETE", complete)
    c.metric("PARTIAL", partial)
    d.metric("NOT MAPPED", missing)

    status_filter = st.multiselect(
        "Implementation status",
        ["complete", "partial", "missing"],
        default=["complete", "partial", "missing"],
        format_func=lambda value: {
            "complete": "Complete",
            "partial": "Partially implemented",
            "missing": "Not yet mapped",
        }[value],
        key="parity_status_filter",
    )
    categories = sorted(frame["category"].dropna().unique().tolist())
    category_filter = st.multiselect(
        "Module category", categories, default=categories, key="parity_category_filter"
    )
    filtered = frame[
        frame["ulil_status"].isin(status_filter)
        & frame["category"].isin(category_filter)
    ].copy()
    st.dataframe(
        filtered.rename(columns={
            "name": "Fincept module",
            "category": "Category",
            "expected_capability": "Upstream capability",
            "ulil_menu": "Ulil menu / workspace",
            "ulil_status": "Ulil status",
            "mapping_note": "Parity note",
        }).drop(columns=["id"]),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Upstream capability": st.column_config.TextColumn(width="large"),
            "Ulil menu / workspace": st.column_config.TextColumn(width="large"),
            "Parity note": st.column_config.TextColumn(width="large"),
        },
    )
    st.download_button(
        "EXPORT UPSTREAM PARITY REGISTER (CSV)",
        frame.to_csv(index=False).encode("utf-8"),
        "ulil_terminal_fincept_parity.csv",
        "text/csv",
    )

    local_payload = _load_json(LOCAL_CATALOG_PATH)
    local = pd.DataFrame(local_payload.get("modules", []))
    upstream_names = {str(row["name"]).casefold() for row in frame.to_dict("records")}
    extras = local[~local["name"].astype(str).str.casefold().isin(upstream_names)].copy()
    if not extras.empty:
        st.subheader("Ulil-specific extensions")
        st.caption("These modules extend the web edition and are not separate entries in the upstream desktop component catalogue.")
        st.dataframe(
            extras.rename(columns={"name": "Ulil extension", "category": "Category", "scope": "Implemented scope", "status": "Status"}),
            use_container_width=True,
            hide_index=True,
        )

    st.warning(
        "Parity is not complete. A web adaptation cannot reproduce the native Qt docking "
        "runtime by adding menus alone. Broker execution, wallet signing, full MCP runtime, "
        "and some provider-specific services require separate secure integrations."
    )
    st.caption(
        "Upstream reference: Fincept-Corporation/FinceptTerminal, "
        "fincept-qt/resources/component_catalog.json. AGPL-3.0-or-later notices and attribution remain applicable."
    )
