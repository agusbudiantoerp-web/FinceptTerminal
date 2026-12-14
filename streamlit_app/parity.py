from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
LOCAL_CATALOG_PATH = APP_DIR / "fincept_feature_catalog.json"
UPSTREAM_CATALOG_PATH = ROOT / "fincept-qt" / "resources" / "component_catalog.json"

# Human-readable web routes. These labels are intentionally separate from the
# catalogue names used to determine whether a capability has an implementation.
WEB_ROUTES = {
    "dashboard": "Advanced Market Monitor",
    "markets": "Advanced Market Monitor · Global Market Intelligence",
    "watchlist": "Advanced Market Monitor",
    "news": "News Aggregation",
    "crypto_center": "Crypto & Digital Assets",
    "crypto_trading": "Crypto Trading",
    "equity_trading": "Equity Trading",
    "algo_trading": "Algo Strategy Lab",
    "backtesting": "Backtesting · Native Fincept Backtesting",
    "trade_viz": "Trade Visualizer",
    "portfolio": "Portfolio Analytics · Portfolio Optimization Lab",
    "equity_research": "Equity Research",
    "screener": "Advanced Equity Screener",
    "calendars": "Event & Corporate Calendar",
    "derivatives": "Derivatives & Fixed Income · Derivatives Quant Suite",
    "fno": "Native Options & Volatility Analytics",
    "surface_analytics": "Native Options & Volatility Analytics · Native Gamma Exposure & OI",
    "ma_analytics": "Corporate Finance & M&A · Native M&A Deal Structuring",
    "alt_investments": "Native Alternative Investments · Private Markets PE VC",
    "quantlib": "Quantitative Finance Suite",
    "ai_quant_lab": "Native AI Quant Lab · Advanced Quant Research",
    "alpha_arena": "Alpha Arena",
    "agent_config": "AI Agents",
    "agent_workbench": "AI Agents",
    "mcp_servers": "MCP Servers",
    "ai_chat": "AI Research Desk",
    "economics": "Economic Dashboard",
    "dbnomics": "DBnomics Economic Data",
    "akshare": "AkShare China Data",
    "asia_markets": "Asia-Pacific Markets",
    "geopolitics": "Geopolitics & Maritime",
    "gov_data": "Government Open Data",
    "maritime": "Geopolitics & Maritime",
    "polymarket": "Prediction Markets",
    "relationship_map": "Relationship Map",
    "node_editor": "Visual Node Editor",
    "code_editor": "Code Editor",
    "excel": "Excel Workbench",
    "report_builder": "Research Report Builder",
    "data_sources": "Data Sources & Connectors · Native Data Connectors (204)",
    "data_mapping": "Data Mapping Studio",
    "file_manager": "File Manager",
    "notes": "Terminal Notes & Settings",
    "profile": "Profile",
    "settings": "Terminal Notes & Settings",
    "support": "Support",
    "docs": "Terminal Documentation",
    "about": "About ULIL Terminal",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_web_menu_modules() -> set[str]:
    """Read actual workspace labels from app.py without importing the Streamlit app."""
    import ast

    app_path = APP_DIR / "app.py"
    if not app_path.is_file():
        return set()
    tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == "modules" for target in targets):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                return set()
            return {str(item) for item in value} if isinstance(value, list) else set()
    return set()


def audit_route_integrity() -> pd.DataFrame:
    """Verify every mapped upstream route resolves to real workspace labels."""
    menu_modules = load_web_menu_modules()
    rows = []
    for component_id, target in WEB_ROUTES.items():
        targets = [part.strip() for part in target.split("·")]
        missing = [part for part in targets if part not in menu_modules]
        rows.append({
            "id": component_id,
            "route_target": target,
            "target_count": len(targets),
            "resolved_count": len(targets) - len(missing),
            "missing_targets": ", ".join(missing),
            "route_valid": bool(targets) and not missing,
        })
    return pd.DataFrame(rows)


def load_feature_catalog() -> pd.DataFrame:
    """Compare every upstream component with the local implementation register."""
    local_payload = _load_json(LOCAL_CATALOG_PATH)
    local = pd.DataFrame(local_payload.get("modules", []))
    route_audit = audit_route_integrity().set_index("id")
    local_by_name = {
        str(row.get("name", "")).casefold(): row
        for row in local.to_dict("records")
    }

    if UPSTREAM_CATALOG_PATH.is_file():
        upstream = _load_json(UPSTREAM_CATALOG_PATH)
        components = upstream.get("components", [])
    else:
        # Fallback for deployments that package only the Streamlit application.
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
        local_item = local_by_name.get(title.casefold())
        route = WEB_ROUTES.get(component_id, "Not mapped")
        has_mapping = route not in {"Not mapped", "Not yet mapped"}
        has_route = (
            has_mapping
            and component_id in route_audit.index
            and bool(route_audit.loc[component_id, "route_valid"])
        )
        registered = local_item is not None
        # A catalogue entry alone is not an implementation: both a local
        # implementation record and a reachable web route are required.
        local_status = str(local_item.get("status", "partial")) if registered else "missing"
        # The local feature register uses "implemented" for scoped ULIL work;
        # the upstream parity audit only accepts complete/partial/missing.
        # Do not equate a scoped implementation with full desktop parity.
        status = ("complete" if local_status == "complete" else "partial") if registered and has_route else "missing"
        if registered and has_route:
            mapping_note = "Ulil implementation registered and routed; verify workflow-level parity"
        elif registered:
            mapping_note = "Local module is registered but no web route is mapped"
        elif has_route:
            mapping_note = "Web route resolves to an actual workspace but no local implementation record exists"
        elif has_mapping:
            missing_targets = route_audit.loc[component_id, "missing_targets"] if component_id in route_audit.index else "route audit unavailable"
            mapping_note = f"Route mapping has unresolved workspace target(s): {missing_targets}"
        else:
            mapping_note = "No local implementation record or web route is mapped"
        rows.append({
            "id": component_id,
            "name": title,
            "category": component.get("category", "Other"),
            "expected_capability": component.get("description", ""),
            "ulil_menu": route,
            "ulil_status": status,
            "ulil_scope": local_item.get("scope", "") if registered and has_route else "",
            "mapping_note": mapping_note,
        })
    return pd.DataFrame(rows)


def feature_coverage_page() -> None:
    """Transparent parity tracker grounded in the actual upstream component list."""
    st.title("FINCEPT FEATURE PARITY")
    st.caption(
        "Reference inventory is loaded from fincept-qt/resources/component_catalog.json "
        "in this repository. A mapped Ulil route or registered module is not proof "
        "that the full upstream desktop workflow has been reproduced."
    )
    frame = load_feature_catalog()
    total = len(frame)
    counts = frame["ulil_status"].value_counts()
    complete = int(counts.get("complete", 0))
    partial = int(counts.get("partial", 0))
    missing = int(counts.get("missing", 0))
    mapped = complete + partial
    route_audit = audit_route_integrity()
    verified_routes = int(route_audit["route_valid"].sum()) if not route_audit.empty else 0
    mapped_pct = mapped / total * 100 if total else 0.0
    completion_pct = complete / total * 100 if total else 0.0
    a, b, c, d, e, f = st.columns(6)
    a.metric("UPSTREAM COMPONENTS", total)
    b.metric("REGISTERED + ROUTED", mapped)
    c.metric("ROUTES VERIFIED", f"{verified_routes}/{len(route_audit)}")
    d.metric("PARTIAL WORKFLOWS", partial)
    e.metric("NOT REGISTERED / ROUTED", missing)
    f.metric("MAPPING COVERAGE", f"{mapped_pct:.1f}%")
    with st.expander("Route integrity audit", expanded=False):
        st.dataframe(route_audit, use_container_width=True, hide_index=True)
    st.metric("CATALOGUE COMPLETION (NOT END-TO-END CERTIFICATION)", f"{completion_pct:.1f}%",
              help="Share of upstream components explicitly marked complete in the local parity register. A mapped route is not proof of full feature parity.")
    st.caption("Important distinction: mapping coverage measures menu/module registration only. Catalogue completion is a conservative status label, not an independently measured runtime score. Each workflow still requires end-to-end validation against the native Fincept desktop behavior.")
    category_summary = (
        frame.assign(mapped=frame["ulil_status"].isin(["complete", "partial"]))
        .groupby("category", dropna=False)
        .agg(upstream_components=("id", "count"), mapped_components=("mapped", "sum"))
        .reset_index()
    )
    category_summary["coverage_pct"] = (
        category_summary["mapped_components"] / category_summary["upstream_components"] * 100
    ).round(1)
    with st.expander("Coverage by category", expanded=False):
        st.dataframe(category_summary, use_container_width=True, hide_index=True)

    status_filter = st.multiselect(
        "Implementation status",
        ["complete", "partial", "missing"],
        default=["complete", "partial", "missing"],
        format_func=lambda value: {
            "complete": "Complete",
            "partial": "Partially implemented",
            "missing": "Not yet implemented",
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
            "ulil_scope": "Registered Ulil scope",
            "mapping_note": "Parity note",
        }).drop(columns=["id"]),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Upstream capability": st.column_config.TextColumn(width="large"),
            "Ulil menu / workspace": st.column_config.TextColumn(width="large"),
            "Registered Ulil scope": st.column_config.TextColumn(width="large"),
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
        st.caption("Additional Ulil modules beyond the upstream desktop component inventory.")
        st.dataframe(
            extras.rename(columns={
                "name": "Ulil extension",
                "category": "Category",
                "scope": "Registered scope",
                "status": "Status",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.warning(
        "Parity is not complete. The Streamlit web edition cannot reproduce the native Qt "
        "docking runtime through menu changes alone. Broker execution, wallet signing, full "
        "MCP runtime, persistent multi-user storage and provider-specific services require "
        "separate secure integrations."
    )
    st.caption(
        "Upstream reference: Fincept-Corporation/FinceptTerminal, "
        "fincept-qt/resources/component_catalog.json. AGPL-3.0-or-later attribution and obligations remain applicable."
    )


def documentation_page() -> None:
    """In-app guide to the web terminal's major workflows and data boundaries."""
    st.title("ULIL TERMINAL DOCUMENTATION")
    st.caption("Quick guide to the Streamlit web edition. Availability and data depth depend on each provider and module.")
    guides = {
        "Market data & charting": [
            "Use Unified Market Data Hub to retrieve multi-symbol OHLCV history, inspect per-symbol diagnostics, compare normalized performance and export correlation/risk tables.",
            "Use Advanced Charting, Market Breadth and Global Market Intelligence for price, technical and cross-market context.",
            "Yahoo Finance is a reference-data source; quotes can be delayed, incomplete or unavailable. It is not an exchange-grade consolidated feed."
        ],
        "Research & AI": [
            "Equity Research and AI Research Desk combine available provider facts, price history and financial statements. Inspect the source facts and dates before relying on generated analysis.",
            "AI Agents run selected analyst roles sequentially. Configure GROQ_API_KEY in Streamlit Secrets for the deployed app; do not commit credentials.",
            "AI output is a research aid, not verified facts or personalized investment advice."
        ],
        "Portfolio, quant & risk": [
            "Portfolio Analytics, Optimization, Backtesting, Factor Risk, Monte Carlo and Walk-Forward workspaces support scenario analysis using supplied or provider history.",
            "Check assumptions for frequency, fees, slippage, survivorship bias, corporate actions and missing data. Historical simulations do not predict future performance."
        ],
        "Trading & execution": [
            "Paper Trading, Algo Trading, Order Management, VWAP/TWAP/POV and Market Microstructure provide research or simulated workflows.",
            "A CSV order book is a snapshot, not a live venue feed. Simulated orders and fills are not routed to a broker or exchange unless an explicitly configured and verified integration says otherwise.",
            "Never paste broker passwords, private keys or API secrets into public files, prompts or CSV exports."
        ],
        "Institutional operations": [
            "Use NAV, fund accounting, cash/FX, custody, reconciliation, corporate actions, fixed income and derivatives workspaces for controlled analytical workflows.",
            "Validate imported positions, prices, FX rates, accrual conventions, calendars and accounting policies against authoritative records before operational use."
        ],
    }
    for heading, bullets in guides.items():
        with st.expander(heading, expanded=heading == "Market data & charting"):
            for bullet in bullets:
                st.markdown(f"- {bullet}")
    st.info("Navigation: choose a module group, then select a workspace. Use each module's CSV export for reproducible offline review where available.")


def about_page() -> None:
    """Product identity, attribution and operational disclaimer."""
    st.title("ABOUT ULIL FINANCIAL INTELLIGENCE TERMINAL")
    st.markdown("### Independent financial research and portfolio workflow platform")
    st.write("ULIL Terminal is an independently developed Streamlit web application that brings market monitoring, investment research, quantitative analytics, risk management, trading simulation and institutional portfolio operations into one workspace.")
    st.markdown("**Reference compatibility:** Fincept Terminal component inventory is used as a capability benchmark. ULIL is not the native Fincept desktop application and does not claim complete feature or runtime parity.")
    st.markdown("**Open-source notice:** Where upstream Fincept-derived material is adapted, preserve applicable AGPL-3.0-or-later attribution and license obligations. Review the repository license and notices before redistribution.")
    st.warning("Research and simulation only. Market data may be delayed or incomplete. No live order execution, custody, broker connectivity or investment outcome is guaranteed by the presence of a menu or simulator.")
    st.caption("ULIL Financial Intelligence Terminal · Streamlit web edition")


if __name__ == "__main__":
    # A small local check useful to CI and developers without starting Streamlit.
    catalog = load_feature_catalog()
    assert len(catalog) > 0
