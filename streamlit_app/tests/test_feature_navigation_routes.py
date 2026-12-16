from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "streamlit_app" / "app.py"
MATRIX = ROOT / "streamlit_app" / "feature_acceptance_matrix.json"

# Each acceptance feature must be reachable from the Streamlit workspace selector
# and resolve to a callable page handler in app.py.
FEATURE_ROUTES = {
    "dashboard": [
        "Advanced Market Monitor",
        "market_page"
    ],
    "markets": [
        "Advanced Market Monitor",
        "market_page"
    ],
    "watchlist": [
        "Watchlist & Price Alert Center",
        "watchlist_page"
    ],
    "news": [
        "News & Market Intelligence",
        "news_intelligence_page"
    ],
    "crypto_center": [
        "Crypto & Digital Assets",
        "crypto_center_page"
    ],
    "crypto_trading": [
        "Crypto Trading",
        "crypto_trading_page"
    ],
    "equity_trading": [
        "Equity Trading",
        "equity_trading_page"
    ],
    "algo_trading": [
        "Algo Trading Engine & Paper Execution",
        "algo_trading_engine_page"
    ],
    "backtesting": [
        "Native Fincept Backtesting",
        "native_backtesting_page"
    ],
    "trade_viz": [
        "Trade Visualizer",
        "algo_paper_page"
    ],
    "portfolio": [
        "Portfolio Analytics",
        "portfolio_page"
    ],
    "equity_research": [
        "Equity Research",
        "equity_page"
    ],
    "screener": [
        "Advanced Equity Screener",
        "screener_page"
    ],
    "calendars": [
        "Event & Corporate Calendar",
        "calendars_page"
    ],
    "derivatives": [
        "Derivatives Quant Suite",
        "derivatives_quant_page"
    ],
    "fno": [
        "Options Strategy Builder",
        "options_strategy_builder_page"
    ],
    "surface_analytics": [
        "Native Options & Volatility Analytics",
        "native_options_analytics_page"
    ],
    "ma_analytics": [
        "Corporate Finance & M&A",
        "corporate_finance_page"
    ],
    "alt_investments": [
        "Native Alternative Investments",
        "native_alternative_investment_page"
    ],
    "quantlib": [
        "Quantitative Finance Suite",
        "quantlib_suite_page"
    ],
    "ai_quant_lab": [
        "Native AI Quant Lab",
        "native_quant_lab_page"
    ],
    "alpha_arena": [
        "Alpha Arena",
        "alpha_arena_page"
    ],
    "agent_config": [
        "AI Agents",
        "ai_agents_page"
    ],
    "agent_workbench": [
        "AI Agents",
        "ai_agents_page"
    ],
    "mcp_servers": [
        "MCP Servers",
        "mcp_servers_page"
    ],
    "ai_chat": [
        "AI Chat",
        "ai_chat_page"
    ],
    "economics": [
        "Global Macro Intelligence",
        "macro_intelligence_page"
    ],
    "dbnomics": [
        "DBnomics Economic Data",
        "dbnomics_page"
    ],
    "akshare": [
        "AkShare China Data",
        "akshare_data_page"
    ],
    "asia_markets": [
        "Asia-Pacific Markets",
        "asia_markets_page"
    ],
    "geopolitics": [
        "Geopolitics & Maritime",
        "geopolitics_analytics_page"
    ],
    "gov_data": [
        "Government Open Data",
        "government_data_page"
    ],
    "maritime": [
        "Geopolitics & Maritime",
        "geopolitics_analytics_page"
    ],
    "polymarket": [
        "Prediction Markets",
        "prediction_markets_page"
    ],
    "relationship_map": [
        "Relationship Map",
        "relationship_map_page"
    ],
    "node_editor": [
        "Visual Node Editor",
        "node_editor_page"
    ],
    "code_editor": [
        "Code Editor",
        "code_editor_page"
    ],
    "excel": [
        "Excel Workbench",
        "excel_workbench_page"
    ],
    "report_builder": [
        "Research Report Builder",
        "report_builder_page"
    ],
    "data_sources": [
        "Data Sources & Connectors",
        "data_sources_page"
    ],
    "data_mapping": [
        "Data Mapping Studio",
        "data_mapping_page"
    ],
    "file_manager": [
        "File Manager",
        "file_manager_page"
    ],
    "notes": [
        "Terminal Notes & Settings",
        "notes_settings_page"
    ],
    "profile": [
        "Profile",
        "profile_page"
    ],
    "settings": [
        "Terminal Notes & Settings",
        "notes_settings_page"
    ],
    "support": [
        "Support",
        "support_page"
    ],
    "docs": [
        "Terminal Documentation",
        "documentation_page"
    ],
    "about": [
        "About ULIL Terminal",
        "about_page"
    ]
}

def _application_routes():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    module_names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module_names.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            module_names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            module_names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)

    menu_labels = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "modules" for t in node.targets):
            if isinstance(node.value, ast.List):
                menu_labels.update(
                    item.value for item in node.value.elts
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                )

    routes = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        labels = []
        if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "page":
            if len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq) and isinstance(test.comparators[0], ast.Constant):
                labels = [test.comparators[0].value]
            elif len(test.ops) == 1 and isinstance(test.ops[0], ast.In) and isinstance(test.comparators[0], (ast.Tuple, ast.List)):
                labels = [x.value for x in test.comparators[0].elts if isinstance(x, ast.Constant)]
        if not labels:
            continue
        calls = [
            child.func.id for stmt in node.body for child in ast.walk(stmt)
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
        ]
        if calls:
            for label in labels:
                routes[label] = calls[0]
    return menu_labels, routes, module_names


class FeatureNavigationRouteAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.menu_labels, cls.routes, cls.callables = _application_routes()
        cls.matrix = json.loads(MATRIX.read_text(encoding="utf-8"))

    def test_matrix_contains_exactly_48_unique_features(self):
        features = self.matrix.get("features", [])
        self.assertEqual(len(features), 48)
        ids = [item.get("id") for item in features]
        self.assertEqual(len(set(ids)), 48)

    def test_every_feature_has_an_explicit_navigation_target(self):
        matrix_ids = {item["id"] for item in self.matrix["features"]}
        self.assertEqual(matrix_ids, set(FEATURE_ROUTES))

    def test_route_dashboard(self):
        label, expected_handler = FEATURE_ROUTES["dashboard"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_markets(self):
        label, expected_handler = FEATURE_ROUTES["markets"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_watchlist(self):
        label, expected_handler = FEATURE_ROUTES["watchlist"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_news(self):
        label, expected_handler = FEATURE_ROUTES["news"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_crypto_center(self):
        label, expected_handler = FEATURE_ROUTES["crypto_center"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_crypto_trading(self):
        label, expected_handler = FEATURE_ROUTES["crypto_trading"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_equity_trading(self):
        label, expected_handler = FEATURE_ROUTES["equity_trading"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_algo_trading(self):
        label, expected_handler = FEATURE_ROUTES["algo_trading"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_backtesting(self):
        label, expected_handler = FEATURE_ROUTES["backtesting"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_trade_viz(self):
        label, expected_handler = FEATURE_ROUTES["trade_viz"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_portfolio(self):
        label, expected_handler = FEATURE_ROUTES["portfolio"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_equity_research(self):
        label, expected_handler = FEATURE_ROUTES["equity_research"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_screener(self):
        label, expected_handler = FEATURE_ROUTES["screener"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_calendars(self):
        label, expected_handler = FEATURE_ROUTES["calendars"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_derivatives(self):
        label, expected_handler = FEATURE_ROUTES["derivatives"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_fno(self):
        label, expected_handler = FEATURE_ROUTES["fno"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_surface_analytics(self):
        label, expected_handler = FEATURE_ROUTES["surface_analytics"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_ma_analytics(self):
        label, expected_handler = FEATURE_ROUTES["ma_analytics"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_alt_investments(self):
        label, expected_handler = FEATURE_ROUTES["alt_investments"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_quantlib(self):
        label, expected_handler = FEATURE_ROUTES["quantlib"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_ai_quant_lab(self):
        label, expected_handler = FEATURE_ROUTES["ai_quant_lab"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_alpha_arena(self):
        label, expected_handler = FEATURE_ROUTES["alpha_arena"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_agent_config(self):
        label, expected_handler = FEATURE_ROUTES["agent_config"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_agent_workbench(self):
        label, expected_handler = FEATURE_ROUTES["agent_workbench"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_mcp_servers(self):
        label, expected_handler = FEATURE_ROUTES["mcp_servers"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_ai_chat(self):
        label, expected_handler = FEATURE_ROUTES["ai_chat"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_economics(self):
        label, expected_handler = FEATURE_ROUTES["economics"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_dbnomics(self):
        label, expected_handler = FEATURE_ROUTES["dbnomics"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_akshare(self):
        label, expected_handler = FEATURE_ROUTES["akshare"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_asia_markets(self):
        label, expected_handler = FEATURE_ROUTES["asia_markets"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_geopolitics(self):
        label, expected_handler = FEATURE_ROUTES["geopolitics"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_gov_data(self):
        label, expected_handler = FEATURE_ROUTES["gov_data"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_maritime(self):
        label, expected_handler = FEATURE_ROUTES["maritime"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_polymarket(self):
        label, expected_handler = FEATURE_ROUTES["polymarket"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_relationship_map(self):
        label, expected_handler = FEATURE_ROUTES["relationship_map"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_node_editor(self):
        label, expected_handler = FEATURE_ROUTES["node_editor"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_code_editor(self):
        label, expected_handler = FEATURE_ROUTES["code_editor"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_excel(self):
        label, expected_handler = FEATURE_ROUTES["excel"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_report_builder(self):
        label, expected_handler = FEATURE_ROUTES["report_builder"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_data_sources(self):
        label, expected_handler = FEATURE_ROUTES["data_sources"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_data_mapping(self):
        label, expected_handler = FEATURE_ROUTES["data_mapping"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_file_manager(self):
        label, expected_handler = FEATURE_ROUTES["file_manager"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_notes(self):
        label, expected_handler = FEATURE_ROUTES["notes"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_profile(self):
        label, expected_handler = FEATURE_ROUTES["profile"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_settings(self):
        label, expected_handler = FEATURE_ROUTES["settings"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_support(self):
        label, expected_handler = FEATURE_ROUTES["support"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_docs(self):
        label, expected_handler = FEATURE_ROUTES["docs"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

    def test_route_about(self):
        label, expected_handler = FEATURE_ROUTES["about"]
        self.assertIn(label, self.menu_labels, "Feature menu entry missing: " + label)
        self.assertEqual(self.routes.get(label), expected_handler, "Feature dispatch mismatch: " + label)
        self.assertIn(expected_handler, self.callables, "Page handler is not defined/imported: " + expected_handler)

