from __future__ import annotations

import ast
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
APP_PATH = APP_DIR / "app.py"
PARITY_PATH = APP_DIR / "parity.py"


def _literal_assignment(tree: ast.AST, name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                return ast.literal_eval(node.value)
    raise AssertionError(f"Missing literal assignment: {name}")


def _route_contract():
    parity_tree = ast.parse(PARITY_PATH.read_text(encoding="utf-8"))
    routes = _literal_assignment(parity_tree, "WEB_ROUTES")
    app_tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
    menu = _literal_assignment(app_tree, "modules")
    main = next(
        node for node in app_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "main"
    )

    dispatch = {}
    for node in ast.walk(main):
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            continue
        test = node.test
        if not isinstance(test.left, ast.Name) or test.left.id != "page":
            continue
        labels = set()
        for comparator in test.comparators:
            values = comparator.elts if isinstance(comparator, (ast.Tuple, ast.List, ast.Set)) else [comparator]
            labels.update(
                item.value for item in values
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            )
        handler = None
        for child in ast.walk(ast.Module(body=node.body, type_ignores=[])):
            if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Name):
                continue
            if child.func.id in {"error", "warning", "info", "write", "markdown", "caption"}:
                continue
            handler = child.func.id
            break
        for label in labels:
            dispatch[label] = handler

    imports = {}
    local_functions = {
        node.name: node for node in app_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for node in app_tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                imports[alias.asname or alias.name] = (node.module, alias.name)
    return routes, set(menu), dispatch, imports, local_functions


def _resolve_handler(handler, imports, local_functions):
    if handler in local_functions:
        return APP_PATH, local_functions[handler]
    if handler not in imports:
        raise AssertionError(f"Dispatcher handler {handler!r} is not a local function or imported symbol.")
    module, symbol = imports[handler]
    module_path = APP_DIR.joinpath(*module.split(".")).with_suffix(".py")
    if not module_path.is_file():
        raise AssertionError(f"Handler module does not exist: {module_path.relative_to(ROOT)}")
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    definition = next(
        (node for node in tree.body
         if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol),
        None,
    )
    if definition is None:
        raise AssertionError(f"{symbol} is not defined in {module_path.relative_to(ROOT)}")
    return module_path, definition


class FeatureAcceptance48Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.routes, cls.menu, cls.dispatch, cls.imports, cls.local_functions = _route_contract()

    def test_acceptance_contract_exists_for_exactly_48_upstream_features(self):
        self.assertEqual(len(self.routes), 48)
        self.assertEqual(len(set(self.routes)), 48)
        self.assertTrue(all(isinstance(key, str) and key for key in self.routes))
        self.assertTrue(all(isinstance(value, str) and value.strip() for value in self.routes.values()))

    def test_each_feature_has_resolved_workspace_and_callable_implementation(self):
        failures = []
        for feature_id, route in self.routes.items():
            with self.subTest(feature_id=feature_id, route=route):
                labels = [part.strip() for part in route.split("·")]
                self.assertTrue(labels, f"{feature_id}: empty workspace route")
                for label in labels:
                    self.assertIn(label, self.menu, f"{feature_id}: workspace {label!r} is absent from app menu")
                    handler = self.dispatch.get(label)
                    self.assertIsNotNone(handler, f"{feature_id}: workspace {label!r} has no explicit page dispatcher")
                    path, definition = _resolve_handler(handler, self.imports, self.local_functions)
                    self.assertTrue(
                        definition.body,
                        f"{feature_id}: handler {handler!r} in {path.name} has no implementation body",
                    )
                    executable = [
                        node for node in definition.body
                        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                                and isinstance(node.value.value, str))
                    ]
                    self.assertTrue(executable, f"{feature_id}: handler {handler!r} is only a docstring")

    def test_every_feature_has_an_individual_acceptance_subtest_identity(self):
        # This test deliberately checks stable IDs rather than counting menu labels:
        # aliases such as watchlist/dashboard and agent_config/agent_workbench remain
        # distinct upstream capabilities and must each retain an acceptance identity.
        self.assertEqual(
            set(self.routes),
            {
                "dashboard", "markets", "watchlist", "news", "crypto_center",
                "crypto_trading", "equity_trading", "algo_trading", "backtesting",
                "trade_viz", "portfolio", "equity_research", "screener", "calendars",
                "derivatives", "fno", "surface_analytics", "ma_analytics",
                "alt_investments", "quantlib", "ai_quant_lab", "alpha_arena",
                "agent_config", "agent_workbench", "mcp_servers", "ai_chat",
                "economics", "dbnomics", "akshare", "asia_markets", "geopolitics",
                "gov_data", "maritime", "polymarket", "relationship_map", "node_editor",
                "code_editor", "excel", "report_builder", "data_sources", "data_mapping",
                "file_manager", "notes", "profile", "settings", "support", "docs", "about",
            },
        )


if __name__ == "__main__":
    unittest.main()
