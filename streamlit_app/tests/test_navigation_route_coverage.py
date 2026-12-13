from __future__ import annotations

import ast
import unittest
from pathlib import Path


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def navigation_contract():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    main = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    menu = next(
        node.value for node in ast.walk(main)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "modules" for target in node.targets)
    )
    menu_labels = {
        item.value for item in menu.elts
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    }
    routed_labels = set()
    for node in ast.walk(main):
        if not isinstance(node, ast.Compare):
            continue
        if not isinstance(node.left, ast.Name) or node.left.id != "page":
            continue
        for comparator in node.comparators:
            values = comparator.elts if isinstance(comparator, (ast.Tuple, ast.List)) else [comparator]
            routed_labels.update(
                item.value for item in values
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            )
    return source, menu_labels, routed_labels


class NavigationRouteCoverageTests(unittest.TestCase):
    def test_every_navigation_workspace_has_an_explicit_route(self):
        _, menu_labels, routed_labels = navigation_contract()
        self.assertTrue(menu_labels, "Navigation menu must not be empty")
        missing = sorted(menu_labels - routed_labels)
        self.assertEqual(missing, [], f"Navigation workspaces without explicit routes: {missing}")

    def test_unknown_workspace_fails_closed_instead_of_opening_backtest(self):
        source, _, _ = navigation_contract()
        self.assertIn('st.error("Workspace route is not registered.")', source)
        self.assertNotIn("else: backtest_page()", source)


if __name__ == "__main__":
    unittest.main()
