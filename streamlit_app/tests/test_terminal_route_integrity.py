from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from parity import audit_route_integrity, load_web_menu_modules


class TerminalRouteIntegrityTests(unittest.TestCase):
    def test_all_48_upstream_components_resolve_to_real_menu_workspaces(self):
        audit = audit_route_integrity()
        self.assertEqual(len(audit), 48, "Upstream Fincept component inventory changed; review route mappings.")
        invalid = audit.loc[~audit["route_valid"]]
        self.assertTrue(
            invalid.empty,
            "Unresolved upstream routes: "
            + "; ".join(
                f'{row.id} -> {row.missing_targets}'
                for row in invalid.itertuples(index=False)
            ),
        )

    def test_every_menu_workspace_has_a_dispatch_handler(self):
        app_path = APP_DIR / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
        menu_modules = load_web_menu_modules()
        handled: set[str] = set()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            if not isinstance(node.left, ast.Name) or node.left.id != "page":
                continue
            for operator, comparator in zip(node.ops, node.comparators):
                if isinstance(operator, ast.Eq) and isinstance(comparator, ast.Constant):
                    if isinstance(comparator.value, str):
                        handled.add(comparator.value)
                elif isinstance(operator, ast.In) and isinstance(comparator, (ast.Tuple, ast.List, ast.Set)):
                    handled.update(
                        item.value for item in comparator.elts
                        if isinstance(item, ast.Constant) and isinstance(item.value, str)
                    )

        missing = sorted(menu_modules - handled)
        self.assertFalse(
            missing,
            "Menu workspaces without a page dispatcher: " + ", ".join(missing),
        )

    def test_menu_workspace_labels_are_unique(self):
        app_path = APP_DIR / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
        assignment = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "modules" for target in node.targets)
        )
        labels = ast.literal_eval(assignment.value)
        self.assertIsInstance(labels, list)
        self.assertTrue(labels, "No menu workspaces were declared in app.py.")
        self.assertEqual(len(labels), len(set(labels)), "Duplicate workspace labels were found.")


if __name__ == "__main__":
    unittest.main()
