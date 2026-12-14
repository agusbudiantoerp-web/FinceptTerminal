from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "fincept-qt" / "scripts" / "Analytics"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from corporateFinance.merger_models.accretion_engine import (  # noqa: E402
    financing_sensitivity,
    normalize,
)


class MnaFinancingSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "acquirer": {"net_income": 80_000_000, "shares": 100_000_000, "share_price": 100},
            "target": {"net_income": 20_000_000},
            "deal_value": 250_000_000,
            "cash_pct": 0.60,
            "cash_from_balance_sheet": 100_000_000,
            "cost_of_debt": 0.06,
            "cash_yield": 0.03,
            "tax_rate": 0.22,
            "synergies": 15_000_000,
            "integration_costs_y1": 10_000_000,
            "premium": 0.20,
        }

    def test_default_grid_has_all_debt_and_cash_yield_scenarios(self):
        rows = financing_sensitivity(normalize(self.inputs))
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[0]["Cost of debt %"], 0.0)
        self.assertEqual(rows[-1]["Cash yield %"], 6.0)

    def test_higher_debt_cost_reduces_eps_when_debt_is_outstanding(self):
        rows = financing_sensitivity(
            normalize(self.inputs), debt_costs=(0.02, 0.10), cash_yields=(0.03,)
        )
        self.assertLess(rows[1]["Year-1 pro forma EPS"], rows[0]["Year-1 pro forma EPS"])

    def test_higher_cash_yield_reduces_eps_when_cash_is_used(self):
        rows = financing_sensitivity(
            normalize(self.inputs), debt_costs=(0.06,), cash_yields=(0.01, 0.05)
        )
        self.assertLess(rows[1]["Year-1 pro forma EPS"], rows[0]["Year-1 pro forma EPS"])

    def test_invalid_rates_are_rejected(self):
        for rates in ((-0.01,), (1.01,), (float("nan"),), (float("inf"),), (True,)):
            with self.subTest(rates=rates):
                with self.assertRaises(ValueError):
                    financing_sensitivity(normalize(self.inputs), debt_costs=rates)

    def test_empty_rate_axis_is_rejected(self):
        with self.assertRaises(ValueError):
            financing_sensitivity(normalize(self.inputs), cash_yields=())


if __name__ == "__main__":
    unittest.main()
