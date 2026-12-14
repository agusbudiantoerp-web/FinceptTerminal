from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYTICS = ROOT / "fincept-qt" / "scripts" / "Analytics"
if str(ANALYTICS) not in sys.path:
    sys.path.insert(0, str(ANALYTICS))

from corporateFinance.deal_structure.earnout_calculator import EarnoutCalculator  # noqa: E402


class TieredEarnoutTests(unittest.TestCase):
    def test_probability_weighted_tier_value_and_consideration(self):
        calc = EarnoutCalculator(discount_rate=0.10)
        result = calc.tiered_earnout(
            100.0, "ebitda",
            [{"threshold": 50.0, "payment": 10.0},
             {"threshold": 75.0, "payment": 20.0},
             {"threshold": 100.0, "payment": 30.0}],
            [0.2, 0.5, 0.3],
        )
        self.assertAlmostEqual(result["expected_earnout"], 21.0)
        self.assertAlmostEqual(result["total_expected_consideration"], 121.0)
        self.assertEqual(result["max_earnout"], 30.0)

    def test_tier_probabilities_and_payments_reconcile(self):
        calc = EarnoutCalculator()
        tiers = [{"threshold": 10.0, "payment": 2.0}, {"threshold": 20.0, "payment": 8.0}]
        result = calc.tiered_earnout(50.0, "revenue", tiers, [0.25, 0.75])
        self.assertAlmostEqual(sum(x["probability"] for x in result["tiers"]), 100.0)
        self.assertAlmostEqual(sum(x["expected_value"] for x in result["tiers"]), result["expected_earnout"])


if __name__ == "__main__":
    unittest.main()
