from __future__ import annotations

import unittest

from streamlit_app.mna_earnout_analytics import build_tiered_earnout_sensitivity


class TieredEarnoutSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.tiers = [
            {"threshold": 50.0, "payment": 10.0},
            {"threshold": 75.0, "payment": 20.0},
            {"threshold": 100.0, "payment": 30.0},
        ]

    def test_discount_rate_sensitivity_and_base_case(self):
        result = build_tiered_earnout_sensitivity(100.0, self.tiers, [0.2, 0.5, 0.3], [0.08, 0.10, 0.12], 2)
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result.iloc[1]["Expected earnout (nominal)"], 21.0)
        self.assertAlmostEqual(result.iloc[1]["Expected earnout PV"], 21.0 / 1.1**2)
        self.assertAlmostEqual(result.iloc[1]["Total consideration PV"], 100.0 + 21.0 / 1.1**2)
        self.assertGreater(result.iloc[0]["Expected earnout PV"], result.iloc[1]["Expected earnout PV"])
        self.assertGreater(result.iloc[1]["Expected earnout PV"], result.iloc[2]["Expected earnout PV"])

    def test_rejects_invalid_probabilities_rates_and_tiers(self):
        cases = [
            ([0.2, 0.5, 0.2], [0.1]),
            ([0.2, -0.1, 0.9], [0.1]),
            ([0.2, 0.5, 0.3], [-0.1]),
            ([0.2, 0.5, 0.3], [1.1]),
        ]
        for probabilities, rates in cases:
            with self.subTest(probabilities=probabilities, rates=rates):
                with self.assertRaises(ValueError):
                    build_tiered_earnout_sensitivity(100.0, self.tiers, probabilities, rates, 2)
        with self.assertRaises(ValueError):
            build_tiered_earnout_sensitivity(100.0, list(reversed(self.tiers)), [0.2, 0.5, 0.3], [0.1], 2)

    def test_rejects_nonfinite_values_and_invalid_year(self):
        with self.assertRaises(ValueError):
            build_tiered_earnout_sensitivity(float("nan"), self.tiers, [0.2, 0.5, 0.3], [0.1], 2)
        with self.assertRaises(ValueError):
            build_tiered_earnout_sensitivity(100.0, self.tiers, [0.2, 0.5, 0.3], [0.1], 0)


if __name__ == "__main__":
    unittest.main()