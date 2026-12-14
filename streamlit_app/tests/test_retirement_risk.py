import unittest

from retirement_risk import simulate_retirement_outcomes


class RetirementRiskTests(unittest.TestCase):
    def test_seeded_simulation_is_reproducible(self):
        kwargs = dict(current_age=35, retirement_age=60, current_savings=100_000_000,
                      annual_contribution=20_000_000, expected_return=0.07,
                      annual_volatility=0.12, inflation=0.03, simulations=2000, seed=7)
        first = simulate_retirement_outcomes(**kwargs)
        second = simulate_retirement_outcomes(**kwargs)
        self.assertEqual(first["nominal_percentiles"], second["nominal_percentiles"])
        self.assertEqual(first["yearly_percentiles"], second["yearly_percentiles"])

    def test_zero_volatility_matches_deterministic_path(self):
        result = simulate_retirement_outcomes(30, 32, 100, 10, 0.05, 0, 0, 0, 0, 0, 100, 1)
        expected = 100 * 1.05 ** 2 + 10 * 1.05 + 10
        self.assertAlmostEqual(result["nominal_percentiles"]["p50"], expected, places=8)
        self.assertEqual(result["nominal_percentiles"]["p10"], result["nominal_percentiles"]["p90"])

    def test_target_probability_and_real_value(self):
        result = simulate_retirement_outcomes(30, 31, 100, 0, 0.0, 0, 0.0, 0, 0, 90, 100, 3)
        self.assertEqual(result["probability_meeting_real_target"], 1.0)
        self.assertEqual(result["real_percentiles_today_currency"]["p50"], 100.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            simulate_retirement_outcomes(60, 60, 0, 0)
        with self.assertRaises(ValueError):
            simulate_retirement_outcomes(30, 40, 0, 0, annual_volatility=-0.1)
        with self.assertRaises(ValueError):
            simulate_retirement_outcomes(30, 40, 0, 0, simulations=99)


if __name__ == "__main__":
    unittest.main()
