import unittest

from streamlit_app.prediction_markets import summarize_probability_quality


class PredictionMarketProbabilityTests(unittest.TestCase):
    def test_binary_market_distribution_metrics(self):
        result = summarize_probability_quality(["0.7", "0.3"])
        self.assertEqual(result["Outcome count"], 2)
        self.assertAlmostEqual(result["Probability sum (%)"], 100.0)
        self.assertAlmostEqual(result["Probability HHI"], 0.58)
        self.assertAlmostEqual(result["Probability spread (pp)"], 40.0)
        self.assertGreater(result["Probability entropy (bits)"], 0.0)
        self.assertEqual(result["Probability quality"], "Complete")

    def test_multi_outcome_probabilities_are_normalized_for_entropy_and_hhi(self):
        result = summarize_probability_quality([0.2, 0.3, 0.4])
        self.assertAlmostEqual(result["Probability sum (%)"], 90.0)
        self.assertAlmostEqual(result["Probability HHI"], (4 + 9 + 16) / 81)
        self.assertEqual(result["Probability quality"], "Complete")

    def test_json_probability_list_is_supported(self):
        result = summarize_probability_quality('[0.25, 0.75]')
        self.assertAlmostEqual(result["Probability spread (pp)"], 50.0)

    def test_missing_outcome_probability_is_reported_as_partial(self):
        result = summarize_probability_quality([0.6, None, 0.4])
        self.assertEqual(result["Probability quality"], "Partial")
        self.assertEqual(result["Outcome count"], 2)

    def test_insufficient_and_zero_mass_are_not_fabricated(self):
        one = summarize_probability_quality([0.8])
        self.assertIsNone(one["Probability entropy (bits)"])
        zero = summarize_probability_quality([0.0, 0.0])
        self.assertEqual(zero["Probability quality"], "Zero probability mass")
        self.assertIsNone(zero["Probability HHI"])

    def test_rejects_invalid_types_booleans_and_out_of_range_values(self):
        with self.assertRaises(TypeError):
            summarize_probability_quality(0.5)
        for values in ([True, 0.5], [1.1, 0.2], [-0.1, 0.5], ["bad", 0.5], "["):
            with self.subTest(values=values), self.assertRaises(ValueError):
                summarize_probability_quality(values)


if __name__ == "__main__":
    unittest.main()
