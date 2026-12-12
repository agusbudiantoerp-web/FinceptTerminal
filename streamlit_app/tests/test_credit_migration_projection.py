import unittest

import numpy as np
import pandas as pd

from streamlit_app.credit_portfolio_intelligence import (
    analyze_rating_migrations,
    migration_implied_credit_loss,
)


class CreditMigrationProjectionTests(unittest.TestCase):
    def setUp(self):
        self.exposures = pd.DataFrame([
            {"obligor_id": "A1", "sector": "Energy", "rating": "BBB", "ead": 1000,
             "pd": 0.01, "lgd": 0.4, "spread_bps": 100, "spread_duration": 3},
            {"obligor_id": "A2", "sector": "Mining", "rating": "BB", "ead": 2000,
             "pd": 0.04, "lgd": 0.5, "spread_bps": 250, "spread_duration": 4},
        ])
        counts = pd.DataFrame([
            {"from_rating": "BBB", "to_rating": "BBB", "count": 80},
            {"from_rating": "BBB", "to_rating": "BB", "count": 15},
            {"from_rating": "BBB", "to_rating": "D", "count": 5},
            {"from_rating": "BB", "to_rating": "BB", "count": 70},
            {"from_rating": "BB", "to_rating": "B", "count": 20},
            {"from_rating": "BB", "to_rating": "D", "count": 10},
            {"from_rating": "B", "to_rating": "B", "count": 80},
            {"from_rating": "B", "to_rating": "D", "count": 20},
            {"from_rating": "D", "to_rating": "D", "count": 100},
        ])
        _, self.probabilities = analyze_rating_migrations(counts)
        self.pd_map = {"BBB": 0.01, "BB": 0.04, "B": 0.10, "D": 1.0}

    def test_projects_cumulative_default_probability_over_horizon(self):
        result, matrix = migration_implied_credit_loss(
            self.exposures, self.probabilities, self.pd_map, 5
        )
        self.assertEqual(len(result), 10)
        self.assertEqual(result.horizon_year.nunique(), 5)
        for _, group in result.groupby("obligor_id"):
            self.assertTrue(group.cumulative_default_probability.is_monotonic_increasing)
        self.assertAlmostEqual(matrix.loc["D", "D"], 1.0)
        self.assertEqual(float(matrix.loc["D"].drop("D").sum()), 0.0)

    def test_default_probability_and_expected_loss_are_nonnegative(self):
        result, _ = migration_implied_credit_loss(
            self.exposures, self.probabilities, self.pd_map, 3
        )
        self.assertTrue((result.cumulative_default_probability >= 0).all())
        self.assertTrue((result.cumulative_default_probability <= 1).all())
        self.assertTrue((result.migration_implied_expected_loss >= 0).all())

    def test_normalizes_transition_rows(self):
        result, matrix = migration_implied_credit_loss(
            self.exposures, self.probabilities * 3.0, self.pd_map, 2
        )
        np.testing.assert_allclose(matrix.sum(axis=1).to_numpy(), np.ones(len(matrix)))
        self.assertFalse(result.empty)

    def test_rejects_missing_rating_pd_assumption(self):
        with self.assertRaisesRegex(ValueError, "Missing rating PD"):
            migration_implied_credit_loss(
                self.exposures, self.probabilities, {"BBB": 0.01}, 2
            )

    def test_rejects_invalid_transition_probabilities(self):
        invalid = self.probabilities.copy()
        invalid.loc["BBB", "BB"] = -0.1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            migration_implied_credit_loss(
                self.exposures, invalid, self.pd_map, 2
            )

    def test_rejects_unknown_obligor_rating(self):
        invalid = self.exposures.copy()
        invalid.loc[0, "rating"] = "CCC"
        with self.assertRaisesRegex(ValueError, "exist in the transition"):
            migration_implied_credit_loss(
                invalid, self.probabilities, self.pd_map, 2
            )

    def test_rejects_invalid_horizon(self):
        with self.assertRaisesRegex(ValueError, "whole number"):
            migration_implied_credit_loss(
                self.exposures, self.probabilities, self.pd_map, 0
            )


if __name__ == "__main__":
    unittest.main()
