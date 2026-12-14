import unittest

import numpy as np
import pandas as pd

from ai_quant_factor_discovery import build_factor_dataset, run_walk_forward_factor_discovery


class AIFactorDiscoveryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        n = 520
        returns = rng.normal(0.0004, 0.012, n)
        close = 100 * np.cumprod(1 + returns)
        self.data = pd.DataFrame({
            "Close": close,
            "Volume": rng.integers(100_000, 900_000, n),
        }, index=pd.date_range("2023-01-01", periods=n, freq="B"))

    def test_features_are_lagged_and_target_is_next_return(self):
        frame = build_factor_dataset(self.data)
        expected = self.data["Close"].pct_change().shift(-1).loc[frame.index]
        np.testing.assert_allclose(frame["target_next_return"], expected, rtol=1e-10, atol=1e-12)
        self.assertNotIn("Close", frame.columns)

    def test_walk_forward_returns_oos_metrics_and_predictions(self):
        result = run_walk_forward_factor_discovery(
            self.data, train_fraction=0.65, refit_every=20, min_train_size=200, random_seed=3
        )
        self.assertGreater(result["test_observations"], 20)
        self.assertEqual(len(result["metrics"]), 3)
        self.assertEqual(len(result["predictions"]), result["test_observations"])
        self.assertAlmostEqual(sum(result["feature_importance"]["importance"]), 1.0, places=6)
        self.assertTrue(all(0 <= row["directional_accuracy"] <= 1 for row in result["metrics"]))

    def test_missing_volume_is_supported(self):
        result = run_walk_forward_factor_discovery(
            self.data[["Close"]], train_fraction=0.65, refit_every=30, min_train_size=200
        )
        self.assertGreater(result["test_observations"], 20)

    def test_invalid_or_insufficient_inputs_rejected(self):
        with self.assertRaises(ValueError):
            run_walk_forward_factor_discovery(self.data, train_fraction=0.4)
        with self.assertRaises(ValueError):
            run_walk_forward_factor_discovery(self.data.iloc[:100], min_train_size=100)


if __name__ == "__main__":
    unittest.main()
