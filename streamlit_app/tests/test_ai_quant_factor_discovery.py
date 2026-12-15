import unittest

import numpy as np
import pandas as pd

from ai_quant_factor_discovery import build_factor_dataset, run_walk_forward_factor_discovery, evaluate_long_flat_signal, summarize_oos_volatility_regimes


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


    def test_long_flat_signal_charges_turnover_costs(self):
        actual = np.array([0.02, -0.01, 0.03, -0.02])
        predicted = np.array([0.01, 0.01, -0.01, 0.02])
        free = evaluate_long_flat_signal(actual, predicted, cost_bps=0)
        charged = evaluate_long_flat_signal(actual, predicted, cost_bps=10)
        self.assertEqual(free["observations"], 4)
        self.assertAlmostEqual(charged["transaction_cost_drag"], 0.003)
        self.assertLess(charged["net_return"], free["net_return"])
        self.assertEqual(charged["turnover_units"], 3.0)
        self.assertEqual(len(charged["equity_curve"]), 4)

    def test_walk_forward_includes_net_signal_metrics(self):
        result = run_walk_forward_factor_discovery(
            self.data, train_fraction=0.65, refit_every=20,
            min_train_size=200, random_seed=3, transaction_cost_bps=12
        )
        self.assertEqual(set(result["signal_metrics"]), {"Ridge", "Random Forest"})
        for name, metrics in result["signal_metrics"].items():
            self.assertEqual(metrics["observations"], result["test_observations"])
            self.assertAlmostEqual(metrics["transaction_cost_drag"], result["signal_curves"][name]["transaction_cost"].sum())
        self.assertEqual(result["transaction_cost_bps"], 12.0)


    def test_walk_forward_rejects_invalid_transaction_costs(self):
        for cost in [True, -1, 501, float("nan"), "invalid"]:
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                run_walk_forward_factor_discovery(
                    self.data, train_fraction=0.65, refit_every=20,
                    min_train_size=200, transaction_cost_bps=cost
                )

    def test_signal_evaluator_rejects_invalid_inputs(self):
        for actual, predicted, cost in [
            ([0.1], [], 10), ([float("nan")], [0.1], 10),
            ([0.1], [0.2], 501), ([0.1], [0.2], float("inf")),
            ([0.1], [0.2], True), ([0.1], [0.2], "invalid"),
        ]:
            with self.subTest(actual=actual, predicted=predicted, cost=cost), self.assertRaises(ValueError):
                evaluate_long_flat_signal(actual, predicted, cost)



    def test_oos_volatility_regime_attribution_uses_prior_returns(self):
        result = run_walk_forward_factor_discovery(
            self.data, train_fraction=0.65, refit_every=20, min_train_size=200,
            random_seed=3, transaction_cost_bps=12
        )
        regimes = result["oos_volatility_regimes"]
        self.assertEqual(set(regimes["Model"]), {"Ridge", "Random Forest"})
        self.assertTrue(set(regimes["Volatility_Regime"]).issubset(
            {"Low volatility", "Medium volatility", "High volatility"}
        ))
        self.assertTrue((regimes["Observations"] > 0).all())
        self.assertTrue(np.isfinite(regimes["Net_Return_Pct"]).all())

    def test_oos_volatility_regime_rejects_bad_inputs(self):
        predictions = pd.DataFrame({
            "actual_next_return": [0.01] * 30,
            "ridge_prediction": [0.02] * 30,
            "random_forest_prediction": [0.01] * 30,
        }, index=pd.date_range("2025-01-01", periods=30, freq="B"))
        train = pd.Series(np.linspace(-0.02, 0.02, 40))
        with self.assertRaises(ValueError):
            summarize_oos_volatility_regimes(predictions.iloc[:0], train)
        with self.assertRaises(ValueError):
            summarize_oos_volatility_regimes(predictions, train.iloc[:3])
        with self.assertRaises(ValueError):
            summarize_oos_volatility_regimes(predictions, train, cost_bps=True)
        with self.assertRaises(ValueError):
            summarize_oos_volatility_regimes(predictions.rename(
                columns={"ridge_prediction": "missing"}
            ), train)

if __name__ == "__main__":
    unittest.main()
