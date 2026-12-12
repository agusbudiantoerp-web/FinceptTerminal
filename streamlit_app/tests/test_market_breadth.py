from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_breadth import trailing_period_return


class TrailingPeriodReturnTests(unittest.TestCase):
    def test_uses_same_trailing_observation_window(self):
        close = pd.Series([100.0, 110.0, 120.0, 130.0])
        self.assertAlmostEqual(trailing_period_return(close, 3), (130.0 / 110.0 - 1) * 100)

    def test_uses_available_history_when_shorter_than_window(self):
        close = pd.Series([100.0, 105.0, 110.0])
        self.assertAlmostEqual(trailing_period_return(close, 64), 10.0)

    def test_ignores_missing_values(self):
        close = pd.Series([100.0, np.nan, 125.0])
        self.assertAlmostEqual(trailing_period_return(close, 64), 25.0)

    def test_returns_nan_for_invalid_inputs(self):
        self.assertTrue(np.isnan(trailing_period_return(pd.Series([100.0]), 64)))
        self.assertTrue(np.isnan(trailing_period_return(pd.Series([0.0, 100.0]), 64)))
        self.assertTrue(np.isnan(trailing_period_return(pd.Series([100.0, 110.0]), 1)))


if __name__ == "__main__":
    unittest.main()
