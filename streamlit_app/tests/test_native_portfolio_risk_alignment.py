from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from streamlit_app.native_portfolio_risk import (
    build_common_close_matrix,
    calculate_aligned_returns,
)


class NativePortfolioRiskAlignmentTests(unittest.TestCase):
    def test_aligns_only_observed_common_timestamps_without_forward_fill(self):
        dates_a = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
        dates_b = pd.to_datetime(["2025-01-01", "2025-01-03"])
        matrix = build_common_close_matrix({
            "aaa": pd.Series([100.0, 110.0, 120.0], index=dates_a),
            "bbb": pd.Series([50.0, 60.0], index=dates_b),
        })
        self.assertEqual(matrix.index.tolist(), [dates_a[0], dates_a[2]])
        self.assertEqual(matrix.columns.tolist(), ["AAA", "BBB"])
        self.assertEqual(matrix.loc[dates_a[2], "BBB"], 60.0)

    def test_rejects_no_common_observations(self):
        a = pd.Series([100.0], index=pd.to_datetime(["2025-01-01"]))
        b = pd.Series([50.0], index=pd.to_datetime(["2025-01-02"]))
        with self.assertRaisesRegex(ValueError, "common observed"):
            build_common_close_matrix({"AAA": a, "BBB": b})

    def test_discards_nonpositive_and_nonfinite_closes(self):
        dates = pd.date_range("2025-01-01", periods=4)
        matrix = build_common_close_matrix({
            "AAA": pd.Series([100.0, 0.0, np.inf, 110.0], index=dates),
        })
        self.assertEqual(matrix["AAA"].tolist(), [100.0, 110.0])

    def test_calculates_returns_from_aligned_observations(self):
        dates = pd.date_range("2025-01-01", periods=3)
        matrix = pd.DataFrame({"AAA": [100.0, 110.0, 121.0]}, index=dates)
        returns = calculate_aligned_returns(matrix)
        self.assertEqual(len(returns), 2)
        self.assertTrue(np.allclose(returns["AAA"].to_numpy(), [0.10, 0.10]))

    def test_rejects_invalid_close_matrix(self):
        for frame in (
            pd.DataFrame(),
            pd.DataFrame({"AAA": [100.0, np.inf]}),
            pd.DataFrame({"AAA": [100.0, 0.0]}),
        ):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                calculate_aligned_returns(frame)


if __name__ == "__main__":
    unittest.main()
