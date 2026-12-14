import unittest

import numpy as np
import pandas as pd

from streamlit_app.time_weighted_return import calculate_time_weighted_return


class TimeWeightedReturnTests(unittest.TestCase):
    def test_links_subperiod_returns_and_excludes_end_period_flow(self):
        schedule = pd.DataFrame([
            {"Date": "2025-01-01", "Portfolio Value": 100.0, "External Flow": 0.0},
            {"Date": "2025-02-01", "Portfolio Value": 115.0, "External Flow": 10.0},
            {"Date": "2025-03-01", "Portfolio Value": 126.5, "External Flow": 0.0},
        ])
        detail, summary = calculate_time_weighted_return(schedule)
        self.assertAlmostEqual(detail.loc[1, "Subperiod Return"], 0.05)
        self.assertAlmostEqual(detail.loc[2, "Subperiod Return"], 0.10)
        self.assertAlmostEqual(summary["time_weighted_return"], 0.155)
        self.assertAlmostEqual(summary["ending_growth_index"], 1.155)

    def test_handles_withdrawals_and_negative_subperiod_returns(self):
        schedule = pd.DataFrame([
            {"Date": "2025-01-01", "Portfolio Value": 100.0, "External Flow": 0.0},
            {"Date": "2025-02-01", "Portfolio Value": 85.0, "External Flow": -5.0},
        ])
        _, summary = calculate_time_weighted_return(schedule)
        self.assertAlmostEqual(summary["time_weighted_return"], -0.10)

    def test_rejects_boolean_nonfinite_and_negative_values(self):
        base = [{"Date": "2025-01-01", "Portfolio Value": 100.0, "External Flow": 0.0},
                {"Date": "2025-02-01", "Portfolio Value": 110.0, "External Flow": 0.0}]
        bad = pd.DataFrame(base).astype({"External Flow": "object"})
        bad.loc[1, "External Flow"] = True
        with self.assertRaisesRegex(ValueError, "boolean"):
            calculate_time_weighted_return(bad)
        bad = pd.DataFrame(base)
        bad.loc[1, "Portfolio Value"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_time_weighted_return(bad)
        bad = pd.DataFrame(base)
        bad.loc[1, "Portfolio Value"] = -1
        with self.assertRaisesRegex(ValueError, "negative"):
            calculate_time_weighted_return(bad)

    def test_rejects_bad_dates_and_first_period_flow(self):
        base = [{"Date": "2025-01-01", "Portfolio Value": 100.0, "External Flow": 1.0},
                {"Date": "2025-02-01", "Portfolio Value": 110.0, "External Flow": 0.0}]
        with self.assertRaisesRegex(ValueError, "zero external flow"):
            calculate_time_weighted_return(pd.DataFrame(base))
        base[0]["External Flow"] = 0.0
        base[1]["Date"] = "2025-01-01"
        with self.assertRaisesRegex(ValueError, "unique"):
            calculate_time_weighted_return(pd.DataFrame(base))

    def test_rejects_zero_opening_value_and_return_below_minus_100_percent(self):
        zero = pd.DataFrame([
            {"Date": "2025-01-01", "Portfolio Value": 0.0, "External Flow": 0.0},
            {"Date": "2025-02-01", "Portfolio Value": 10.0, "External Flow": 0.0},
        ])
        with self.assertRaisesRegex(ValueError, "opening"):
            calculate_time_weighted_return(zero)
        loss = pd.DataFrame([
            {"Date": "2025-01-01", "Portfolio Value": 100.0, "External Flow": 0.0},
            {"Date": "2025-02-01", "Portfolio Value": 0.0, "External Flow": 1.0},
        ])
        with self.assertRaisesRegex(ValueError, "below -100"):
            calculate_time_weighted_return(loss)


if __name__ == "__main__":
    unittest.main()
