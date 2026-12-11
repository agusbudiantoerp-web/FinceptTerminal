import unittest
import pandas as pd
from streamlit_app.corporate_actions_engine import build_adjusted_history, normalize_actions


class CorporateActionsTests(unittest.TestCase):
    def test_adjusted_close_and_total_return(self):
        frame = pd.DataFrame({
            "Date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "Close": [100, 102, 101], "Adj Close": [98, 101, 100],
            "Dividends": [0, 1, 0], "Stock Splits": [0, 0, 2],
        })
        result = build_adjusted_history(frame, "aapl")
        self.assertEqual(result.iloc[0]["Symbol"], "AAPL")
        self.assertAlmostEqual(result.iloc[1]["Adjustment Factor"], 101 / 102)
        self.assertAlmostEqual(result.iloc[1]["Total Return %"], (101 / 98 - 1) * 100)
        self.assertEqual(result.iloc[2]["Split Ratio"], 2)

    def test_missing_adj_close_falls_back_to_raw_close(self):
        frame = pd.DataFrame({"Close": [10, 11]})
        result = build_adjusted_history(frame, "XYZ")
        self.assertEqual(result["Adjusted Close"].tolist(), [10, 11])

    def test_rejects_missing_close(self):
        with self.assertRaises(ValueError):
            build_adjusted_history(pd.DataFrame({"Open": [1]}), "XYZ")

    def test_action_ledger_extracts_dividends_and_splits(self):
        index = pd.to_datetime(["2025-01-01", "2025-02-01"], utc=True)
        frame = pd.DataFrame({"Dividends": [0.5, 0], "Stock Splits": [0, 2]}, index=index)
        result = normalize_actions(frame, "abc")
        self.assertEqual(len(result), 2)
        self.assertEqual(set(result["Action"]), {"CASH DIVIDEND", "STOCK SPLIT"})


if __name__ == "__main__":
    unittest.main()
