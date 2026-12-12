import unittest
import pandas as pd
from etl_pipeline import execute_pipeline


class EtlPipelineTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "symbol": [" BBCA.JK ", "BBCA.JK", "BBRI.JK", "BMRI.JK"],
            "close": ["9000", "9000", "5000", "bad"],
            "volume": [100, 100, None, 50],
        })

    def test_pipeline_transform_and_audit(self):
        out, audit = execute_pipeline(self.frame, [
            {"operation": "trim_text", "columns": ["symbol"]},
            {"operation": "cast_numeric", "column": "close"},
            {"operation": "drop_duplicates", "subset": ["symbol", "close"]},
            {"operation": "drop_missing", "columns": ["volume", "close"]},
        ])
        self.assertEqual(out["symbol"].tolist(), ["BBCA.JK"])
        self.assertEqual(len(audit), 4)
        self.assertEqual(int(audit.iloc[-1]["Rows Removed"]), 1)

    def test_numeric_filter(self):
        out, _ = execute_pipeline(self.frame, [{"operation": "filter_numeric", "column": "close", "min": 6000}])
        self.assertEqual(len(out), 2)

    def test_unknown_operation_rejected(self):
        with self.assertRaises(ValueError):
            execute_pipeline(self.frame, [{"operation": "python", "code": "1+1"}])

    def test_invalid_column_rejected(self):
        with self.assertRaises(ValueError):
            execute_pipeline(self.frame, [{"operation": "sort", "column": "missing"}])

    def test_invalid_range_rejected(self):
        with self.assertRaises(ValueError):
            execute_pipeline(self.frame, [{"operation": "filter_numeric", "column": "close", "min": 10, "max": 1}])


if __name__ == "__main__":
    unittest.main()
