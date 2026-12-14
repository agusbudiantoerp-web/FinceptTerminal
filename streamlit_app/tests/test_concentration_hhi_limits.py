import unittest
import numpy as np
from streamlit_app.concentration_hhi_limits import evaluate_hhi_limits

class HhiLimitTests(unittest.TestCase):
    def setUp(self):
        self.metrics = {'hhi': 2200, 'sector_hhi': 1800, 'industry_hhi': 2400, 'issuer_hhi': 2100, 'account_hhi': 4000}

    def test_reports_breaches_and_headroom_for_each_level(self):
        report = evaluate_hhi_limits(self.metrics, {'portfolio': 2000, 'sector': 2000, 'issuer': 2100})
        self.assertEqual(report['Status'].tolist(), ['BREACH', 'WITHIN LIMIT', 'WITHIN LIMIT'])
        self.assertAlmostEqual(report.iloc[0]['Headroom (HHI points)'], -200)
        self.assertAlmostEqual(report.iloc[2]['Headroom (HHI points)'], 0)

    def test_accepts_boundary_and_partial_configuration(self):
        report = evaluate_hhi_limits(self.metrics, {'account': 4000})
        self.assertEqual(len(report), 1)
        self.assertEqual(report.iloc[0]['Status'], 'WITHIN LIMIT')

    def test_rejects_invalid_thresholds(self):
        for value in (True, -1, 10001, np.inf, np.nan, 'bad'):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    evaluate_hhi_limits(self.metrics, {'portfolio': value})

    def test_rejects_missing_metrics_unknown_groups_and_empty_limits(self):
        with self.assertRaises(ValueError):
            evaluate_hhi_limits({}, {'portfolio': 1000})
        with self.assertRaises(ValueError):
            evaluate_hhi_limits(self.metrics, {'cash': 1000})
        with self.assertRaises(ValueError):
            evaluate_hhi_limits(self.metrics, {})

if __name__ == '__main__':
    unittest.main()
