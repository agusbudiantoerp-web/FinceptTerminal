from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit_app.watchlist_center import (
    add_price_alert,
    add_symbol,
    evaluate_price_alerts,
    get_alert_history,
    set_price_alert_enabled,
)


class WatchlistAlertTransitionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "watchlist.sqlite3"
        add_symbol("BBCA.JK", db_path=self.db)
        self.alert_id = add_price_alert("BBCA.JK", "ABOVE", 1000, db_path=self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_first_observation_above_threshold_sets_baseline_only(self):
        events = evaluate_price_alerts({"BBCA.JK": 1010}, db_path=self.db)
        self.assertTrue(events.empty)
        self.assertTrue(get_alert_history(db_path=self.db).empty)

    def test_below_then_above_records_one_crossing(self):
        first = evaluate_price_alerts({"BBCA.JK": 990}, db_path=self.db)
        second = evaluate_price_alerts({"BBCA.JK": 1010}, db_path=self.db)
        third = evaluate_price_alerts({"BBCA.JK": 1020}, db_path=self.db)
        self.assertTrue(first.empty)
        self.assertEqual(len(second), 1)
        self.assertTrue(third.empty)
        self.assertEqual(len(get_alert_history(db_path=self.db)), 1)

    def test_rearming_alert_establishes_new_baseline(self):
        evaluate_price_alerts({"BBCA.JK": 990}, db_path=self.db)
        self.assertTrue(set_price_alert_enabled(self.alert_id, False, db_path=self.db))
        self.assertTrue(set_price_alert_enabled(self.alert_id, True, db_path=self.db))
        first_after_rearm = evaluate_price_alerts({"BBCA.JK": 1010}, db_path=self.db)
        self.assertTrue(first_after_rearm.empty)
        second_after_rearm = evaluate_price_alerts({"BBCA.JK": 990}, db_path=self.db)
        third_after_rearm = evaluate_price_alerts({"BBCA.JK": 1010}, db_path=self.db)
        self.assertTrue(second_after_rearm.empty)
        self.assertEqual(len(third_after_rearm), 1)

    def test_invalid_quote_does_not_change_alert_state(self):
        evaluate_price_alerts({"BBCA.JK": 990}, db_path=self.db)
        evaluate_price_alerts({"BBCA.JK": float("nan")}, db_path=self.db)
        events = evaluate_price_alerts({"BBCA.JK": 1010}, db_path=self.db)
        self.assertEqual(len(events), 1)


if __name__ == "__main__":
    unittest.main()
