import tempfile
import unittest
from pathlib import Path

import pandas as pd

from streamlit_app.news_alert_store import (
    add_news_alert_rule, evaluate_news_alert_rules, list_news_alert_events,
    list_news_alert_rules, remove_news_alert_rule, set_news_alert_enabled,
    set_news_alert_match_mode, set_news_alert_events_acknowledged,
)


class NewsAlertStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "news.sqlite3"

    def tearDown(self):
        self.tmp.cleanup()

    def test_rules_persist_and_duplicates_are_idempotent(self):
        a = add_news_alert_rule("central bank", self.db)
        b = add_news_alert_rule(" CENTRAL   BANK ", self.db)
        self.assertEqual(a, b)
        self.assertEqual(len(list_news_alert_rules(self.db)), 1)

    def test_events_persist_and_deduplicate_refreshes(self):
        add_news_alert_rule("downgrade", self.db)
        frame = pd.DataFrame([{
            "Headline": "Rating downgrade announced",
            "URL": "https://example.com/a",
            "Published": "2026-12-13T10:00:00Z",
        }])
        self.assertEqual(len(evaluate_news_alert_rules(frame, self.db)), 1)
        self.assertTrue(evaluate_news_alert_rules(frame, self.db).empty)
        self.assertEqual(len(list_news_alert_events(db_path=self.db)), 1)

    def test_canonical_url_dedupes_publication_format_changes(self):
        add_news_alert_rule("central bank", self.db)
        first = pd.DataFrame([{
            "Headline": "Central bank holds rates",
            "URL": "HTTPS://Example.COM/story?id=1#section",
            "Published": "2026-12-13T10:00:00Z",
        }])
        refreshed = first.copy()
        refreshed.loc[0, "URL"] = "https://example.com/story?id=1"
        refreshed.loc[0, "Published"] = "2026-12-13 10:00:00+00:00"
        self.assertEqual(len(evaluate_news_alert_rules(first, self.db)), 1)
        self.assertTrue(evaluate_news_alert_rules(refreshed, self.db).empty)
        self.assertEqual(len(list_news_alert_events(db_path=self.db)), 1)

    def test_matches_summary_and_ticker_context_not_only_headline(self):
        add_news_alert_rule("nickel export ban", self.db)
        frame = pd.DataFrame([{
            "Headline": "Mining shares edge higher",
            "Summary": "Indonesia discusses a nickel export ban with industry groups.",
            "Matched ticker": "ANTM.JK",
            "URL": "https://example.com/mining",
        }])
        result = evaluate_news_alert_rules(frame, self.db)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["Headline"], "Mining shares edge higher")

    def test_whole_word_mode_avoids_partial_word_matches(self):
        add_news_alert_rule("bank", self.db, match_mode="whole_word")
        frame = pd.DataFrame([
            {"Headline": "Bank shares advance", "URL": "https://example.com/1"},
            {"Headline": "Banking shares advance", "URL": "https://example.com/2"},
        ])
        result = evaluate_news_alert_rules(frame, self.db)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["URL"], "https://example.com/1")

    def test_rule_list_exposes_persisted_match_mode(self):
        add_news_alert_rule("central bank", self.db, match_mode="whole_word")
        rules = list_news_alert_rules(self.db)
        self.assertIn("Match Mode", rules.columns)
        self.assertEqual(rules.iloc[0]["Match Mode"], "whole_word")

    def test_rule_match_mode_can_be_updated_and_controls_evaluation(self):
        rule_id = add_news_alert_rule("bank", self.db, match_mode="phrase")
        self.assertTrue(set_news_alert_match_mode(rule_id, "whole_word", self.db))
        rules = list_news_alert_rules(self.db)
        self.assertEqual(rules.iloc[0]["Match Mode"], "whole_word")
        frame = pd.DataFrame([
            {"Headline": "Bank shares advance", "URL": "https://example.com/bank"},
            {"Headline": "Banking shares advance", "URL": "https://example.com/banking"},
        ])
        result = evaluate_news_alert_rules(frame, self.db)
        self.assertEqual(result["URL"].tolist(), ["https://example.com/bank"])

    def test_rule_match_mode_update_validates_inputs_and_missing_rule(self):
        for invalid in (None, [], {}, True, "regex"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    set_news_alert_match_mode(1, invalid, self.db)
        with self.assertRaises(ValueError):
            set_news_alert_match_mode(True, "phrase", self.db)
        self.assertFalse(set_news_alert_match_mode(999, "phrase", self.db))

    def test_match_mode_rejects_non_string_values(self):
        for invalid in (None, [], {}, True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    add_news_alert_rule("central bank", self.db, match_mode=invalid)

    def test_match_mode_validation(self):
        with self.assertRaises(ValueError):
            add_news_alert_rule("central bank", self.db, match_mode="regex")

    def test_context_matching_normalizes_whitespace_and_missing_fields(self):
        add_news_alert_rule("central bank", self.db)
        frame = pd.DataFrame([{
            "Headline": "Policy outlook",
            "Summary": pd.NA,
            "Description": "Central   bank signals a pause",
            "Publisher": None,
        }])
        self.assertEqual(len(evaluate_news_alert_rules(frame, self.db)), 1)

    def test_missing_values_do_not_crash_or_create_empty_events(self):
        add_news_alert_rule("markets", self.db)
        frame = pd.DataFrame([
            {"Headline": pd.NA, "URL": pd.NA, "Published": pd.NA},
            {"Headline": "Markets rally", "URL": pd.NA, "Published": pd.NA},
        ])
        result = evaluate_news_alert_rules(frame, self.db)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["URL"], "")

    def test_unsafe_urls_are_not_persisted_as_clickable_links(self):
        add_news_alert_rule("sanctions", self.db)
        frame = pd.DataFrame([{
            "Headline": "Sanctions announced", "URL": "javascript:alert(1)",
        }])
        result = evaluate_news_alert_rules(frame, self.db)
        self.assertEqual(result.iloc[0]["URL"], "")
        self.assertEqual(list_news_alert_events(db_path=self.db).iloc[0]["URL"], "")

    def test_disabled_then_reenabled_rule(self):
        rule_id = add_news_alert_rule("sanctions", self.db)
        frame = pd.DataFrame([{"Headline": "New sanctions announced"}])
        set_news_alert_enabled(rule_id, False, self.db)
        self.assertTrue(evaluate_news_alert_rules(frame, self.db).empty)
        set_news_alert_enabled(rule_id, True, self.db)
        self.assertEqual(len(evaluate_news_alert_rules(frame, self.db)), 1)

    def test_delete_cascades_history(self):
        rule_id = add_news_alert_rule("rate hike", self.db)
        evaluate_news_alert_rules(
            pd.DataFrame([{"Headline": "Rate hike expected"}]), self.db
        )
        self.assertTrue(remove_news_alert_rule(rule_id, self.db))
        self.assertTrue(list_news_alert_events(db_path=self.db).empty)

    def test_alert_events_can_be_acknowledged_and_reopened(self):
        add_news_alert_rule("central bank", self.db)
        evaluate_news_alert_rules(pd.DataFrame([{"Headline": "Central bank holds rates", "URL": "https://example.com/rates"}]), self.db)
        events = list_news_alert_events(db_path=self.db)
        event_id = int(events.iloc[0]["Event ID"])
        self.assertEqual(int(events.iloc[0]["Acknowledged"]), 0)
        self.assertEqual(set_news_alert_events_acknowledged([event_id], True, self.db), 1)
        acknowledged = list_news_alert_events(db_path=self.db)
        self.assertEqual(int(acknowledged.iloc[0]["Acknowledged"]), 1)
        self.assertTrue(pd.notna(acknowledged.iloc[0]["Acknowledged At UTC"]))
        self.assertEqual(set_news_alert_events_acknowledged([event_id], False, self.db), 1)
        reopened = list_news_alert_events(db_path=self.db)
        self.assertEqual(int(reopened.iloc[0]["Acknowledged"]), 0)
        self.assertTrue(pd.isna(reopened.iloc[0]["Acknowledged At UTC"]))

    def test_alert_event_acknowledgement_validates_ids_and_state(self):
        add_news_alert_rule("central bank", self.db)
        evaluate_news_alert_rules(pd.DataFrame([{"Headline": "Central bank holds rates"}]), self.db)
        for ids in (None, [], "", [True], [0], [1.5], [None]):
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    set_news_alert_events_acknowledged(ids, True, self.db)
        with self.assertRaises(ValueError):
            set_news_alert_events_acknowledged([1], 1, self.db)
        self.assertEqual(set_news_alert_events_acknowledged([999], True, self.db), 0)

    def test_alert_acknowledgement_migrates_legacy_database_and_is_idempotent(self):
        import sqlite3
        with sqlite3.connect(self.db) as con:
            con.executescript("""
                CREATE TABLE news_alert_rules(
                    rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    keyword TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    match_mode TEXT NOT NULL DEFAULT 'phrase'
                );
                CREATE TABLE news_alert_events(
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule_id INTEGER NOT NULL,
                    article_hash TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    published TEXT NOT NULL DEFAULT '',
                    matched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(rule_id, article_hash),
                    FOREIGN KEY(rule_id) REFERENCES news_alert_rules(rule_id) ON DELETE CASCADE
                );
                INSERT INTO news_alert_rules(rule_id, keyword) VALUES(1, 'central bank');
                INSERT INTO news_alert_events(event_id, rule_id, article_hash, headline)
                VALUES(1, 1, 'legacy-hash', 'Central bank holds rates');
            """)
        first = list_news_alert_events(db_path=self.db)
        self.assertEqual(len(first), 1)
        self.assertEqual(int(first.iloc[0]["Acknowledged"]), 0)
        self.assertTrue(pd.isna(first.iloc[0]["Acknowledged At UTC"]))
        second = list_news_alert_events(db_path=self.db)
        self.assertEqual(first.columns.tolist(), second.columns.tolist())
        with sqlite3.connect(self.db) as con:
            columns = {row[1] for row in con.execute("PRAGMA table_info(news_alert_events)")}
        self.assertIn("acknowledged_at", columns)

    def test_alert_event_status_filter(self):
        add_news_alert_rule("central bank", self.db)
        evaluate_news_alert_rules(pd.DataFrame([
            {"Headline": "Central bank holds rates", "URL": "https://example.com/1"},
            {"Headline": "Central bank cuts rates", "URL": "https://example.com/2"},
        ]), self.db)
        events = list_news_alert_events(db_path=self.db)
        ids = events["Event ID"].astype(int).tolist()
        set_news_alert_events_acknowledged([ids[0]], True, self.db)
        self.assertEqual(len(list_news_alert_events(db_path=self.db, status="open")), 1)
        self.assertEqual(len(list_news_alert_events(db_path=self.db, status="acknowledged")), 1)
        self.assertEqual(len(list_news_alert_events(db_path=self.db, status="all")), 2)
        with self.assertRaises(ValueError):
            list_news_alert_events(db_path=self.db, status="snoozed")

    def test_validation(self):
        with self.assertRaises(ValueError):
            add_news_alert_rule("x", self.db)
        with self.assertRaises(ValueError):
            evaluate_news_alert_rules(pd.DataFrame(), self.db)
        with self.assertRaises(ValueError):
            list_news_alert_events(True, self.db)
        with self.assertRaises(ValueError):
            list_news_alert_events(1.5, self.db)
        with self.assertRaises(ValueError):
            set_news_alert_enabled(1.5, True, self.db)
        with self.assertRaises(ValueError):
            remove_news_alert_rule(True, self.db)


if __name__ == "__main__":
    unittest.main()
