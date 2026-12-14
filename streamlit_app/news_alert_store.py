from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pandas as pd


def _connect(db_path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS news_alert_rules(
        rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
        keyword TEXT NOT NULL UNIQUE COLLATE NOCASE,
        enabled INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS news_alert_events(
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
    """)
    columns = {row[1] for row in con.execute("PRAGMA table_info(news_alert_rules)")}
    if "match_mode" not in columns:
        con.execute("ALTER TABLE news_alert_rules ADD COLUMN match_mode TEXT NOT NULL DEFAULT 'phrase'")
    event_columns = {row[1] for row in con.execute("PRAGMA table_info(news_alert_events)")}
    if "acknowledged_at" not in event_columns:
        con.execute("ALTER TABLE news_alert_events ADD COLUMN acknowledged_at TEXT")
    return con


def _text(value, limit: int) -> str:
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()[:limit]


def _rule_id(value) -> int:
    if isinstance(value, bool):
        raise ValueError("Rule ID must be a positive integer.")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Rule ID must be a positive integer.") from exc
    if str(value).strip() not in {str(number), f"+{number}"} or number < 1:
        raise ValueError("Rule ID must be a positive integer.")
    return number


def _canonical_url(value: str) -> str:
    if not value:
        return ""
    try:
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return ""
        host = parsed.hostname.lower()
        if parsed.port:
            host = f"{host}:{parsed.port}"
        if parsed.username or parsed.password:
            return ""
        path = parsed.path or "/"
        return urlunsplit((parsed.scheme.lower(), host, path, parsed.query, ""))
    except (TypeError, ValueError):
        return ""


def _article_identity(url: str, headline: str, published: str) -> str:
    canonical_url = _canonical_url(url)
    # Prefer a canonical article URL so publication-time formatting changes
    # do not create duplicate alerts. Fall back to normalized content.
    identity = f"url:{canonical_url}" if canonical_url else (
        f"content:{' '.join(headline.casefold().split())}\n{published}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def add_news_alert_rule(keyword, db_path, match_mode="phrase"):
    keyword = re.sub(r"\s+", " ", _text(keyword, 1000))
    if not 2 <= len(keyword) <= 100 or any(ord(c) < 32 for c in keyword):
        raise ValueError("Keyword must contain 2-100 printable characters.")
    if not isinstance(match_mode, str) or match_mode not in {"phrase", "whole_word"}:
        raise ValueError("Match mode must be 'phrase' or 'whole_word'.")
    with _connect(db_path) as con:
        cur = con.execute(
            "INSERT OR IGNORE INTO news_alert_rules(keyword,match_mode) VALUES(?,?)",
            (keyword, match_mode),
        )
        if cur.rowcount:
            return int(cur.lastrowid)
        return int(con.execute(
            "SELECT rule_id FROM news_alert_rules WHERE keyword=? COLLATE NOCASE", (keyword,)
        ).fetchone()["rule_id"])


def list_news_alert_rules(db_path):
    with _connect(db_path) as con:
        rows = con.execute(
            "SELECT rule_id AS 'Rule ID',keyword AS Keyword,match_mode AS 'Match Mode',"
            "enabled AS Enabled,created_at AS 'Created At' "
            "FROM news_alert_rules ORDER BY rule_id DESC"
        ).fetchall()
    return pd.DataFrame(
        [dict(row) for row in rows],
        columns=["Rule ID", "Keyword", "Match Mode", "Enabled", "Created At"],
    )


def set_news_alert_enabled(rule_id, enabled, db_path):
    if not isinstance(enabled, bool):
        raise ValueError("Invalid rule state.")
    rule_id = _rule_id(rule_id)
    with _connect(db_path) as con:
        return con.execute(
            "UPDATE news_alert_rules SET enabled=? WHERE rule_id=?", (int(enabled), rule_id)
        ).rowcount == 1


def set_news_alert_match_mode(rule_id, match_mode, db_path):
    rule_id = _rule_id(rule_id)
    if not isinstance(match_mode, str) or match_mode not in {"phrase", "whole_word"}:
        raise ValueError("Match mode must be 'phrase' or 'whole_word'.")
    with _connect(db_path) as con:
        return con.execute(
            "UPDATE news_alert_rules SET match_mode=? WHERE rule_id=?",
            (match_mode, rule_id),
        ).rowcount == 1


def remove_news_alert_rule(rule_id, db_path):
    rule_id = _rule_id(rule_id)
    with _connect(db_path) as con:
        return con.execute("DELETE FROM news_alert_rules WHERE rule_id=?", (rule_id,)).rowcount == 1


def evaluate_news_alert_rules(news, db_path):
    if not isinstance(news, pd.DataFrame) or "Headline" not in news.columns:
        raise ValueError("News data must contain a Headline column.")
    events = []
    with _connect(db_path) as con:
        rules = con.execute(
            "SELECT rule_id,keyword,match_mode FROM news_alert_rules WHERE enabled=1 ORDER BY rule_id"
        ).fetchall()
        con.execute("BEGIN IMMEDIATE")
        for _, article in news.iterrows():
            headline = _text(article.get("Headline", ""), 2000)
            if not headline:
                continue
            url = _text(article.get("URL", ""), 2000)
            published = _text(article.get("Published", ""), 100)
            # Match rules against the complete available article context, not
            # only the headline. Keep the persisted headline as the event label.
            searchable_fields = (
                "Headline", "Summary", "Description", "Publisher", "Source",
                "Matched ticker", "Event themes",
            )
            search_text = " ".join(
                _text(article.get(field, ""), 4000)
                for field in searchable_fields
            ).casefold()
            search_text = " ".join(search_text.split())
            digest = _article_identity(url, headline, published)
            for rule in rules:
                keyword = " ".join(str(rule["keyword"]).casefold().split())
                if rule["match_mode"] == "whole_word":
                    matched = re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", search_text) is not None
                else:
                    matched = keyword in search_text
                if not matched:
                    continue
                cur = con.execute(
                    "INSERT OR IGNORE INTO news_alert_events"
                    "(rule_id,article_hash,headline,url,published) VALUES(?,?,?,?,?)",
                    (rule["rule_id"], digest, headline, _canonical_url(url), published),
                )
                if cur.rowcount:
                    events.append({
                        "Rule ID": rule["rule_id"], "Keyword": rule["keyword"],
                        "Headline": headline, "URL": _canonical_url(url),
                        "Published": published,
                    })
    return pd.DataFrame(
        events, columns=["Rule ID", "Keyword", "Headline", "URL", "Published"]
    )


def set_news_alert_events_acknowledged(event_ids, acknowledged, db_path):
    if not isinstance(acknowledged, bool):
        raise ValueError("Acknowledged state must be boolean.")
    if isinstance(event_ids, (str, bytes)) or not isinstance(event_ids, (list, tuple, set)) or not event_ids:
        raise ValueError("Event IDs must be a non-empty list, tuple or set of positive integers.")
    normalized = []
    for value in event_ids:
        if isinstance(value, bool):
            raise ValueError("Event IDs must be positive integers.")
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Event IDs must be positive integers.") from exc
        if str(value).strip() not in {str(number), f"+{number}"} or number < 1:
            raise ValueError("Event IDs must be positive integers.")
        if number not in normalized:
            normalized.append(number)
    placeholders = ",".join("?" for _ in normalized)
    timestamp = "CURRENT_TIMESTAMP" if acknowledged else "NULL"
    with _connect(db_path) as con:
        cur = con.execute(
            f"UPDATE news_alert_events SET acknowledged_at={timestamp} WHERE event_id IN ({placeholders})",
            tuple(normalized),
        )
        return cur.rowcount


def list_news_alert_events(limit=200, db_path=".ulil_news/news_alerts.sqlite3", status="all"):
    if not isinstance(status, str) or status not in {"all", "open", "acknowledged"}:
        raise ValueError("Status must be 'all', 'open' or 'acknowledged'.")
    if isinstance(limit, bool):
        raise ValueError("Limit must be an integer from 1 to 1000.")
    try:
        parsed_limit = int(limit)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Limit must be an integer from 1 to 1000.") from exc
    if str(limit).strip() not in {str(parsed_limit), f"+{parsed_limit}"} or not 1 <= parsed_limit <= 1000:
        raise ValueError("Limit must be an integer from 1 to 1000.")
    with _connect(db_path) as con:
        rows = con.execute(
            "SELECT e.event_id AS 'Event ID',r.keyword AS Keyword,e.headline AS Headline,"
            "e.url AS URL,e.published AS Published,e.matched_at AS 'Matched At UTC',"
            "CASE WHEN e.acknowledged_at IS NULL THEN 0 ELSE 1 END AS Acknowledged,"
            "e.acknowledged_at AS 'Acknowledged At UTC' "
            "FROM news_alert_events e JOIN news_alert_rules r ON r.rule_id=e.rule_id "
            + ("WHERE e.acknowledged_at IS NULL " if status == "open" else "WHERE e.acknowledged_at IS NOT NULL " if status == "acknowledged" else "")
            + "ORDER BY e.event_id DESC LIMIT ?", (parsed_limit,)
        ).fetchall()
    return pd.DataFrame(
        [dict(row) for row in rows],
        columns=["Event ID", "Keyword", "Headline", "URL", "Published", "Matched At UTC", "Acknowledged", "Acknowledged At UTC"],
    )
