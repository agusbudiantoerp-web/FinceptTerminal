from __future__ import annotations
import hashlib, re, sqlite3
from pathlib import Path
import pandas as pd

def _connect(db_path):
    path=Path(db_path); path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(str(path),timeout=15); con.row_factory=sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS news_alert_rules(rule_id INTEGER PRIMARY KEY AUTOINCREMENT,keyword TEXT NOT NULL UNIQUE COLLATE NOCASE,enabled INTEGER NOT NULL DEFAULT 1,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS news_alert_events(event_id INTEGER PRIMARY KEY AUTOINCREMENT,rule_id INTEGER NOT NULL,article_hash TEXT NOT NULL,headline TEXT NOT NULL,url TEXT NOT NULL DEFAULT '',published TEXT NOT NULL DEFAULT '',matched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(rule_id,article_hash),FOREIGN KEY(rule_id) REFERENCES news_alert_rules(rule_id) ON DELETE CASCADE);
    """)
    return con

def add_news_alert_rule(keyword,db_path):
    keyword=re.sub(r"\\s+"," ",str(keyword or "").strip())
    if not 2<=len(keyword)<=100 or any(ord(c)<32 for c in keyword): raise ValueError("Keyword must contain 2-100 printable characters.")
    with _connect(db_path) as con:
        cur=con.execute("INSERT OR IGNORE INTO news_alert_rules(keyword) VALUES(?)",(keyword,))
        if cur.rowcount:return int(cur.lastrowid)
        return int(con.execute("SELECT rule_id FROM news_alert_rules WHERE keyword=? COLLATE NOCASE",(keyword,)).fetchone()["rule_id"])

def list_news_alert_rules(db_path):
    with _connect(db_path) as con:
        rows=con.execute("SELECT rule_id AS 'Rule ID',keyword AS Keyword,enabled AS Enabled,created_at AS 'Created At' FROM news_alert_rules ORDER BY rule_id DESC").fetchall()
    return pd.DataFrame([dict(x) for x in rows],columns=["Rule ID","Keyword","Enabled","Created At"])

def set_news_alert_enabled(rule_id,enabled,db_path):
    if isinstance(rule_id,bool) or not isinstance(enabled,bool):raise ValueError("Invalid rule state.")
    try: rule_id=int(rule_id)
    except (TypeError,ValueError,OverflowError) as exc: raise ValueError("Rule ID must be an integer.") from exc
    with _connect(db_path) as con:
        return con.execute("UPDATE news_alert_rules SET enabled=? WHERE rule_id=?",(int(enabled),rule_id)).rowcount==1

def remove_news_alert_rule(rule_id,db_path):
    if isinstance(rule_id,bool):raise ValueError("Rule ID must be an integer.")
    try: rule_id=int(rule_id)
    except (TypeError,ValueError,OverflowError) as exc: raise ValueError("Rule ID must be an integer.") from exc
    with _connect(db_path) as con:return con.execute("DELETE FROM news_alert_rules WHERE rule_id=?",(rule_id,)).rowcount==1

def evaluate_news_alert_rules(news,db_path):
    if not isinstance(news,pd.DataFrame) or "Headline" not in news.columns:raise ValueError("News data must contain a Headline column.")
    events=[]
    with _connect(db_path) as con:
        rules=con.execute("SELECT rule_id,keyword FROM news_alert_rules WHERE enabled=1 ORDER BY rule_id").fetchall()
        con.execute("BEGIN IMMEDIATE")
        for _,article in news.iterrows():
            headline=str(article.get("Headline","") or "").strip()
            if not headline:continue
            url=str(article.get("URL","") or "").strip(); published=str(article.get("Published","") or "").strip()
            digest=hashlib.sha256((url+"\\n"+headline+"\\n"+published).encode("utf-8")).hexdigest()
            for rule in rules:
                if rule["keyword"].casefold() not in headline.casefold():continue
                cur=con.execute("INSERT OR IGNORE INTO news_alert_events(rule_id,article_hash,headline,url,published) VALUES(?,?,?,?,?)",(rule["rule_id"],digest,headline[:2000],url[:2000],published[:100]))
                if cur.rowcount:events.append({"Rule ID":rule["rule_id"],"Keyword":rule["keyword"],"Headline":headline,"URL":url,"Published":published})
    return pd.DataFrame(events,columns=["Rule ID","Keyword","Headline","URL","Published"])

def list_news_alert_events(limit=200,db_path=".ulil_news/news_alerts.sqlite3"):
    if isinstance(limit,bool):raise ValueError("Limit must be an integer from 1 to 1000.")
    try:limit=int(limit)
    except (TypeError,ValueError,OverflowError) as exc:raise ValueError("Limit must be an integer from 1 to 1000.") from exc
    if not 1<=limit<=1000:raise ValueError("Limit must be an integer from 1 to 1000.")
    with _connect(db_path) as con:
        rows=con.execute("SELECT e.event_id AS 'Event ID',r.keyword AS Keyword,e.headline AS Headline,e.url AS URL,e.published AS Published,e.matched_at AS 'Matched At UTC' FROM news_alert_events e JOIN news_alert_rules r ON r.rule_id=e.rule_id ORDER BY e.event_id DESC LIMIT ?",(limit,)).fetchall()
    return pd.DataFrame([dict(x) for x in rows],columns=["Event ID","Keyword","Headline","URL","Published","Matched At UTC"])
