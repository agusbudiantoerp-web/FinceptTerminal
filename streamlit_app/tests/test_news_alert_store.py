import tempfile,unittest
from pathlib import Path
import pandas as pd
from streamlit_app.news_alert_store import add_news_alert_rule,evaluate_news_alert_rules,list_news_alert_events,list_news_alert_rules,remove_news_alert_rule,set_news_alert_enabled
class NewsAlertStoreTests(unittest.TestCase):
 def setUp(self): self.tmp=tempfile.TemporaryDirectory(); self.db=Path(self.tmp.name)/"news.sqlite3"
 def tearDown(self): self.tmp.cleanup()
 def test_rules_persist_and_duplicates_are_idempotent(self):
  a=add_news_alert_rule("central bank",self.db); b=add_news_alert_rule(" CENTRAL   BANK ",self.db); self.assertEqual(a,b); self.assertEqual(len(list_news_alert_rules(self.db)),1)
 def test_events_persist_and_deduplicate_refreshes(self):
  add_news_alert_rule("downgrade",self.db); f=pd.DataFrame([{"Headline":"Rating downgrade announced","URL":"https://example.com/a","Published":"2026-12-13T10:00:00Z"}]); self.assertEqual(len(evaluate_news_alert_rules(f,self.db)),1); self.assertTrue(evaluate_news_alert_rules(f,self.db).empty); self.assertEqual(len(list_news_alert_events(db_path=self.db)),1)
 def test_disabled_then_reenabled_rule(self):
  i=add_news_alert_rule("sanctions",self.db); f=pd.DataFrame([{"Headline":"New sanctions announced"}]); set_news_alert_enabled(i,False,self.db); self.assertTrue(evaluate_news_alert_rules(f,self.db).empty); set_news_alert_enabled(i,True,self.db); self.assertEqual(len(evaluate_news_alert_rules(f,self.db)),1)
 def test_delete_cascades_history(self):
  i=add_news_alert_rule("rate hike",self.db); evaluate_news_alert_rules(pd.DataFrame([{"Headline":"Rate hike expected"}]),self.db); self.assertTrue(remove_news_alert_rule(i,self.db)); self.assertTrue(list_news_alert_events(db_path=self.db).empty)
 def test_validation(self):
  with self.assertRaises(ValueError):add_news_alert_rule("x",self.db)
  with self.assertRaises(ValueError):evaluate_news_alert_rules(pd.DataFrame(),self.db)
  with self.assertRaises(ValueError):list_news_alert_events(True,self.db)
if __name__=="__main__":unittest.main()
