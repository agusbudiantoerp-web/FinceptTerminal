import unittest
from intercompany_maturity_ladder import build_intercompany_maturity_ladder

class MaturityLadderTests(unittest.TestCase):
    def row(self,**kw):
        x={"Facility ID":"F1","Borrower Entity":"A","Lender / Counterparty":"B","Currency":"IDR","Facility Type":"LOAN","Agreement Reference":"AGR","Maturity Date":"2026-02-15","Outstanding Principal":100,"Committed Limit":200,"Status":"ACTIVE"}
        x.update(kw); return x
    def test_due_30_day_bucket_and_critical(self):
        r=build_intercompany_maturity_ladder([self.row()],as_of="2026-01-16")
        self.assertEqual(r["detail"].iloc[0]["Maturity Bucket"],"0-30 DAYS")
        self.assertEqual(r["detail"].iloc[0]["Risk Status"],"CRITICAL")
    def test_overdue_is_separate(self):
        r=build_intercompany_maturity_ladder([self.row(**{"Maturity Date":"2025-12-31"})],as_of="2026-01-16")
        self.assertEqual(r["metrics"]["overdue"],100)
    def test_currency_not_cross_consolidated(self):
        r=build_intercompany_maturity_ladder([self.row(),self.row(**{"Facility ID":"F2","Currency":"USD"})],as_of="2026-01-16")
        self.assertEqual(set(r["buckets"]["Currency"]),{"IDR","USD"})
    def test_duplicate_facility_ids_rejected(self):
        r=build_intercompany_maturity_ladder([self.row(),self.row()],as_of="2026-01-16")
        self.assertTrue((r["exceptions"]["Reason"]=="DUPLICATE_FACILITY_ID").all())
        self.assertTrue(r["detail"].empty)
    def test_invalid_limit_and_entity_pair_rejected(self):
        r=build_intercompany_maturity_ladder([self.row(**{"Committed Limit":50}),self.row(**{"Facility ID":"F2","Lender / Counterparty":"A"})],as_of="2026-01-16")
        self.assertEqual(len(r["exceptions"]),2)
    def test_weighted_days_to_maturity(self):
        rows=[self.row(),self.row(**{"Facility ID":"F2","Outstanding Principal":300,"Committed Limit":400,"Maturity Date":"2026-04-16"})]
        r=build_intercompany_maturity_ladder(rows,as_of="2026-01-16")
        self.assertAlmostEqual(r["metrics"]["weighted_days"],(30*100+90*300)/400)
if __name__=="__main__": unittest.main()
