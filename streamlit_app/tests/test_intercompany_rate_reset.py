import unittest
import pandas as pd
from intercompany_rate_reset import analyze_intercompany_rate_resets

class IntercompanyRateResetTests(unittest.TestCase):
    def row(self, **updates):
        x={"Facility ID":"F1","Borrower Entity":"A","Lender Entity":"B","Currency":"IDR","Agreement Reference":"AGR","Benchmark":"JIBOR","Outstanding Principal":1000000,"Margin bps":200,"Current Benchmark %":6.0,"Previous Benchmark %":5.5,"Last Reset Date":"2026-09-30","Next Reset Date":"2026-12-29","Reset Frequency Days":90,"Rate Floor %":0,"Rate Cap %":20,"Status":"ACTIVE"}
        x.update(updates); return x
    def test_repricing_and_interest_sensitivity(self):
        r=analyze_intercompany_rate_resets(pd.DataFrame([self.row()]),"2026-12-01")
        d=r["detail"].iloc[0]
        self.assertAlmostEqual(d["Current All-in Rate %"],8.0)
        self.assertAlmostEqual(d["Rate Change bps"],50)
        self.assertAlmostEqual(d["Annual Interest Change"],5000)
    def test_floor_caps_rate_and_zero_delta_when_both_capped(self):
        row=self.row(**{"Current Benchmark %":30,"Previous Benchmark %":25,"Rate Cap %":10})
        r=analyze_intercompany_rate_resets(pd.DataFrame([row]),"2026-12-01")
        self.assertEqual(r["detail"].iloc[0]["Rate Change bps"],0)
    def test_due_and_overdue_status(self):
        rows=[self.row(),self.row(**{"Facility ID":"F2","Last Reset Date":"2026-06-01","Next Reset Date":"2026-08-30"})]
        rows[1]["Reset Frequency Days"]=90
        r=analyze_intercompany_rate_resets(pd.DataFrame(rows),"2026-12-01")
        self.assertEqual(set(r["detail"]["Reset Status"]),{"DUE","OVERDUE"})
    def test_rejects_entity_self_lending_and_bad_reset_interval(self):
        with self.assertRaises(ValueError): analyze_intercompany_rate_resets(pd.DataFrame([self.row(**{"Lender Entity":"A"})]),"2026-12-01")
        with self.assertRaises(ValueError): analyze_intercompany_rate_resets(pd.DataFrame([self.row(**{"Reset Frequency Days":30})]),"2026-12-01")
    def test_rejects_invalid_bounds_and_duplicate_facility(self):
        with self.assertRaises(ValueError): analyze_intercompany_rate_resets(pd.DataFrame([self.row(**{"Rate Floor %":15,"Rate Cap %":10})]),"2026-12-01")
        with self.assertRaises(ValueError): analyze_intercompany_rate_resets(pd.DataFrame([self.row(),self.row()]),"2026-12-01")

if __name__=="__main__": unittest.main()
