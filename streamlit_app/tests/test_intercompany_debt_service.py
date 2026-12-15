import unittest
import pandas as pd
from intercompany_debt_service import build_intercompany_debt_service

class IntercompanyDebtServiceTests(unittest.TestCase):
    def row(self,**updates):
        x={"Facility ID":"F1","Borrower Entity":"A","Lender Entity":"B","Currency":"IDR","Agreement Reference":"AGR","As-of Date":"2026-12-01","Maturity Date":"2027-07-01","Next Payment Date":"2027-01-01","Opening Principal":1200000,"Annual Rate %":12,"Payment Frequency Months":3,"Amortization Type":"EQUAL_PRINCIPAL","Day Count Basis":"ACT/365","Status":"ACTIVE"}
        x.update(updates); return x
    def test_equal_principal_schedule_and_closing_balance(self):
        r=build_intercompany_debt_service(pd.DataFrame([self.row()]))
        d=r["detail"]
        self.assertEqual(len(d),3)
        self.assertAlmostEqual(d["Principal Due"].sum(),1200000)
        self.assertAlmostEqual(d.iloc[-1]["Closing Principal"],0)
    def test_bullet_principal_due_at_maturity(self):
        r=build_intercompany_debt_service(pd.DataFrame([self.row(**{"Amortization Type":"BULLET"})]))
        d=r["detail"]
        self.assertEqual(int((d["Principal Due"]>0).sum()),1)
        self.assertAlmostEqual(d.iloc[-1]["Principal Due"],1200000)
    def test_interest_uses_actual_days_and_day_count(self):
        r=build_intercompany_debt_service(pd.DataFrame([self.row(**{"As-of Date":"2026-12-31","Maturity Date":"2027-01-31","Next Payment Date":"2027-01-31","Payment Frequency Months":1})]))
        self.assertAlmostEqual(r["detail"].iloc[0]["Interest Due"],1200000*.12*31/365)
    def test_inactive_facility_has_no_schedule(self):
        r=build_intercompany_debt_service(pd.DataFrame([self.row(**{"Status":"SUSPENDED"})]))
        self.assertTrue(r["detail"].empty)
    def test_rejects_invalid_entity_frequency_and_date(self):
        for row in [self.row(**{"Lender Entity":"A"}),self.row(**{"Payment Frequency Months":2}),self.row(**{"Next Payment Date":"2026-11-30"})]:
            with self.assertRaises(ValueError): build_intercompany_debt_service(pd.DataFrame([row]))
    def test_rejects_duplicate_facility(self):
        row=self.row()
        with self.assertRaises(ValueError): build_intercompany_debt_service(pd.DataFrame([row,row]))

if __name__=="__main__": unittest.main()
