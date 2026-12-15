import unittest
import pandas as pd
from intercompany_interest_accrual import calculate_intercompany_interest

class IntercompanyInterestTests(unittest.TestCase):
    def loan(self, **kw):
        x={"Loan ID":"L1","Lender Entity":"A","Borrower Entity":"B","Currency":"IDR","Agreement Reference":"AGR1","Start Date":"2026-01-01","Maturity Date":"2027-01-01","Principal":365000,"Annual Rate %":10,"Day Count Basis":"ACT/365","Status":"ACTIVE"}
        x.update(kw); return x
    def test_simple_interest_act365(self):
        r=calculate_intercompany_interest([self.loan()],as_of="2026-01-11")
        self.assertAlmostEqual(r["detail"].iloc[0]["Net Accrued Interest"],1000.0,places=6)
    def test_principal_payment_reduces_future_accrual(self):
        p=[{"Payment ID":"P1","Loan ID":"L1","Payment Date":"2026-01-06","Payment Type":"PRINCIPAL","Amount":182500,"Reference":"R"}]
        r=calculate_intercompany_interest([self.loan()],p,"2026-01-11")
        self.assertAlmostEqual(r["detail"].iloc[0]["Net Accrued Interest"],750.0,places=6)
        self.assertAlmostEqual(r["detail"].iloc[0]["Outstanding Principal"],182500)
    def test_interest_payment_reduces_net_accrual(self):
        p=[{"Payment ID":"P1","Loan ID":"L1","Payment Date":"2026-01-06","Payment Type":"INTEREST","Amount":5,"Reference":"R"}]
        r=calculate_intercompany_interest([self.loan()],p,"2026-01-11")
        self.assertAlmostEqual(r["detail"].iloc[0]["Net Accrued Interest"],995.0,places=6)
    def test_rejects_duplicate_loan_id(self):
        r=calculate_intercompany_interest([self.loan(),self.loan()],as_of="2026-01-11")
        self.assertTrue((r["exceptions"]["Reason"]=="DUPLICATE_LOAN_ID").any())
        self.assertTrue(r["detail"].empty)
    def test_rejects_future_payment(self):
        p=[{"Payment ID":"P1","Loan ID":"L1","Payment Date":"2026-02-01","Payment Type":"PRINCIPAL","Amount":1,"Reference":"R"}]
        r=calculate_intercompany_interest([self.loan()],p,"2026-01-11")
        self.assertTrue((r["exceptions"]["Reason"]=="FUTURE_PAYMENT").any())
    def test_rejects_payment_over_accrued_interest(self):
        p=[{"Payment ID":"P1","Loan ID":"L1","Payment Date":"2026-01-06","Payment Type":"INTEREST","Amount":1000,"Reference":"R"}]
        r=calculate_intercompany_interest([self.loan()],p,"2026-01-11")
        self.assertTrue((r["exceptions"]["Reason"]=="INTEREST_PAYMENT_EXCEEDS_ACCRUED").any())
    def test_day_count_30_360(self):
        r=calculate_intercompany_interest([self.loan(**{"Day Count Basis":"30/360"})],as_of="2026-02-01")
        self.assertAlmostEqual(r["detail"].iloc[0]["Net Accrued Interest"],3041.6666667,places=6)
if __name__=="__main__": unittest.main()
