import unittest
import pandas as pd

from bank_account_mandate_control import evaluate_bank_account_mandates

AS_OF = "2026-12-16"


def account(**overrides):
    row={"Account ID":"ACC-1","Legal Entity":"ALPHA","Bank Name":"Example Bank","Currency":"USD","Account Status":"ACTIVE","Effective From":"2026-01-01","Effective To":"2027-12-31"}
    row.update(overrides)
    return pd.DataFrame([row])


def mandates(**overrides):
    rows=[
        {"Account ID":"ACC-1","Signatory ID":"MAKER-1","Signatory Name":"Maker","Approval Role":"MAKER","Approval Limit":10000,"Currency":"USD","Valid From":"2026-01-01","Valid To":"2027-12-31","Mandate Status":"ACTIVE","KYC Verified":"YES","Board Approval Reference":"BR-1"},
        {"Account ID":"ACC-1","Signatory ID":"CHECKER-1","Signatory Name":"Checker","Approval Role":"CHECKER","Approval Limit":10000,"Currency":"USD","Valid From":"2026-01-01","Valid To":"2027-12-31","Mandate Status":"ACTIVE","KYC Verified":"YES","Board Approval Reference":"BR-1"},
    ]
    return pd.DataFrame([{**r,**overrides} for r in rows])


def payments(**overrides):
    row={"Payment ID":"PAY-1","Account ID":"ACC-1","Beneficiary":"Vendor","Currency":"USD","Amount":5000,"Value Date":AS_OF,"Approval Policy":"DUAL","Maker Signatory ID":"MAKER-1","Checker Signatory ID":"CHECKER-1","Payment Status":"PENDING"}
    row.update(overrides)
    return pd.DataFrame([row])


class BankMandateControlTests(unittest.TestCase):
    def test_valid_dual_control_is_eligible_for_manual_review(self):
        result=evaluate_bank_account_mandates(account(),mandates(),payments(),AS_OF)
        self.assertEqual(result["payment_control_results"].iloc[0]["Decision"],"ELIGIBLE_FOR_MANUAL_RELEASE_REVIEW")

    def test_same_maker_and_checker_is_blocked(self):
        result=evaluate_bank_account_mandates(account(),mandates(),payments(**{"Checker Signatory ID":"MAKER-1"}),AS_OF)
        self.assertIn("MAKER_CHECKER_NOT_INDEPENDENT",result["payment_control_results"].iloc[0]["Exceptions"])

    def test_amount_above_signatory_limit_is_blocked(self):
        result=evaluate_bank_account_mandates(account(),mandates(),payments(**{"Amount":15000}),AS_OF)
        self.assertIn("MAKER_SIGNATORY_LIMIT_EXCEEDED",result["payment_control_results"].iloc[0]["Exceptions"])

    def test_inactive_account_and_unverified_kyc_are_blocked(self):
        result=evaluate_bank_account_mandates(account(**{"Account Status":"CLOSED"}),mandates(**{"KYC Verified":"NO"}),payments(),AS_OF)
        reasons=result["payment_control_results"].iloc[0]["Exceptions"]
        self.assertIn("ACCOUNT_NOT_ACTIVE",reasons)
        self.assertIn("MAKER_SIGNATORY_KYC_NOT_VERIFIED",reasons)

    def test_currency_mismatch_and_missing_board_resolution_are_blocked(self):
        result=evaluate_bank_account_mandates(account(),mandates(**{"Board Approval Reference":""}),payments(**{"Currency":"EUR"}),AS_OF)
        reasons=result["payment_control_results"].iloc[0]["Exceptions"]
        self.assertIn("ACCOUNT_CURRENCY_MISMATCH",reasons)
        self.assertIn("MAKER_MISSING_BOARD_APPROVAL_REFERENCE",reasons)

    def test_single_approval_policy_does_not_require_checker(self):
        result=evaluate_bank_account_mandates(account(),mandates(),payments(**{"Approval Policy":"SINGLE","Checker Signatory ID":""}),AS_OF)
        self.assertEqual(result["payment_control_results"].iloc[0]["Decision"],"ELIGIBLE_FOR_MANUAL_RELEASE_REVIEW")

    def test_duplicate_payment_ids_are_blocked(self):
        p=pd.concat([payments(),payments()],ignore_index=True)
        result=evaluate_bank_account_mandates(account(),mandates(),p,AS_OF)
        self.assertTrue((result["payment_control_results"]["Decision"]=="BLOCKED").all())

    def test_past_value_date_and_unknown_signatory_are_blocked(self):
        result=evaluate_bank_account_mandates(account(),mandates(),payments(**{"Value Date":"2026-12-01","Maker Signatory ID":"UNKNOWN"}),AS_OF)
        reasons=result["payment_control_results"].iloc[0]["Exceptions"]
        self.assertIn("VALUE_DATE_IN_PAST",reasons)
        self.assertIn("MAKER_SIGNATORY_NOT_FOUND_OR_DUPLICATE",reasons)


if __name__=="__main__":
    unittest.main()
