import pandas as pd
import pytest
from fund_investor_operations import (
 process_fund_distributions, allocate_share_class_nav, apply_swing_pricing,
 calculate_performance_fee, run_fund_compliance_checks, assess_investor_onboarding
)


def test_distribution_calculates_gross_tax_and_net():
 d=pd.DataFrame([{"Investor ID":"I1","Investor Name":"A","Fund":"F","Currency":"USD","Units":100}])
 x=process_fund_distributions(d,0.5,0.1).iloc[0]
 assert x["Gross Distribution"]==pytest.approx(50)
 assert x["Net Distribution"]==pytest.approx(45)


def test_multi_class_nav_allocates_assets_by_weight():
 d=pd.DataFrame([{"Share Class":"A","Currency":"USD","Units Outstanding":100,"Allocation Weight %":60,"Class Fee Rate":0.01},{"Share Class":"B","Currency":"USD","Units Outstanding":100,"Allocation Weight %":40,"Class Fee Rate":0.01}])
 x=allocate_share_class_nav(d,1000)
 assert x["NAV per Unit"].tolist()==pytest.approx([6,4])


def test_swing_pricing_adjusts_subscription_nav_after_threshold():
 x=apply_swing_pricing(10,8,5,25)
 assert x["dealing_nav"]==pytest.approx(10.025)


def test_performance_fee_respects_high_water_mark_and_hurdle():
 d=pd.DataFrame([{"Investor ID":"I1","Units":100,"High Water Mark per Unit":10,"Current NAV per Unit":12}])
 x=calculate_performance_fee(d,0.2,0.05).iloc[0]
 assert x["Performance Fee"]==pytest.approx(30)


def test_compliance_flags_issuer_concentration_breach():
 p=pd.DataFrame([{"Fund":"F","Issuer":"A","Asset Class":"EQ","Market Value":60,"Country":"ID","Rating":"A"},{"Fund":"F","Issuer":"B","Asset Class":"EQ","Market Value":40,"Country":"US","Rating":"A"}])
 l=pd.DataFrame([{"Fund":"F","Rule":"A","Limit Type":"ISSUER","Limit %":50}])
 assert run_fund_compliance_checks(p,l).iloc[0]["Status"]=="BREACH"


def test_onboarding_marks_pending_check_as_review_required():
 d=pd.DataFrame([{"Investor ID":"I1","Identity Verified":"YES","Address Verified":"YES","Tax Form Received":"PENDING","Sanctions Screening":"YES","PEP Review":"YES","Risk Rating":"LOW","Reviewer":"R1","Review Date":"2026-12-12"}])
 assert assess_investor_onboarding(d).iloc[0]["Onboarding Status"]=="REVIEW_REQUIRED"
