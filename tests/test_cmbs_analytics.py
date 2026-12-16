import pandas as pd
import pytest

from cmbs_analytics import (sample_cmbs_loans, validate_cmbs_loans, project_cmbs_pool,
                            run_cmbs_tranche_waterfall, cmbs_maturity_ladder)


def tranche_stack(total):
    return pd.DataFrame([["A",1,total*.70,.05],["B",2,total*.15,.07],["Equity",3,total*.05,0]],
                        columns=["tranche","seniority","initial_balance","coupon"])


def test_sample_property_tape_and_underwriting():
    d = validate_cmbs_loans(sample_cmbs_loans())
    assert d.loan_id.is_unique
    assert (d.DSCR > 0).all()
    assert (d.LTV > 0).all()


def test_invalid_property_inputs_rejected():
    d = sample_cmbs_loans()
    d.loc[0,"property_value"] = 0
    with pytest.raises(ValueError):
        validate_cmbs_loans(d)


def test_monthly_pool_cashflows_and_maturity():
    d = sample_cmbs_loans()
    p = project_cmbs_pool(d, months=120)
    assert (p.closing_balance >= 0).all()
    assert p.balloon_maturities.sum() > 0
    assert (p.net_credit_loss >= 0).all()


def test_dscr_noi_and_ltv_stress_increases_maturity_loss():
    d = sample_cmbs_loans()
    base = project_cmbs_pool(d, months=120)
    stress = project_cmbs_pool(d, months=120, noi_stress=.65, property_value_stress=.65)
    assert stress.net_credit_loss.sum() >= base.net_credit_loss.sum()


def test_sequential_pay_waterfall():
    p = project_cmbs_pool(sample_cmbs_loans(), months=24)
    total = float(p.opening_balance.iloc[0])
    detail, summary = run_cmbs_tranche_waterfall(p, tranche_stack(total))
    assert len(detail) == len(p)*3
    assert (summary.ending_balance >= 0).all()
    assert (summary.loss_allocated >= 0).all()


def test_maturity_ladder_groups_terms():
    ladder = cmbs_maturity_ladder(sample_cmbs_loans())
    assert ladder.loan_count.sum() == len(sample_cmbs_loans())


def test_cmbs_loan_tape_rejects_duplicate_columns_and_booleans():
    d=sample_cmbs_loans(); d["balance"]=True
    with pytest.raises(ValueError): validate_cmbs_loans(d)
    duplicate=pd.DataFrame([[ "L1","Office",100,0.05,60,120,200,10,0.01,0.6,0.1,101 ]],columns=["loan_id","property_type","balance","coupon","term_months","amortization_months","property_value","annual_noi","annual_default_rate","recovery_rate","maturity_default_rate","balance"])
    with pytest.raises(ValueError): validate_cmbs_loans(duplicate)


def test_cmbs_loan_terms_must_be_whole_and_consistent():
    d=sample_cmbs_loans(); d["term_months"]=d["term_months"].astype(object); d.loc[0,"term_months"]=12.5
    with pytest.raises(ValueError): validate_cmbs_loans(d)
    d=sample_cmbs_loans(); d.loc[0,"term_months"]=400
    with pytest.raises(ValueError): validate_cmbs_loans(d)


def test_cmbs_projection_rejects_boolean_and_fractional_horizon():
    d=sample_cmbs_loans()
    with pytest.raises(ValueError): project_cmbs_pool(d,months=True)
    with pytest.raises(ValueError): project_cmbs_pool(d,months=12.5)
    with pytest.raises(ValueError): project_cmbs_pool(d,noi_stress=True)


def test_cmbs_waterfall_rejects_bad_pool_and_tranche_values():
    d=sample_cmbs_loans(); pool=project_cmbs_pool(d,months=2); total=float(pool.opening_balance.iloc[0])
    bad=tranche_stack(total); bad["coupon"]=bad["coupon"].astype(object); bad.loc[0,"coupon"]=True
    with pytest.raises(ValueError): run_cmbs_tranche_waterfall(pool,bad)
    bad_pool=pool.copy(); bad_pool["interest"]=bad_pool["interest"].astype(object); bad_pool.loc[0,"interest"]=True
    with pytest.raises(ValueError): run_cmbs_tranche_waterfall(bad_pool,tranche_stack(total))


def test_cmbs_waterfall_rejects_duplicate_pool_months():
    d=sample_cmbs_loans(); pool=project_cmbs_pool(d,months=2); pool.loc[1,"month"]=pool.loc[0,"month"]
    with pytest.raises(ValueError): run_cmbs_tranche_waterfall(pool,tranche_stack(float(pool.opening_balance.iloc[0])))
