import pandas as pd
import pytest

from mbs_analytics import (sample_mortgage_pool, validate_mortgage_pool, cpr_to_smm,
                           psa_cpr, project_mortgage_pool, build_mbs_tranches, prepayment_sensitivity)


def test_sample_tape_validates():
    assert validate_mortgage_pool(sample_mortgage_pool()).loan_id.is_unique


def test_cpr_smm_conversion():
    assert cpr_to_smm(0) == 0
    assert 0 < cpr_to_smm(.06) < .06


def test_psa_ramp_and_cap():
    assert psa_cpr(1) == pytest.approx(.002)
    assert psa_cpr(30) == pytest.approx(.06)
    assert psa_cpr(60) == pytest.approx(.06)


def test_pool_projection_reconciles_balances():
    p = project_mortgage_pool(sample_mortgage_pool(), months=24, cpr=.06)
    assert (p.closing_balance >= 0).all()
    assert (p.closing_balance <= p.opening_balance + 1e-6).all()
    assert (p.gross_cashflow >= 0).all()


def test_psa_and_cpr_scenarios_differ():
    loans = sample_mortgage_pool()
    a = project_mortgage_pool(loans, months=36, prepayment_mode="CPR", cpr=.03)
    b = project_mortgage_pool(loans, months=36, prepayment_mode="PSA", psa_speed=2.0)
    assert not a.closing_balance.equals(b.closing_balance)


def test_tranche_waterfall_and_wal():
    pool = project_mortgage_pool(sample_mortgage_pool(), months=36)
    total = pool.opening_balance.iloc[0]
    tr = pd.DataFrame([["A",1,total*.75,.05],["B",2,total*.15,.07],["Equity",3,total*.05,0]],
                      columns=["tranche","seniority","initial_balance","coupon"])
    detail, summary = build_mbs_tranches(pool, tr)
    assert len(detail) == len(pool)*3
    assert (summary.ending_balance >= 0).all()
    assert (summary.loss_allocated >= 0).all()


def test_invalid_loan_inputs_rejected():
    d = sample_mortgage_pool()
    d.loc[0, "recovery_rate"] = 1.2
    with pytest.raises(ValueError):
        validate_mortgage_pool(d)


def test_extension_contraction_sensitivity():
    result = prepayment_sensitivity(sample_mortgage_pool(), months=36, base_cpr=.06)
    assert len(result) == 3
    assert result.iloc[0].ending_pool_balance >= result.iloc[2].ending_pool_balance
    assert (result.pool_WAL_years.dropna() >= 0).all()
