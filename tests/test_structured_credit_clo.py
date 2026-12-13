import pandas as pd
import pytest

from structured_credit_clo import sample_collateral, run_clo_waterfall, tranche_summary, validate_collateral


def stack(total):
    return pd.DataFrame([
        ["A",1,total*.70,.05,1.2,1.1],
        ["B",2,total*.15,.08,1.2,1.1],
        ["Equity",3,total*.05,.12,1.2,1.1],
    ],columns=["tranche","seniority","initial_balance","coupon","oc_test_min","ic_test_min"])


def test_sample_collateral_validates():
    d=validate_collateral(sample_collateral())
    assert d.balance.sum()>0 and d.loan_id.is_unique


def test_missing_and_invalid_collateral_rejected():
    with pytest.raises(ValueError):
        validate_collateral(pd.DataFrame({"loan_id":["x"]}))
    d=sample_collateral(); d.loc[0,"recovery_rate"]=1.5
    with pytest.raises(ValueError):
        validate_collateral(d)


def test_waterfall_runs_and_preserves_seniority():
    loans=sample_collateral(); total=loans.balance.sum()
    pool,cash,_=run_clo_waterfall(loans,stack(total),years=5,reinvestment_years=0)
    assert len(pool)==5
    for _, year_cash in cash.groupby("year"):
        ordered=year_cash.sort_values("opening_balance", ascending=False)
        by_name=year_cash.set_index("tranche")
        if by_name.loc["B","principal_paid"] > 1e-8:
            assert by_name.loc["A","closing_balance"] <= 1e-8
        if by_name.loc["Equity","principal_paid"] > 1e-8:
            assert by_name.loc["A","closing_balance"] <= 1e-8
            assert by_name.loc["B","closing_balance"] <= 1e-8


def test_tranche_summary_wal_and_repayment():
    loans=sample_collateral(); _,cash,_=run_clo_waterfall(loans,stack(loans.balance.sum()),years=7,reinvestment_years=0)
    summary=tranche_summary(cash)
    assert (summary.WAL_years.dropna()>=1).all()
    assert (summary.principal_repaid>=0).all()


def test_invalid_capital_stack_and_stress():
    loans=sample_collateral(); bad=stack(loans.balance.sum()*2)
    with pytest.raises(ValueError):
        run_clo_waterfall(loans,bad)
    with pytest.raises(ValueError):
        run_clo_waterfall(loans,stack(loans.balance.sum()),recovery_haircut=1.5)


def test_collateral_and_tranche_numeric_fields_reject_booleans():
    loans = sample_collateral(); loans["balance"] = loans["balance"].astype(object); loans.loc[0, "balance"] = True
    with pytest.raises(ValueError, match="boolean"):
        validate_collateral(loans)
    loans = sample_collateral(); tranches = stack(loans.balance.sum()); tranches["coupon"] = tranches["coupon"].astype(object); tranches.loc[0, "coupon"] = True
    with pytest.raises(ValueError, match="boolean"):
        run_clo_waterfall(loans, tranches)


def test_clo_rejects_boolean_horizons_and_nonfinite_stress():
    loans = sample_collateral(); tranches = stack(loans.balance.sum())
    with pytest.raises(ValueError, match="whole numbers"):
        run_clo_waterfall(loans, tranches, years=True)
    with pytest.raises(ValueError, match="non-finite"):
        run_clo_waterfall(loans, tranches, annual_expenses=float("inf"))
