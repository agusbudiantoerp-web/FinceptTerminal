import pandas as pd
import pytest

from securitization_abs_analytics import sample_abs_assets, validate_assets, validate_tranches, run_abs_waterfall, abs_tranche_summary


def stack(total):
    return pd.DataFrame([
        ["A", 1, total*.70, .05],
        ["B", 2, total*.15, .08],
        ["Equity", 3, total*.05, 0.0],
    ], columns=["tranche", "seniority", "initial_balance", "coupon"])


def test_sample_assets_validate():
    assets = validate_assets(sample_abs_assets())
    assert assets.asset_id.is_unique and assets.balance.sum() > 0


def test_invalid_assets_rejected():
    d = sample_abs_assets()
    d.loc[0, "annual_default_rate"] = 1.2
    with pytest.raises(ValueError):
        validate_assets(d)


def test_tranche_stack_must_fit_pool():
    assets = sample_abs_assets()
    with pytest.raises(ValueError):
        validate_tranches(stack(assets.balance.sum()*2), assets.balance.sum())


def test_abs_waterfall_and_summary():
    assets = sample_abs_assets()
    pool, cash, _ = run_abs_waterfall(assets, stack(assets.balance.sum()), years=6)
    assert len(pool) == 6
    assert (pool.reserve_closing >= 0).all()
    assert (cash.loss_allocated >= 0).all()
    summary = abs_tranche_summary(cash)
    assert set(summary.tranche) == {"A", "B", "Equity"}
    assert (summary.WAL_years.dropna() >= 1).all()


def test_losses_allocated_equity_first():
    assets = sample_abs_assets()
    stressed = assets.copy()
    stressed["annual_default_rate"] = .75
    stressed["recovery_rate"] = 0.0
    _, cash, _ = run_abs_waterfall(stressed, stack(assets.balance.sum()), years=1)
    by = cash.set_index("tranche")
    # Losses exceed the equity and B balances in this stress. The correct
    # reverse-seniority allocation exhausts Equity, then B, then A.
    assert by.loc["Equity", "loss_allocated"] == pytest.approx(assets.balance.sum() * .05)
    assert by.loc["B", "loss_allocated"] == pytest.approx(assets.balance.sum() * .15)
    assert by.loc["A", "loss_allocated"] > by.loc["B", "loss_allocated"]


def test_invalid_stress_rejected():
    assets = sample_abs_assets()
    with pytest.raises(ValueError):
        run_abs_waterfall(assets, stack(assets.balance.sum()), recovery_haircut=1.1)


def test_assets_reject_duplicate_columns_and_boolean_numeric_values():
    d=sample_abs_assets()
    d["balance"]=True
    with pytest.raises(ValueError): validate_assets(d)
    duplicate=pd.DataFrame([[ "A",1,.1,.01,.5,.1,2,3 ]],columns=["asset_id","balance","coupon","annual_default_rate","recovery_rate","annual_prepayment_rate","maturity_years","balance"])
    with pytest.raises(ValueError): validate_assets(duplicate)


def test_tranches_reject_boolean_and_overflowing_stack():
    assets=sample_abs_assets(); total=assets.balance.sum()
    d=stack(total); d["coupon"]=d["coupon"].astype(object); d.loc[0,"coupon"]=True
    with pytest.raises(ValueError): validate_tranches(d,total)
    d=stack(total); d.loc[0,"initial_balance"]=1e308; d.loc[1,"initial_balance"]=1e308
    with pytest.raises(ValueError): validate_tranches(d,1e308)


def test_waterfall_rejects_boolean_and_fractional_horizon():
    assets=sample_abs_assets(); tr=stack(assets.balance.sum())
    with pytest.raises(ValueError): run_abs_waterfall(assets,tr,years=True)
    with pytest.raises(ValueError): run_abs_waterfall(assets,tr,years=2.5)
    with pytest.raises(ValueError): run_abs_waterfall(assets,tr,default_multiplier=True)


def test_abs_summary_rejects_bad_cashflow_frame_and_detects_overflow():
    with pytest.raises(ValueError): abs_tranche_summary(pd.DataFrame({"tranche":["A"],"year":[1],"principal_paid":[True],"loss_allocated":[0],"closing_balance":[1],"interest_paid":[0],"interest_shortfall":[0]}))
    huge=pd.DataFrame([{"tranche":"A","year":1,"principal_paid":1e308,"loss_allocated":0,"closing_balance":1,"interest_paid":0,"interest_shortfall":0},{"tranche":"A","year":2,"principal_paid":1e308,"loss_allocated":0,"closing_balance":1,"interest_paid":0,"interest_shortfall":0}])
    with pytest.raises(ValueError): abs_tranche_summary(huge)
