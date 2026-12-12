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
    assert by.loc["Equity", "loss_allocated"] >= by.loc["B", "loss_allocated"]
    assert by.loc["B", "loss_allocated"] >= by.loc["A", "loss_allocated"]


def test_invalid_stress_rejected():
    assets = sample_abs_assets()
    with pytest.raises(ValueError):
        run_abs_waterfall(assets, stack(assets.balance.sum()), recovery_haircut=1.1)
