import numpy as np
import pandas as pd
import pytest

from credit_portfolio_intelligence import (
    analyze_credit_portfolio, analyze_rating_migrations, validate_credit_exposures,
)


DATA = pd.DataFrame([
    {"obligor_id":"A", "sector":"Energy", "rating":"BBB", "ead":1_000_000, "pd":0.02, "lgd":0.45, "spread_bps":180, "spread_duration":4.2},
    {"obligor_id":"B", "sector":"Mining", "rating":"BB", "ead":2_000_000, "pd":0.05, "lgd":0.55, "spread_bps":320, "spread_duration":3.5},
    {"obligor_id":"C", "sector":"Energy", "rating":"A", "ead":500_000, "pd":0.005, "lgd":0.35, "spread_bps":90, "spread_duration":5.0},
])


def test_expected_loss_and_spread_dv01():
    frame = validate_credit_exposures(DATA)
    assert frame.expected_loss.sum() == pytest.approx(1_000_000*.02*.45 + 2_000_000*.05*.55 + 500_000*.005*.35)
    assert frame.spread_dv01.sum() > 0


def test_portfolio_outputs_and_concentration():
    obligors, sector, rating, summary = analyze_credit_portfolio(DATA, simulations=3000)
    assert summary["total_ead"] == 3_500_000
    assert summary["base_expected_loss"] > 0
    assert set(sector.sector) == {"Energy", "Mining"}
    assert summary["effective_obligor_count"] > 1
    assert len(obligors) == 3


def test_stress_expected_loss_increases():
    summary = analyze_credit_portfolio(DATA, pd_multiplier=2.0, lgd_uplift=0.1, simulations=3000)[-1]
    assert summary["stressed_expected_loss"] > summary["base_expected_loss"]


def test_monte_carlo_reproducible():
    a = analyze_credit_portfolio(DATA, simulations=3000, seed=7)[-1]
    b = analyze_credit_portfolio(DATA, simulations=3000, seed=7)[-1]
    assert a["simulated_loss_var_99"] == b["simulated_loss_var_99"]
    assert a["simulated_loss_es_99"] == b["simulated_loss_es_99"]


def test_invalid_pd_and_duplicate_obligor_rejected():
    bad = DATA.copy()
    bad.loc[0, "pd"] = 1.2
    with pytest.raises(ValueError):
        validate_credit_exposures(bad)
    duplicate = pd.concat([DATA, DATA.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        validate_credit_exposures(duplicate)


def test_rating_transition_probabilities_sum_to_one():
    migrations = pd.DataFrame([
        {"from_rating":"A", "to_rating":"A", "count":80},
        {"from_rating":"A", "to_rating":"BBB", "count":20},
        {"from_rating":"BBB", "to_rating":"BBB", "count":70},
        {"from_rating":"BBB", "to_rating":"BB", "count":30},
    ])
    counts, probs = analyze_rating_migrations(migrations)
    assert probs.loc["A"].sum() == pytest.approx(1.0)
    assert probs.loc["BBB"].sum() == pytest.approx(1.0)


def test_credit_inputs_reject_boolean_values_and_fractional_simulations():
    bad = DATA.copy()
    bad["ead"] = bad["ead"].astype(object)
    bad.loc[0, "ead"] = True
    with pytest.raises(ValueError, match="boolean"):
        validate_credit_exposures(bad)
    with pytest.raises(ValueError, match="whole number"):
        analyze_credit_portfolio(DATA, simulations=1000.5)
    with pytest.raises(ValueError, match="seed"):
        analyze_credit_portfolio(DATA, simulations=1000, seed=True)
    with pytest.raises(ValueError, match="boolean"):
        analyze_credit_portfolio(DATA, pd_multiplier=True, simulations=1000)


def test_credit_concentration_aggregation_overflow_is_rejected():
    bad = DATA.copy()
    bad["ead"] = [1e308, 1e308, 1e308]
    with pytest.raises(ValueError, match="overflowed|numeric range"):
        analyze_credit_portfolio(bad, simulations=1000)


def test_migration_counts_and_horizon_reject_booleans():
    with pytest.raises(ValueError, match="boolean"):
        analyze_rating_migrations(pd.DataFrame([
            {"from_rating":"A","to_rating":"A","count":True}
        ]))
    from credit_portfolio_intelligence import migration_implied_credit_loss
    migrations = pd.DataFrame([
        {"from_rating":"BBB","to_rating":"BBB","count":90},
        {"from_rating":"BBB","to_rating":"D","count":10},
    ])
    _, probs = analyze_rating_migrations(migrations)
    with pytest.raises(ValueError, match="whole number"):
        migration_implied_credit_loss(DATA, probs, {"BBB":0.01,"BB":0.04,"A":0.002}, horizon_years=True)



def test_migration_projection_calibrates_to_supplied_annual_rating_pd():
    from credit_portfolio_intelligence import migration_implied_credit_loss

    exposure = DATA.iloc[[0]].copy()
    migrations = pd.DataFrame([
        {"from_rating": "BBB", "to_rating": "BBB", "count": 90},
        {"from_rating": "BBB", "to_rating": "D", "count": 10},
    ])
    _, probabilities = analyze_rating_migrations(migrations)
    projection, calibrated = migration_implied_credit_loss(
        exposure, probabilities, {"BBB": 0.20}, horizon_years=1
    )
    assert calibrated.loc["BBB", "D"] == pytest.approx(0.20)
    assert calibrated.loc["BBB"].sum() == pytest.approx(1.0)
    assert projection.iloc[0].cumulative_default_probability == pytest.approx(0.20)
    assert projection.iloc[0].migration_implied_expected_loss == pytest.approx(
        exposure.iloc[0].ead * exposure.iloc[0].lgd * 0.20
    )


def test_migration_projection_rejects_missing_nondefault_migration_weights():
    from credit_portfolio_intelligence import migration_implied_credit_loss

    exposure = DATA.iloc[[0]].copy()
    transition = pd.DataFrame([[1.0]], index=["D"], columns=["D"])
    with pytest.raises(ValueError, match="non-default migration weights"):
        migration_implied_credit_loss(
            exposure, transition, {"BBB": 0.02}, horizon_years=1
        )


def test_migration_data_rejects_empty_and_duplicate_columns():
    with pytest.raises(ValueError, match="non-empty"):
        analyze_rating_migrations(pd.DataFrame(columns=["from_rating", "to_rating", "count"]))
    duplicate_columns = pd.DataFrame(
        [["A", "A", 10, 11]], columns=["from_rating", "to_rating", "count", "count"]
    )
    with pytest.raises(ValueError, match="unique columns"):
        analyze_rating_migrations(duplicate_columns)
    boolean_count = pd.DataFrame([{"from_rating": "A", "to_rating": "A", "count": True}])
    with pytest.raises(ValueError, match="boolean"):
        analyze_rating_migrations(boolean_count)
