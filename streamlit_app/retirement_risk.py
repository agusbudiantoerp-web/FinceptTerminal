"""Reproducible Monte Carlo retirement accumulation and goal-risk analytics."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def simulate_retirement_outcomes(
    current_age: float,
    retirement_age: float,
    current_savings: float,
    annual_contribution: float,
    expected_return: float = 0.07,
    annual_volatility: float = 0.12,
    inflation: float = 0.03,
    annual_fee: float = 0.005,
    contribution_growth: float = 0.0,
    target_real_value: float = 0.0,
    simulations: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate annual lognormal gross returns, year-end contributions and fee drag.

    expected_return is the arithmetic annual expected return before fees. Contributions
    are paid at year-end and grow by contribution_growth. Values are nominal at retirement;
    real values are expressed in today's currency. This is a scenario model, not a forecast.
    """
    values = [current_age, retirement_age, current_savings, annual_contribution,
              expected_return, annual_volatility, inflation, annual_fee,
              contribution_growth, target_real_value]
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("All model inputs must be finite numbers.")
    if not 0 <= current_age < retirement_age <= 120:
        raise ValueError("Require 0 <= current age < retirement age <= 120.")
    if current_savings < 0 or annual_contribution < 0 or target_real_value < 0:
        raise ValueError("Savings, contributions and target must be non-negative.")
    if not -0.99 < expected_return < 3.0:
        raise ValueError("Expected return must be between -99% and 300%.")
    if not 0 <= annual_volatility <= 3.0:
        raise ValueError("Annual volatility must be between 0% and 300%.")
    if not -0.5 < inflation < 1.0 or not 0 <= annual_fee < 1.0:
        raise ValueError("Inflation must be between -50% and 100%; fee between 0% and 100%.")
    if not -0.5 < contribution_growth < 1.0:
        raise ValueError("Contribution growth must be between -50% and 100%.")
    if not isinstance(simulations, int) or not 100 <= simulations <= 200000:
        raise ValueError("Simulations must be an integer between 100 and 200,000.")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")

    years = int(math.ceil(retirement_age - current_age))
    net_mean = expected_return - annual_fee
    if net_mean <= -1.0:
        raise ValueError("Expected return less fees must exceed -100%.")
    sigma_log = math.sqrt(math.log1p((annual_volatility / (1.0 + net_mean)) ** 2))
    mu_log = math.log1p(net_mean) - 0.5 * sigma_log ** 2
    rng = np.random.default_rng(seed)
    balances = np.full(simulations, float(current_savings), dtype=np.float64)
    annual_contribution_now = float(annual_contribution)
    yearly = []
    for year in range(1, years + 1):
        gross_returns = rng.lognormal(mean=mu_log, sigma=sigma_log, size=simulations)
        balances = balances * gross_returns + annual_contribution_now
        annual_contribution_now *= 1.0 + contribution_growth
        if not np.isfinite(balances).all():
            raise ValueError("Simulation overflow; reduce horizon, return or volatility assumptions.")
        real_balances = balances / ((1.0 + inflation) ** year)
        yearly.append({
            "year": year,
            "nominal_p10": float(np.percentile(balances, 10)),
            "nominal_p50": float(np.percentile(balances, 50)),
            "nominal_p90": float(np.percentile(balances, 90)),
            "real_p10": float(np.percentile(real_balances, 10)),
            "real_p50": float(np.percentile(real_balances, 50)),
            "real_p90": float(np.percentile(real_balances, 90)),
        })

    def pct(q: float) -> float:
        return float(np.percentile(balances, q))

    real = balances / ((1.0 + inflation) ** years)
    target_probability = float(np.mean(real >= target_real_value)) if target_real_value > 0 else None
    return {
        "years_to_retirement": years,
        "simulations": simulations,
        "seed": seed,
        "nominal_percentiles": {"p5": pct(5), "p10": pct(10), "p25": pct(25),
                                "p50": pct(50), "p75": pct(75), "p90": pct(90), "p95": pct(95)},
        "real_percentiles_today_currency": {
            f"p{q}": float(np.percentile(real, q)) for q in (5, 10, 25, 50, 75, 90, 95)
        },
        "probability_meeting_real_target": target_probability,
        "monthly_income_p50_today_currency_4pct_rule": float(np.median(real) * 0.04 / 12),
        "yearly_percentiles": yearly,
        "assumptions": {
            "return": "lognormal annual gross return calibrated to arithmetic mean before fees",
            "contributions": "year-end deposits, increased annually by contribution_growth",
            "fee": "annual fee subtracted from arithmetic expected return",
            "inflation": "used to express retirement balances in today's currency",
            "withdrawal_rule": "4% of median real balance; illustrative, not a safe-withdrawal guarantee",
            "not_a_forecast": True,
        },
    }
