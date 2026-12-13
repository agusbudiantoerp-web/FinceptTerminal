from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri


REQUIRED = {"obligor_id", "sector", "rating", "ead", "pd", "lgd", "spread_bps", "spread_duration"}


def validate_credit_exposures(exposures):
    frame = pd.DataFrame(exposures).copy()
    if frame.columns.has_duplicates:
        raise ValueError("Credit exposure columns must be unique.")
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError("Credit exposure data missing: " + ", ".join(sorted(missing)))
    numeric = ["ead", "pd", "lgd", "spread_bps", "spread_duration"]
    if frame[numeric].apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_)))).any().any():
        raise ValueError("Credit numeric fields must not contain boolean values.")
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    if frame[numeric].isna().any().any() or not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Credit numeric fields must be finite.")
    for col in ["obligor_id", "sector", "rating"]:
        frame[col] = frame[col].astype(str).str.strip()
        if frame[col].eq("").any():
            raise ValueError(f"{col} cannot be empty.")
    if frame.obligor_id.duplicated().any():
        raise ValueError("obligor_id must be unique; aggregate facilities to obligor level first.")
    if (frame.ead <= 0).any() or ((frame.pd < 0) | (frame.pd > 1)).any() or ((frame.lgd < 0) | (frame.lgd > 1)).any():
        raise ValueError("EAD must be positive and PD/LGD must be between 0 and 1.")
    if (frame.spread_bps < 0).any() or (frame.spread_duration < 0).any():
        raise ValueError("Spread and spread duration cannot be negative.")
    with np.errstate(over="ignore", invalid="ignore"):
        frame["expected_loss"] = frame.ead * frame.pd * frame.lgd
        frame["spread_dv01"] = frame.ead * frame.spread_duration * 1e-4
        frame["spread_value_change_100bp"] = -frame.ead * frame.spread_duration * 0.01
        frame["risk_weighted_exposure_proxy"] = frame.ead * frame.pd * frame.lgd
    derived = frame[["expected_loss", "spread_dv01", "spread_value_change_100bp", "risk_weighted_exposure_proxy"]].to_numpy(dtype=float)
    if not np.isfinite(derived).all():
        raise ValueError("Derived credit exposure metrics overflowed; check EAD and duration magnitudes.")
    return frame


def _concentration(frame, column):
    grouped = frame.groupby(column, dropna=False).agg(
        ead=("ead", "sum"), expected_loss=("expected_loss", "sum"), obligors=("obligor_id", "count")
    ).reset_index()
    total = float(frame.ead.sum())
    total_expected_loss = float(frame.expected_loss.sum())
    aggregates = grouped[["ead", "expected_loss"]].to_numpy(dtype=float)
    if not np.isfinite([total, total_expected_loss]).all() or not np.isfinite(aggregates).all() or total <= 0:
        raise ValueError("Credit concentration aggregation overflowed.")
    grouped["ead_weight"] = grouped.ead / total
    grouped["expected_loss_weight"] = np.where(total_expected_loss > 0,
                                                 grouped.expected_loss / total_expected_loss, 0.0)
    grouped = grouped.sort_values("ead", ascending=False).reset_index(drop=True)
    return grouped


def analyze_credit_portfolio(exposures, pd_multiplier=1.0, lgd_uplift=0.0, spread_shock_bps=100.0,
                             default_correlation=0.15, simulations=20000, seed=42):
    frame = validate_credit_exposures(exposures)
    raw_parameters = (pd_multiplier, lgd_uplift, default_correlation, spread_shock_bps)
    if any(isinstance(value, (bool, np.bool_)) for value in raw_parameters):
        raise ValueError("Stress parameters must be numeric, not boolean.")
    try:
        multiplier, uplift, rho, spread_shock = map(float, raw_parameters)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Stress parameters must be numeric.") from exc
    if not np.isfinite([multiplier, uplift, rho, spread_shock]).all():
        raise ValueError("Stress parameters must be finite.")
    if multiplier < 0 or uplift < 0 or rho < 0 or rho >= 1 or spread_shock < 0:
        raise ValueError("PD multiplier/uplift/spread shock must be non-negative and correlation in [0,1).")
    if isinstance(simulations, (bool, np.bool_)) or not isinstance(simulations, (int, np.integer)) or not 1000 <= simulations <= 500000:
        raise ValueError("Simulation count must be a whole number between 1,000 and 500,000.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Simulation seed must be a non-negative whole number.")
    stressed_pd = np.clip(frame.pd.to_numpy(dtype=float) * multiplier, 0.0, 1.0)
    stressed_lgd = np.clip(frame.lgd.to_numpy(dtype=float) + uplift, 0.0, 1.0)
    ead = frame.ead.to_numpy(dtype=float)
    loss_severity = ead * stressed_lgd
    with np.errstate(over="ignore", invalid="ignore"):
        stressed_expected_loss = float(np.sum(loss_severity * stressed_pd))
        base_expected_loss = float(frame.expected_loss.sum())
    if not np.isfinite(loss_severity).all() or not np.isfinite([stressed_expected_loss, base_expected_loss]).all():
        raise ValueError("Credit expected-loss aggregation overflowed.")
    rng = np.random.default_rng(int(seed))
    common = rng.standard_normal((int(simulations), 1))
    idio = rng.standard_normal((int(simulations), len(frame)))
    latent = np.sqrt(rho) * common + np.sqrt(1.0 - rho) * idio
    thresholds = np.where(stressed_pd > 0, ndtri(np.clip(stressed_pd, 1e-12, 1-1e-12)), -np.inf)
    defaults = latent < thresholds.reshape(1, -1)
    with np.errstate(over="ignore", invalid="ignore"):
        losses = defaults @ loss_severity
    if not np.isfinite(losses).all():
        raise ValueError("Simulated credit losses overflowed; reduce exposure magnitudes.")
    var_99 = float(np.quantile(losses, 0.99))
    es_99 = float(losses[losses >= var_99].mean()) if np.any(losses >= var_99) else var_99
    with np.errstate(over="ignore", invalid="ignore"):
        total_ead = float(ead.sum())
        spread_dv01 = float(frame.spread_dv01.sum())
        spread_loss = spread_dv01 * spread_shock
    if not np.isfinite([total_ead, spread_dv01, spread_loss]).all() or total_ead <= 0:
        raise ValueError("Credit portfolio totals exceed the supported numeric range.")
    shares = ead / total_ead
    hhi = float(np.sum(shares**2))
    summary = {
        "total_ead": total_ead,
        "base_expected_loss": base_expected_loss,
        "stressed_expected_loss": stressed_expected_loss,
        "base_expected_loss_rate": base_expected_loss / total_ead,
        "stressed_expected_loss_rate": stressed_expected_loss / total_ead,
        "ead_hhi": hhi,
        "effective_obligor_count": 1.0 / hhi,
        "largest_obligor_share": float(shares.max()),
        "spread_dv01": spread_dv01,
        "spread_shock_bps": spread_shock,
        "spread_mark_to_market_loss_approx": spread_loss,
        "simulated_loss_var_99": var_99,
        "simulated_loss_es_99": es_99,
        "simulation_count": int(simulations),
        "default_correlation_assumption": rho,
        "simulation_seed": int(seed),
    }
    by_sector = _concentration(frame, "sector")
    by_rating = _concentration(frame, "rating")
    obligors = frame[["obligor_id", "sector", "rating", "ead", "pd", "lgd", "expected_loss",
                      "spread_bps", "spread_duration", "spread_dv01"]].copy()
    obligors["stressed_pd"] = stressed_pd
    obligors["stressed_lgd"] = stressed_lgd
    obligors["stressed_expected_loss"] = loss_severity * stressed_pd
    return obligors, by_sector, by_rating, summary


def analyze_rating_migrations(migrations):
    frame = pd.DataFrame(migrations).copy()
    required = {"from_rating", "to_rating", "count"}
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("Migration data must be non-empty with unique columns.")
    if not required.issubset(frame.columns):
        raise ValueError("Migration data requires from_rating, to_rating and count.")
    if frame[["count"]].apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_)))).any().any():
        raise ValueError("Migration counts must be numeric, not boolean.")
    frame["count"] = pd.to_numeric(frame["count"], errors="coerce")
    if frame["count"].isna().any() or not np.isfinite(frame["count"]).all() or (frame["count"] < 0).any():
        raise ValueError("Migration counts must be finite and non-negative.")
    if frame[["from_rating", "to_rating"]].astype(str).apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Rating labels cannot be empty.")
    frame["from_rating"] = frame["from_rating"].astype(str).str.strip()
    frame["to_rating"] = frame["to_rating"].astype(str).str.strip()
    if frame[["from_rating", "to_rating"]].eq("").any().any():
        raise ValueError("Rating labels cannot be empty.")
    matrix = frame.pivot_table(index="from_rating", columns="to_rating", values="count",
                               aggfunc="sum", fill_value=0.0)
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Rating migration count aggregation overflowed.")
    row_totals = matrix.sum(axis=1)
    if not np.isfinite(row_totals.to_numpy(dtype=float)).all():
        raise ValueError("Rating migration count aggregation overflowed.")
    probabilities = matrix.div(row_totals.replace(0, np.nan), axis=0)
    return matrix, probabilities


def migration_implied_credit_loss(exposures, transition_probabilities, rating_pd_by_rating,
                                  horizon_years=5, default_rating="D"):
    """Project obligor rating-state probabilities and migration-implied cumulative default loss."""
    frame = validate_credit_exposures(exposures)
    matrix = pd.DataFrame(transition_probabilities).copy()
    if matrix.empty or matrix.index.has_duplicates or matrix.columns.has_duplicates:
        raise ValueError("Transition probability matrix must be non-empty with unique rating labels.")
    matrix.index = matrix.index.astype(str).str.strip()
    matrix.columns = matrix.columns.astype(str).str.strip()
    if (matrix.index == "").any() or (matrix.columns == "").any():
        raise ValueError("Transition matrix rating labels cannot be empty.")
    pd_rating_labels = [str(key).strip() for key in rating_pd_by_rating] if isinstance(rating_pd_by_rating, dict) else []
    states = list(dict.fromkeys(list(matrix.index) + list(matrix.columns) + [str(default_rating)] + pd_rating_labels))
    matrix = matrix.reindex(index=states, columns=states, fill_value=0.0)
    matrix = matrix.apply(pd.to_numeric, errors="coerce")
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Transition probabilities must be finite and non-negative.")
    totals = matrix.sum(axis=1)
    non_default = [state for state in states if state != str(default_rating)]
    if (totals.loc[non_default] <= 0).any():
        raise ValueError("Every non-default rating row needs positive non-default migration weights.")
    matrix.loc[non_default] = matrix.loc[non_default].div(totals.loc[non_default], axis=0)
    matrix.loc[str(default_rating)] = 0.0
    matrix.loc[str(default_rating), str(default_rating)] = 1.0
    if isinstance(horizon_years, (bool, np.bool_)) or not isinstance(horizon_years, (int, np.integer)):
        raise ValueError("Projection horizon must be a whole number from 1 to 30 years.")
    horizon = int(horizon_years)
    if horizon < 1 or horizon > 30:
        raise ValueError("Projection horizon must be a whole number from 1 to 30 years.")
    if not isinstance(rating_pd_by_rating, dict) or not rating_pd_by_rating:
        raise ValueError("Rating PD assumptions must be a non-empty mapping.")
    pd_map = {str(k).strip(): _probability(v, f"PD for rating {k}") for k, v in rating_pd_by_rating.items()}
    if any(not key for key in pd_map):
        raise ValueError("Rating PD assumption labels cannot be empty.")
    missing_pd = set(non_default) - set(pd_map)
    if missing_pd:
        raise ValueError("Missing rating PD assumptions: " + ", ".join(sorted(missing_pd)))
    if not set(frame.rating).issubset(set(states)):
        raise ValueError("Every obligor rating must exist in the transition matrix.")
    # Calibrate each non-default row to its supplied annual PD while preserving
    # the relative mix of non-default rating migrations observed in the matrix.
    for state in non_default:
        target_pd = pd_map[state]
        destinations = [destination for destination in states if destination != str(default_rating)]
        row = matrix.loc[state, destinations].to_numpy(dtype=float)
        non_default_total = float(row.sum())
        if target_pd < 1.0 and non_default_total <= 0:
            raise ValueError(f"Rating {state} needs non-default migration weights to calibrate its PD.")
        matrix.loc[state, destinations] = (
            row / non_default_total * (1.0 - target_pd) if non_default_total > 0 else 0.0
        )
        matrix.loc[state, str(default_rating)] = target_pd
    transition = matrix.to_numpy(dtype=float)
    state_index = {state: i for i, state in enumerate(states)}
    default_idx = state_index[str(default_rating)]
    rows = []
    for obligor in frame.to_dict("records"):
        distribution = np.zeros(len(states), dtype=float)
        distribution[state_index[obligor["rating"]]] = 1.0
        previous_default = 0.0
        for year in range(1, horizon + 1):
            distribution = distribution @ transition
            cumulative_default = float(distribution[default_idx])
            incremental_default = max(0.0, cumulative_default - previous_default)
            rows.append({
                "obligor_id": obligor["obligor_id"], "rating": obligor["rating"],
                "horizon_year": year, "cumulative_default_probability": cumulative_default,
                "incremental_default_probability": incremental_default,
                "migration_implied_expected_loss": float(obligor["ead"] * obligor["lgd"] * cumulative_default),
            })
            previous_default = cumulative_default
    result = pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Migration-implied credit loss projection is not finite.")
    return result, matrix


def _probability(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be numeric, not boolean.")
    try:
        probability = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be numeric.")
    if not np.isfinite(probability) or probability < 0 or probability > 1:
        raise ValueError(f"{label} must be between 0 and 1.")
    return probability
