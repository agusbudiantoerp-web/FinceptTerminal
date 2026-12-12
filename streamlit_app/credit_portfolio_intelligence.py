from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri


REQUIRED = {"obligor_id", "sector", "rating", "ead", "pd", "lgd", "spread_bps", "spread_duration"}


def validate_credit_exposures(exposures):
    frame = pd.DataFrame(exposures).copy()
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError("Credit exposure data missing: " + ", ".join(sorted(missing)))
    numeric = ["ead", "pd", "lgd", "spread_bps", "spread_duration"]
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
    frame["expected_loss"] = frame.ead * frame.pd * frame.lgd
    frame["spread_dv01"] = frame.ead * frame.spread_duration * 1e-4
    frame["spread_value_change_100bp"] = -frame.ead * frame.spread_duration * 0.01
    frame["risk_weighted_exposure_proxy"] = frame.ead * frame.pd * frame.lgd
    return frame


def _concentration(frame, column):
    grouped = frame.groupby(column, dropna=False).agg(
        ead=("ead", "sum"), expected_loss=("expected_loss", "sum"), obligors=("obligor_id", "count")
    ).reset_index()
    total = float(frame.ead.sum())
    grouped["ead_weight"] = grouped.ead / total
    grouped["expected_loss_weight"] = np.where(frame.expected_loss.sum() > 0,
                                                 grouped.expected_loss / frame.expected_loss.sum(), 0.0)
    grouped = grouped.sort_values("ead", ascending=False).reset_index(drop=True)
    return grouped


def analyze_credit_portfolio(exposures, pd_multiplier=1.0, lgd_uplift=0.0, spread_shock_bps=100.0,
                             default_correlation=0.15, simulations=20000, seed=42):
    frame = validate_credit_exposures(exposures)
    multiplier = float(pd_multiplier)
    uplift = float(lgd_uplift)
    rho = float(default_correlation)
    spread_shock = float(spread_shock_bps)
    if not np.isfinite([multiplier, uplift, rho, spread_shock]).all():
        raise ValueError("Stress parameters must be finite.")
    if multiplier < 0 or uplift < 0 or rho < 0 or rho >= 1 or spread_shock < 0:
        raise ValueError("PD multiplier/uplift/spread shock must be non-negative and correlation in [0,1).")
    if int(simulations) < 1000 or int(simulations) > 500000:
        raise ValueError("Simulation count must be between 1,000 and 500,000.")
    stressed_pd = np.clip(frame.pd.to_numpy(dtype=float) * multiplier, 0.0, 1.0)
    stressed_lgd = np.clip(frame.lgd.to_numpy(dtype=float) + uplift, 0.0, 1.0)
    ead = frame.ead.to_numpy(dtype=float)
    loss_severity = ead * stressed_lgd
    stressed_expected_loss = float(np.sum(loss_severity * stressed_pd))
    base_expected_loss = float(frame.expected_loss.sum())
    rng = np.random.default_rng(int(seed))
    common = rng.standard_normal((int(simulations), 1))
    idio = rng.standard_normal((int(simulations), len(frame)))
    latent = np.sqrt(rho) * common + np.sqrt(1.0 - rho) * idio
    thresholds = np.where(stressed_pd > 0, ndtri(np.clip(stressed_pd, 1e-12, 1-1e-12)), -np.inf)
    defaults = latent < thresholds.reshape(1, -1)
    losses = defaults @ loss_severity
    var_99 = float(np.quantile(losses, 0.99))
    es_99 = float(losses[losses >= var_99].mean()) if np.any(losses >= var_99) else var_99
    total_ead = float(ead.sum())
    shares = ead / total_ead
    hhi = float(np.sum(shares**2))
    spread_dv01 = float(frame.spread_dv01.sum())
    spread_loss = spread_dv01 * spread_shock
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
    if not required.issubset(frame.columns):
        raise ValueError("Migration data requires from_rating, to_rating and count.")
    frame["count"] = pd.to_numeric(frame["count"], errors="coerce")
    if frame["count"].isna().any() or not np.isfinite(frame["count"]).all() or (frame["count"] < 0).any():
        raise ValueError("Migration counts must be finite and non-negative.")
    if frame[["from_rating", "to_rating"]].astype(str).apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Rating labels cannot be empty.")
    matrix = frame.pivot_table(index="from_rating", columns="to_rating", values="count",
                               aggfunc="sum", fill_value=0.0)
    row_totals = matrix.sum(axis=1)
    probabilities = matrix.div(row_totals.replace(0, np.nan), axis=0)
    return matrix, probabilities
