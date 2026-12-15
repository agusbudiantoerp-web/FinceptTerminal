from __future__ import annotations

import numpy as np
import pandas as pd


TRADE_REQUIRED = {
    "trade_id", "counterparty", "netting_set", "mtm",
    "collateral_received", "collateral_posted", "threshold",
    "independent_amount", "minimum_transfer_amount", "pfe_addon",
}
PROFILE_REQUIRED = {
    "counterparty", "netting_set", "year", "ee", "ene",
    "discount_factor", "marginal_pd", "own_marginal_pd", "counterparty_lgd",
    "own_lgd", "funding_spread_bps",
}


def _numeric(frame, columns, label):
    frame = frame.copy()
    if frame.columns.has_duplicates:
        raise ValueError(f"{label} columns must be unique.")
    if frame[columns].apply(lambda col: col.map(lambda value: isinstance(value, (bool, np.bool_)))).any().any():
        raise ValueError(f"{label} numeric inputs must not contain boolean values.")
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="coerce")
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} numeric inputs must be finite.")
    return frame


def calculate_netting_exposure(trades, pfe_multiplier=2.33):
    """Aggregate trades by enforceable netting set and apply collateral terms once."""
    frame = pd.DataFrame(trades).copy()
    if frame.columns.has_duplicates:
        raise ValueError("Trade unique columns are required.")
    missing = TRADE_REQUIRED - set(frame.columns)
    if missing:
        raise ValueError("Trade file missing: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("At least one trade is required.")
    for col in ("trade_id", "counterparty", "netting_set"):
        frame[col] = frame[col].astype(str).str.strip()
        if frame[col].eq("").any():
            raise ValueError(f"{col} cannot be empty.")
    if frame.trade_id.duplicated().any():
        raise ValueError("trade_id must be unique.")
    numeric = ["mtm", "collateral_received", "collateral_posted", "threshold",
               "independent_amount", "minimum_transfer_amount", "pfe_addon"]
    frame = _numeric(frame, numeric, "Trade")
    if (frame[["collateral_received", "collateral_posted", "threshold",
               "independent_amount", "minimum_transfer_amount", "pfe_addon"]] < 0).any().any():
        raise ValueError("Collateral, thresholds, independent amounts, MTA and PFE add-ons cannot be negative.")
    if isinstance(pfe_multiplier, (bool, np.bool_)):
        raise ValueError("PFE multiplier must be numeric, not boolean.")
    try:
        multiplier = float(pfe_multiplier)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("PFE multiplier must be numeric.") from exc
    if not np.isfinite(multiplier) or multiplier < 0 or multiplier > 10:
        raise ValueError("PFE multiplier must be between 0 and 10.")
    rows = []
    for (counterparty, netting_set), group in frame.groupby(["counterparty", "netting_set"], sort=True):
        terms = ["collateral_received", "collateral_posted", "threshold",
                 "independent_amount", "minimum_transfer_amount"]
        if any(group[col].nunique(dropna=False) != 1 for col in terms):
            raise ValueError(f"Collateral terms must be consistent within netting set {netting_set}.")
        mtm = float(group.mtm.sum())
        received = float(group.collateral_received.iloc[0])
        posted = float(group.collateral_posted.iloc[0])
        threshold = float(group.threshold.iloc[0])
        independent = float(group.independent_amount.iloc[0])
        mta = float(group.minimum_transfer_amount.iloc[0])
        unsecured = mtm - received + posted - threshold - independent
        exposure = max(0.0, unsecured)
        if 0 < exposure < mta:
            exposure = 0.0
        addon = float(group.pfe_addon.sum())
        rows.append({
            "counterparty": counterparty, "netting_set": netting_set,
            "trade_count": int(len(group)), "net_mtm": mtm,
            "collateral_received": received, "collateral_posted": posted,
            "threshold": threshold, "independent_amount": independent,
            "current_exposure": exposure, "pfe_addon": addon,
            "pfe_proxy": exposure + multiplier * addon,
        })
    result = pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Netting exposure output is not finite.")
    return result


def calculate_xva(exposure_profile, valuation_date=None):
    """Compute simplified unilateral CVA, DVA and funding cost from supplied EE profiles."""
    frame = pd.DataFrame(exposure_profile).copy()
    if frame.columns.has_duplicates:
        raise ValueError("Exposure profile columns must be unique.")
    missing = PROFILE_REQUIRED - set(frame.columns)
    if missing:
        raise ValueError("Exposure profile missing: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("Exposure profile cannot be empty.")
    for col in ("counterparty", "netting_set"):
        frame[col] = frame[col].astype(str).str.strip()
        if frame[col].eq("").any():
            raise ValueError(f"{col} cannot be empty.")
    numeric = ["year", "ee", "ene", "discount_factor", "marginal_pd", "own_marginal_pd",
               "counterparty_lgd", "own_lgd", "funding_spread_bps"]
    frame = _numeric(frame, numeric, "Exposure profile")
    if (frame.year.isna().any() or (frame.year <= 0).any() or
            not np.equal(frame.year.to_numpy(dtype=float), np.floor(frame.year.to_numpy(dtype=float))).all()):
        raise ValueError("Year must be a positive whole number.")
    if (frame.ee < 0).any() or (frame.ene < 0).any():
        raise ValueError("EE and ENE must be non-negative.")
    if ((frame.discount_factor <= 0) | (frame.discount_factor > 1)).any():
        raise ValueError("Discount factors must be in (0, 1].")
    for col in ("marginal_pd", "own_marginal_pd", "counterparty_lgd", "own_lgd"):
        if ((frame[col] < 0) | (frame[col] > 1)).any():
            raise ValueError(f"{col} must be between 0 and 1.")
    if (frame.funding_spread_bps < 0).any():
        raise ValueError("Funding spread cannot be negative.")
    if frame.duplicated(["counterparty", "netting_set", "year"]).any():
        raise ValueError("Exposure profile must have unique counterparty/netting_set/year rows.")
    frame = frame.sort_values(["counterparty", "netting_set", "year"]).reset_index(drop=True)
    frame["cva_contribution"] = (frame.ee * frame.discount_factor *
                                  frame.marginal_pd * frame.counterparty_lgd)
    frame["dva_contribution"] = (frame.ene * frame.discount_factor *
                                  frame.own_marginal_pd * frame.own_lgd)
    frame["fva_contribution"] = (frame.ee * frame.discount_factor *
                                  frame.funding_spread_bps / 10000.0)
    contributions = frame[["cva_contribution", "dva_contribution", "fva_contribution"]].to_numpy(dtype=float)
    if not np.isfinite(contributions).all():
        raise ValueError("XVA contribution calculation overflowed.")
    totals = contributions.sum(axis=0)
    if not np.isfinite(totals).all():
        raise ValueError("XVA aggregation overflowed.")
    net_xva = float(totals[0] - totals[1] + totals[2])
    if not np.isfinite(net_xva):
        raise ValueError("Net XVA aggregation overflowed.")
    summary = {
        "CVA": float(totals[0]),
        "DVA": float(totals[1]),
        "FVA": float(totals[2]),
        "EPE": float(frame.ee.mean()),
        "ENE": float(frame.ene.mean()),
        "Peak EE": float(frame.ee.max()),
        "Peak ENE": float(frame.ene.max()),
        "Profile Periods": int(frame.year.nunique()),
        "Net XVA (CVA-DVA+FVA)": net_xva,
    }
    return frame, summary


def wrong_way_risk_stress(exposure_profile, ee_multiplier=1.5,
                          pd_multiplier=1.5, lgd_uplift=0.05):
    """Deterministic wrong-way stress: jointly increase EE, marginal PD and LGD."""
    frame, _ = calculate_xva(exposure_profile)
    if any(isinstance(value, (bool, np.bool_)) for value in (ee_multiplier, pd_multiplier, lgd_uplift)):
        raise ValueError("Wrong-way stress assumptions must be numeric, not boolean.")
    try:
        ee_mult, pd_mult, uplift = map(float, (ee_multiplier, pd_multiplier, lgd_uplift))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Wrong-way stress assumptions must be numeric.") from exc
    if not np.isfinite([ee_mult, pd_mult, uplift]).all():
        raise ValueError("Wrong-way stress assumptions must be finite.")
    if ee_mult < 1 or pd_mult < 1 or uplift < 0 or uplift > 1:
        raise ValueError("EE/PD multipliers must be >=1 and LGD uplift in [0,1].")
    frame = _numeric(frame, ["ee", "discount_factor", "marginal_pd",
                             "counterparty_lgd"], "Wrong-way stress")
    if (frame.ee < 0).any() or ((frame.marginal_pd < 0) | (frame.marginal_pd > 1)).any():
        raise ValueError("EE must be non-negative and marginal PD in [0,1].")
    if ((frame.counterparty_lgd < 0) | (frame.counterparty_lgd > 1)).any():
        raise ValueError("Counterparty LGD must be in [0,1].")
    frame["stressed_ee"] = frame.ee * ee_mult
    frame["stressed_marginal_pd"] = np.clip(frame.marginal_pd * pd_mult, 0, 1)
    frame["stressed_lgd"] = np.clip(frame.counterparty_lgd + uplift, 0, 1)
    frame["base_cva"] = frame.ee * frame.discount_factor * frame.marginal_pd * frame.counterparty_lgd
    frame["stressed_cva"] = (frame.stressed_ee * frame.discount_factor *
                              frame.stressed_marginal_pd * frame.stressed_lgd)
    if not np.isfinite(frame[["stressed_ee", "stressed_marginal_pd", "stressed_lgd",
                              "base_cva", "stressed_cva"]].to_numpy(dtype=float)).all():
        raise ValueError("Wrong-way stress output is not finite.")
    return frame


def summarize_counterparty_exposure(netting_exposure):
    """Aggregate netting-set exposure by counterparty with transparent concentration shares."""
    frame = pd.DataFrame(netting_exposure).copy()
    required = {"counterparty", "netting_set", "current_exposure", "pfe_proxy", "net_mtm"}
    if frame.columns.has_duplicates:
        raise ValueError("Netting exposure columns must be unique.")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Netting exposure missing: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("Netting exposure cannot be empty.")
    for column in ("counterparty", "netting_set"):
        frame[column] = frame[column].astype(str).str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"{column} cannot be empty.")
    frame = _numeric(frame, ["current_exposure", "pfe_proxy", "net_mtm"], "Netting exposure")
    if (frame[["current_exposure", "pfe_proxy"]] < 0).any().any():
        raise ValueError("Current exposure and PFE proxy must be non-negative.")
    if frame.duplicated(["counterparty", "netting_set"]).any():
        raise ValueError("Each counterparty/netting_set pair must be unique.")
    result = (
        frame.groupby("counterparty", as_index=False, sort=True)
        .agg(netting_sets=("netting_set", "nunique"),
             net_mtm=("net_mtm", "sum"),
             current_exposure=("current_exposure", "sum"),
             pfe_proxy=("pfe_proxy", "sum"))
    )
    total_current = float(result.current_exposure.sum())
    total_pfe = float(result.pfe_proxy.sum())
    if not np.isfinite([total_current, total_pfe]).all():
        raise ValueError("Counterparty exposure aggregation overflowed.")
    result["current_exposure_share_pct"] = (
        result.current_exposure / total_current * 100 if total_current > 0 else 0.0
    )
    result["pfe_share_pct"] = result.pfe_proxy / total_pfe * 100 if total_pfe > 0 else 0.0
    result = result.sort_values(["pfe_proxy", "current_exposure"], ascending=False).reset_index(drop=True)
    if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Counterparty summary output is not finite.")
    return result



def evaluate_counterparty_concentration_limits(summary, limits):
    """Flag counterparty exposure/PFE share breaches against operator-defined limits (%)."""
    frame = pd.DataFrame(summary).copy()
    required = {"counterparty", "current_exposure_share_pct", "pfe_share_pct"}
    if frame.columns.has_duplicates:
        raise ValueError("Counterparty summary columns must be unique.")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Counterparty summary missing: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("Counterparty summary cannot be empty.")
    if not isinstance(limits, dict) or not limits:
        raise ValueError("At least one counterparty concentration limit is required.")
    allowed = {"current_exposure_share_pct", "pfe_share_pct"}
    unknown = set(limits) - allowed
    if unknown:
        raise ValueError("Unknown counterparty concentration limits: " + ", ".join(sorted(unknown)))
    frame = _numeric(frame, ["current_exposure_share_pct", "pfe_share_pct"], "Counterparty summary")
    if ((frame[["current_exposure_share_pct", "pfe_share_pct"]] < 0) |
            (frame[["current_exposure_share_pct", "pfe_share_pct"]] > 100)).any().any():
        raise ValueError("Counterparty concentration shares must be between 0 and 100.")
    rows = []
    labels = {
        "current_exposure_share_pct": ("Current exposure share", "current_exposure_share_pct"),
        "pfe_share_pct": ("PFE proxy share", "pfe_share_pct"),
    }
    for key, raw_limit in limits.items():
        if isinstance(raw_limit, (bool, np.bool_)):
            raise ValueError(f"Limit for {key} must be numeric, not boolean.")
        try:
            limit = float(raw_limit)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Limit for {key} must be numeric.") from exc
        if not np.isfinite(limit) or not 0 <= limit <= 100:
            raise ValueError(f"Limit for {key} must be finite and between 0 and 100 percent.")
        label, column = labels[key]
        idx = frame[column].astype(float).idxmax()
        observed = float(frame.loc[idx, column])
        headroom = limit - observed
        rows.append({
            "Metric": label, "Largest Counterparty": str(frame.loc[idx, "counterparty"]),
            "Observed %": observed, "Limit %": limit, "Headroom (pp)": headroom,
            "Status": "BREACH" if headroom < -1e-9 else "WITHIN LIMIT",
        })
    return pd.DataFrame(rows)


def xva_sensitivity_analysis(exposure_profile, multipliers=(0.5, 0.75, 1.0, 1.25, 1.5)):
    """One-factor XVA sensitivity grid; each factor is shocked independently."""
    base_profile, base_summary = calculate_xva(exposure_profile)
    if isinstance(multipliers, (str, bytes)):
        raise ValueError("Sensitivity multipliers must be a finite iterable of positive numbers.")
    try:
        shocks = list(multipliers)
    except TypeError as exc:
        raise ValueError("Sensitivity multipliers must be a finite iterable of positive numbers.") from exc
    if not shocks:
        raise ValueError("At least one sensitivity multiplier is required.")
    parsed = []
    for value in shocks:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Sensitivity multipliers must be numeric, not boolean.")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Sensitivity multipliers must be numeric.") from exc
        if not np.isfinite(number) or number <= 0 or number > 10:
            raise ValueError("Sensitivity multipliers must be finite and in (0, 10].")
        parsed.append(number)
    if len(set(parsed)) != len(parsed):
        raise ValueError("Sensitivity multipliers must be unique.")
    factors = {
        "EE": ("ee", "CVA/FVA exposure"),
        "ENE": ("ene", "DVA exposure"),
        "Counterparty PD": ("marginal_pd", "CVA default probability"),
        "Own PD": ("own_marginal_pd", "DVA default probability"),
        "Counterparty LGD": ("counterparty_lgd", "CVA loss given default"),
        "Own LGD": ("own_lgd", "DVA loss given default"),
        "Funding Spread": ("funding_spread_bps", "FVA funding spread"),
    }
    rows = []
    for factor, (column, description) in factors.items():
        for multiplier in parsed:
            scenario = base_profile.copy()
            scenario[column] = scenario[column] * multiplier
            if column in {"marginal_pd", "own_marginal_pd", "counterparty_lgd", "own_lgd"}:
                scenario[column] = scenario[column].clip(upper=1.0)
            _, summary = calculate_xva(scenario)
            net = summary["Net XVA (CVA-DVA+FVA)"]
            rows.append({
                "Factor": factor, "Description": description, "Multiplier": multiplier,
                "CVA": summary["CVA"], "DVA": summary["DVA"], "FVA": summary["FVA"],
                "Net XVA": net,
                "Change vs Base": net - base_summary["Net XVA (CVA-DVA+FVA)"],
                "Change vs Base (%)": (
                    (net / base_summary["Net XVA (CVA-DVA+FVA)"] - 1) * 100
                    if base_summary["Net XVA (CVA-DVA+FVA)"] != 0 else np.nan
                ),
            })
    result = pd.DataFrame(rows)
    numeric = result.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("XVA sensitivity output is not finite.")
    return result


def build_xva_stress_scenarios(exposure_profile):
    """Return base, moderate and severe deterministic wrong-way CVA scenarios."""
    base_profile, base_summary = calculate_xva(exposure_profile)
    scenarios = [
        ("Base", 1.0, 1.0, 0.0),
        ("Moderate wrong-way", 1.25, 1.5, 0.05),
        ("Severe wrong-way", 1.75, 2.0, 0.10),
    ]
    rows = []
    for name, ee_mult, pd_mult, lgd_uplift in scenarios:
        stressed = wrong_way_risk_stress(
            base_profile, ee_multiplier=ee_mult,
            pd_multiplier=pd_mult, lgd_uplift=lgd_uplift
        )
        total = float(stressed.stressed_cva.sum())
        if not np.isfinite(total):
            raise ValueError("XVA stress scenario aggregation overflowed.")
        rows.append({
            "scenario": name, "ee_multiplier": ee_mult,
            "pd_multiplier": pd_mult, "lgd_uplift": lgd_uplift,
            "CVA": total, "change_vs_base": total - base_summary["CVA"],
            "change_pct_vs_base": ((total / base_summary["CVA"] - 1) * 100
                                   if base_summary["CVA"] > 0 else np.nan),
        })
    return pd.DataFrame(rows)



def summarize_wrong_way_stress_attribution(stress_profile):
    """Aggregate base/stressed CVA and incremental wrong-way loss by counterparty and netting set."""
    frame = pd.DataFrame(stress_profile).copy()
    required = {
        "counterparty", "netting_set", "year", "base_cva", "stressed_cva",
        "stressed_ee", "stressed_marginal_pd", "stressed_lgd",
    }
    if frame.columns.has_duplicates:
        raise ValueError("Wrong-way stress columns must be unique.")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Wrong-way stress profile missing: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("Wrong-way stress profile cannot be empty.")
    for column in ("counterparty", "netting_set"):
        frame[column] = frame[column].astype(str).str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"{column} cannot be empty.")
    numeric = ["year", "base_cva", "stressed_cva", "stressed_ee",
               "stressed_marginal_pd", "stressed_lgd"]
    frame = _numeric(frame, numeric, "Wrong-way stress")
    if (frame.year <= 0).any() or not np.equal(
        frame.year.to_numpy(dtype=float), np.floor(frame.year.to_numpy(dtype=float))
    ).all():
        raise ValueError("Wrong-way stress year must be a positive whole number.")
    if (frame[["base_cva", "stressed_cva", "stressed_ee"]] < 0).any().any():
        raise ValueError("CVA and stressed EE values must be non-negative.")
    if ((frame[["stressed_marginal_pd", "stressed_lgd"]] < 0) |
            (frame[["stressed_marginal_pd", "stressed_lgd"]] > 1)).any().any():
        raise ValueError("Stressed PD and LGD must be between 0 and 1.")
    if frame.duplicated(["counterparty", "netting_set", "year"]).any():
        raise ValueError("Wrong-way stress rows must be unique by counterparty/netting_set/year.")
    frame["incremental_cva"] = frame.stressed_cva - frame.base_cva
    grouped = (
        frame.groupby(["counterparty", "netting_set"], as_index=False, sort=True)
        .agg(profile_periods=("year", "nunique"),
             base_cva=("base_cva", "sum"),
             stressed_cva=("stressed_cva", "sum"),
             incremental_cva=("incremental_cva", "sum"),
             peak_stressed_ee=("stressed_ee", "max"),
             average_stressed_pd=("stressed_marginal_pd", "mean"),
             average_stressed_lgd=("stressed_lgd", "mean"))
    )
    total_base = float(grouped.base_cva.sum())
    total_stressed = float(grouped.stressed_cva.sum())
    total_incremental = float(grouped.incremental_cva.sum())
    if not np.isfinite([total_base, total_stressed, total_incremental]).all():
        raise ValueError("Wrong-way stress attribution aggregation overflowed.")
    grouped["incremental_cva_share_pct"] = (
        grouped.incremental_cva / total_incremental * 100
        if total_incremental > 0 else 0.0
    )
    grouped["stressed_cva_share_pct"] = (
        grouped.stressed_cva / total_stressed * 100
        if total_stressed > 0 else 0.0
    )
    grouped = grouped.sort_values(
        ["incremental_cva", "stressed_cva"], ascending=False
    ).reset_index(drop=True)
    if not np.isfinite(grouped.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Wrong-way stress attribution output is not finite.")
    if not np.isclose(grouped.base_cva.sum(), frame.base_cva.sum(), rtol=1e-10, atol=1e-8):
        raise ValueError("Base CVA attribution does not reconcile.")
    if not np.isclose(grouped.stressed_cva.sum(), frame.stressed_cva.sum(), rtol=1e-10, atol=1e-8):
        raise ValueError("Stressed CVA attribution does not reconcile.")
    return grouped


def convert_cumulative_pd_to_marginal(pd_curve):
    """Convert cumulative default probability to unconditional and conditional period PD.

    The unconditional marginal PD is F(t)-F(t-1), suitable for period CVA
    weighting. The conditional forward PD divides that increment by survival
    at the start of the period. Curves are independent by counterparty/netting set.
    """
    frame = pd.DataFrame(pd_curve).copy()
    required = {"counterparty", "netting_set", "year", "cumulative_pd"}
    if frame.columns.has_duplicates:
        raise ValueError("PD curve columns must be unique.")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("PD curve missing: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("PD curve cannot be empty.")
    for column in ("counterparty", "netting_set"):
        frame[column] = frame[column].astype(str).str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"{column} cannot be empty.")
    frame = _numeric(frame, ["year", "cumulative_pd"], "PD curve")
    if (frame.year <= 0).any() or not np.equal(
        frame.year.to_numpy(dtype=float), np.floor(frame.year.to_numpy(dtype=float))
    ).all():
        raise ValueError("PD curve year must be a positive whole number.")
    if ((frame.cumulative_pd < 0) | (frame.cumulative_pd > 1)).any():
        raise ValueError("Cumulative PD must be between 0 and 1.")
    if frame.duplicated(["counterparty", "netting_set", "year"]).any():
        raise ValueError("PD curve must have unique counterparty/netting_set/year rows.")
    frame = frame.sort_values(["counterparty", "netting_set", "year"]).reset_index(drop=True)
    frame["survival_start"] = 1.0
    frame["marginal_pd"] = 0.0
    frame["conditional_forward_pd"] = 0.0
    for _, indices in frame.groupby(["counterparty", "netting_set"], sort=False).groups.items():
        prior_cumulative = 0.0
        prior_year = None
        for index in indices:
            year = int(frame.at[index, "year"])
            cumulative = float(frame.at[index, "cumulative_pd"])
            if prior_year is not None and year <= prior_year:
                raise ValueError("PD curve years must increase within each counterparty/netting set.")
            if cumulative < prior_cumulative:
                raise ValueError("Cumulative PD must be non-decreasing within each counterparty/netting set.")
            survival = 1.0 - prior_cumulative
            if survival <= 0:
                raise ValueError("PD curve cannot extend beyond 100% cumulative default probability.")
            marginal = cumulative - prior_cumulative
            frame.at[index, "survival_start"] = survival
            frame.at[index, "marginal_pd"] = marginal
            frame.at[index, "conditional_forward_pd"] = marginal / survival
            prior_cumulative = cumulative
            prior_year = year
    frame["survival_end"] = 1.0 - frame["cumulative_pd"]
    output = frame[[
        "counterparty", "netting_set", "year", "cumulative_pd",
        "survival_start", "survival_end", "marginal_pd", "conditional_forward_pd",
    ]]
    if not np.isfinite(output.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("PD curve conversion produced non-finite output.")
    return output


def summarize_xva_term_structure(xva_profile):
    """Aggregate period XVA contributions and cumulative valuation by horizon year."""
    frame = pd.DataFrame(xva_profile).copy()
    required = {"year", "cva_contribution", "dva_contribution", "fva_contribution"}
    if frame.columns.has_duplicates:
        raise ValueError("XVA profile columns must be unique.")
    if frame.empty:
        raise ValueError("XVA profile cannot be empty.")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("XVA profile missing: " + ", ".join(sorted(missing)))
    numeric = ["year", "cva_contribution", "dva_contribution", "fva_contribution"]
    frame = _numeric(frame, numeric, "XVA term structure")
    years = frame.year.to_numpy(dtype=float)
    if ((years <= 0) | (years != np.floor(years))).any():
        raise ValueError("XVA term-structure years must be positive whole numbers.")
    contributions = ["cva_contribution", "dva_contribution", "fva_contribution"]
    if (frame[contributions] < 0).any().any():
        raise ValueError("XVA contributions must be non-negative.")
    annual = (
        frame.groupby("year", as_index=False, sort=True)
        .agg(CVA=("cva_contribution", "sum"),
             DVA=("dva_contribution", "sum"),
             FVA=("fva_contribution", "sum"),
             Profile_Rows=("year", "size"))
    )
    totals = annual[["CVA", "DVA", "FVA"]].sum()
    if not np.isfinite(totals.to_numpy(dtype=float)).all():
        raise ValueError("XVA term-structure aggregation overflowed.")
    annual["Net_XVA"] = annual.CVA - annual.DVA + annual.FVA
    annual["Cumulative_CVA"] = annual.CVA.cumsum()
    annual["Cumulative_DVA"] = annual.DVA.cumsum()
    annual["Cumulative_FVA"] = annual.FVA.cumsum()
    annual["Cumulative_Net_XVA"] = annual.Net_XVA.cumsum()
    for component in ("CVA", "DVA", "FVA"):
        total = float(totals[component])
        annual[f"{component}_Share_Pct"] = annual[component] / total * 100 if total > 0 else 0.0
    output = annual.rename(columns={"year": "Year"})
    numeric_output = output.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric_output).all():
        raise ValueError("XVA term-structure output is not finite.")
    return output



def reconcile_xva_profile_coverage(netting_exposure, exposure_profile):
    """Audit exact counterparty/netting-set coverage between live trade inventory and XVA profiles."""
    net = pd.DataFrame(netting_exposure).copy()
    profile = pd.DataFrame(exposure_profile).copy()
    net_required = {"counterparty", "netting_set", "trade_count", "current_exposure", "pfe_proxy"}
    profile_required = {"counterparty", "netting_set", "year", "ee", "ene"}
    for frame, required, label in ((net, net_required, "Netting exposure"),
                                   (profile, profile_required, "XVA profile")):
        if frame.columns.has_duplicates:
            raise ValueError(f"{label} columns must be unique.")
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label} missing: " + ", ".join(sorted(missing)))
        if frame.empty:
            raise ValueError(f"{label} cannot be empty.")
        for column in ("counterparty", "netting_set"):
            frame[column] = frame[column].astype("string").str.strip()
            if frame[column].isna().any() or frame[column].eq("").any():
                raise ValueError(f"{label} {column} cannot be blank.")
    net = _numeric(net, ["trade_count", "current_exposure", "pfe_proxy"], "Netting exposure")
    profile = _numeric(profile, ["year", "ee", "ene"], "XVA profile")
    if (net[["trade_count", "current_exposure", "pfe_proxy"]] < 0).any().any():
        raise ValueError("Netting counts and exposures cannot be negative.")
    if (profile[["year", "ee", "ene"]] < 0).any().any():
        raise ValueError("XVA year, EE and ENE cannot be negative.")
    if (profile.year <= 0).any() or not np.equal(profile.year.to_numpy(dtype=float),
                                                   np.floor(profile.year.to_numpy(dtype=float))).all():
        raise ValueError("XVA profile year must be a positive whole number.")
    keys = ["counterparty", "netting_set"]
    if net.duplicated(keys).any():
        raise ValueError("Netting exposure must have one row per counterparty/netting set.")
    if profile.duplicated(keys + ["year"]).any():
        raise ValueError("XVA profile must have unique counterparty/netting-set/year rows.")
    net_keys = set(map(tuple, net[keys].itertuples(index=False, name=None)))
    profile_keys = set(map(tuple, profile[keys].drop_duplicates().itertuples(index=False, name=None)))
    all_keys = sorted(net_keys | profile_keys)
    rows = []
    net_index = net.set_index(keys)
    grouped = profile.groupby(keys, sort=True)
    for cp, ns in all_keys:
        in_net = (cp, ns) in net_keys
        in_profile = (cp, ns) in profile_keys
        trade_count = float(net_index.loc[(cp, ns), "trade_count"]) if in_net else 0.0
        current = float(net_index.loc[(cp, ns), "current_exposure"]) if in_net else 0.0
        pfe = float(net_index.loc[(cp, ns), "pfe_proxy"]) if in_net else 0.0
        if in_profile:
            g = grouped.get_group((cp, ns))
            periods = int(g.year.nunique())
            first_year = int(g.year.min())
            last_year = int(g.year.max())
            avg_ee = float(g.ee.mean())
            peak_ee = float(g.ee.max())
            avg_ene = float(g.ene.mean())
        else:
            periods = first_year = last_year = 0
            avg_ee = peak_ee = avg_ene = 0.0
        status = "MATCHED" if in_net and in_profile else (
            "MISSING_XVA_PROFILE" if in_net else "PROFILE_WITHOUT_TRADE")
        rows.append({
            "Counterparty": cp, "Netting Set": ns, "Trade Count": trade_count,
            "Current Exposure": current, "PFE Proxy": pfe,
            "Profile Periods": periods, "First Profile Year": first_year,
            "Last Profile Year": last_year, "Average EE": avg_ee,
            "Peak EE": peak_ee, "Average ENE": avg_ene, "Coverage Status": status,
        })
    result = pd.DataFrame(rows)
    if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("XVA coverage audit produced non-finite values.")
    return result.sort_values(["Coverage Status", "Counterparty", "Netting Set"]).reset_index(drop=True)
