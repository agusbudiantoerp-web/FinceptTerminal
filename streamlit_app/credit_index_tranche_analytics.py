from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri, roots_hermitenorm
from scipy.stats import binom


def _validate(pool_size: int, pd_rate: float, recovery: float, correlation: float, attachment: float, detachment: float, maturity: float) -> None:
    if int(pool_size) != pool_size or pool_size < 2:
        raise ValueError("Pool size must be an integer of at least 2.")
    vals = [pd_rate, recovery, correlation, attachment, detachment, maturity]
    if not np.isfinite(vals).all():
        raise ValueError("All inputs must be finite.")
    if not 0 < pd_rate < 1:
        raise ValueError("Default probability must be between 0 and 100%.")
    if not 0 <= recovery < 1:
        raise ValueError("Recovery must be in [0, 1).")
    if not 0 <= correlation < 1:
        raise ValueError("Asset correlation must be in [0, 1).")
    if not 0 <= attachment < detachment <= 1:
        raise ValueError("Require 0 <= attachment < detachment <= 100%.")
    if maturity <= 0:
        raise ValueError("Maturity must be positive.")


def tranche_expected_loss(pool_size: int, pd_rate: float, recovery: float, correlation: float, attachment: float, detachment: float, maturity: float = 5.0, quadrature_points: int = 41) -> dict:
    _validate(pool_size, pd_rate, recovery, correlation, attachment, detachment, maturity)
    nodes, weights = roots_hermitenorm(quadrature_points)
    weights = weights / np.sqrt(2.0 * np.pi)
    latent_threshold = ndtri(pd_rate)
    conditional_pd = ndtr((latent_threshold - np.sqrt(correlation) * nodes) / np.sqrt(1.0 - correlation))
    k = np.arange(pool_size + 1)
    pool_loss = k * (1.0 - recovery) / pool_size
    tranche_width = detachment - attachment
    tranche_loss_fraction = np.clip(pool_loss - attachment, 0.0, tranche_width) / tranche_width
    expected_loss = 0.0
    for p, weight in zip(conditional_pd, weights):
        expected_loss += float(weight * np.dot(binom.pmf(k, pool_size, p), tranche_loss_fraction))
    expected_loss = float(np.clip(expected_loss, 0.0, 1.0))
    attachment_point_loss = float(attachment)
    detachment_point_loss = float(detachment)
    unconditional_pool_loss = pd_rate * (1.0 - recovery)
    expected_tranche_loss_amount_per_pool_unit = expected_loss * tranche_width
    return {
        "pool_size": int(pool_size),
        "default_probability": float(pd_rate),
        "recovery_rate": float(recovery),
        "asset_correlation": float(correlation),
        "maturity_years": float(maturity),
        "attachment": attachment_point_loss,
        "detachment": detachment_point_loss,
        "tranche_width": float(tranche_width),
        "unconditional_expected_pool_loss": float(unconditional_pool_loss),
        "expected_tranche_loss_fraction": expected_loss,
        "expected_tranche_loss_pct": expected_loss * 100.0,
        "expected_tranche_loss_pool_fraction": expected_tranche_loss_amount_per_pool_unit,
        "expected_tranche_loss_pct_of_pool": expected_tranche_loss_amount_per_pool_unit * 100.0,
        "expected_tranche_loss_amount_per_pool_unit": expected_tranche_loss_amount_per_pool_unit,
    }


def tranche_sensitivity(pool_size: int, pd_rate: float, recovery: float, correlation: float, attachment: float, detachment: float, maturity: float = 5.0, shock: float = 0.05) -> pd.DataFrame:
    if not 0 < shock < 1:
        raise ValueError("Shock must be between 0 and 100%.")
    scenarios = [
        ("PD lower", max(1e-6, pd_rate - shock), correlation),
        ("Base", pd_rate, correlation),
        ("PD higher", min(0.999999, pd_rate + shock), correlation),
        ("Correlation lower", pd_rate, max(0.0, correlation - shock)),
        ("Correlation higher", pd_rate, min(0.999999, correlation + shock)),
    ]
    rows = []
    for label, scenario_pd, scenario_corr in scenarios:
        result = tranche_expected_loss(pool_size, scenario_pd, recovery, scenario_corr, attachment, detachment, maturity)
        rows.append({"scenario": label, "default_probability": scenario_pd, "asset_correlation": scenario_corr, "expected_tranche_loss_pct": result["expected_tranche_loss_pct"], "expected_tranche_loss_pct_of_pool": result["expected_tranche_loss_pct_of_pool"]})
    return pd.DataFrame(rows)


def tranche_portfolio(positions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = {"trade_id", "direction", "notional", "pool_size", "default_probability", "recovery_rate", "asset_correlation", "attachment", "detachment", "maturity"}
    missing = required - set(positions.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    rows = []
    for row in positions.to_dict("records"):
        direction = str(row["direction"]).upper().strip()
        if direction not in ("BUY_PROTECTION", "SELL_PROTECTION"):
            raise ValueError(f"Invalid direction for {row['trade_id']}.")
        notional = float(row["notional"])
        if not np.isfinite(notional) or notional <= 0:
            raise ValueError("Position notional must be positive.")
        model = tranche_expected_loss(int(row["pool_size"]), float(row["default_probability"]), float(row["recovery_rate"]), float(row["asset_correlation"]), float(row["attachment"]), float(row["detachment"]), float(row["maturity"]))
        sign = 1.0 if direction == "BUY_PROTECTION" else -1.0
        expected_loss = notional * model["expected_tranche_loss_fraction"]
        rows.append({"trade_id": str(row["trade_id"]), "direction": direction, "notional": notional, "attachment": model["attachment"], "detachment": model["detachment"], "expected_tranche_loss_pct": model["expected_tranche_loss_pct"], "expected_tranche_loss_amount": expected_loss, "signed_expected_loss_exposure": sign * expected_loss})
    detail = pd.DataFrame(rows)
    summary = {"trade_count": int(len(detail)), "gross_notional": float(detail["notional"].sum()), "gross_expected_tranche_loss": float(detail["expected_tranche_loss_amount"].sum()), "net_signed_expected_loss_exposure": float(detail["signed_expected_loss_exposure"].sum())}
    return detail, summary


def sample_tranche_positions() -> pd.DataFrame:
    return pd.DataFrame([
        {"trade_id": "TRANCHE-001", "direction": "BUY_PROTECTION", "notional": 10_000_000, "pool_size": 125, "default_probability": 0.025, "recovery_rate": 0.4, "asset_correlation": 0.2, "attachment": 0.03, "detachment": 0.07, "maturity": 5},
        {"trade_id": "TRANCHE-002", "direction": "SELL_PROTECTION", "notional": 5_000_000, "pool_size": 125, "default_probability": 0.025, "recovery_rate": 0.4, "asset_correlation": 0.2, "attachment": 0.07, "detachment": 0.15, "maturity": 5},
    ])
