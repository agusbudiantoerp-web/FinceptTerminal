from __future__ import annotations

import numpy as np
import pandas as pd

HHI_LIMIT_FIELDS = {
    'portfolio': 'hhi',
    'sector': 'sector_hhi',
    'industry': 'industry_hhi',
    'issuer': 'issuer_hhi',
    'account': 'account_hhi',
}

def evaluate_hhi_limits(metrics: dict, limits: dict) -> pd.DataFrame:
    """Evaluate operator HHI thresholds on the conventional 0–10,000 scale."""
    if not isinstance(metrics, dict) or not isinstance(limits, dict) or not limits:
        raise ValueError('Metrics and non-empty HHI limits are required.')
    unknown = set(limits) - set(HHI_LIMIT_FIELDS)
    if unknown:
        raise ValueError('Unknown HHI limit groups: ' + ', '.join(sorted(unknown)))
    rows = []
    for group, metric_key in HHI_LIMIT_FIELDS.items():
        if group not in limits:
            continue
        raw_limit = limits[group]
        if isinstance(raw_limit, (bool, np.bool_)):
            raise ValueError(f'HHI limit for {group} must be numeric, not boolean.')
        try:
            limit = float(raw_limit)
            observed = float(metrics[metric_key])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Invalid or missing HHI value for {group}.') from exc
        if not np.isfinite([limit, observed]).all() or not 0 <= limit <= 10000 or not 0 <= observed <= 10000:
            raise ValueError(f'HHI values for {group} must be finite and between 0 and 10,000.')
        headroom = limit - observed
        rows.append({
            'Group': group.title(), 'Observed HHI': observed, 'Limit HHI': limit,
            'Headroom (HHI points)': headroom,
            'Status': 'BREACH' if headroom < -1e-9 else 'WITHIN LIMIT',
        })
    if not rows:
        raise ValueError('At least one HHI limit must be configured.')
    report = pd.DataFrame(rows)
    if not np.isfinite(report[['Observed HHI', 'Limit HHI', 'Headroom (HHI points)']].to_numpy(dtype=float)).all():
        raise ValueError('HHI limit report contains non-finite values.')
    return report
