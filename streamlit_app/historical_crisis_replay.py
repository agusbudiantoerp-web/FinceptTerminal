from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def normalize_return_history(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or "Date" not in frame.columns or len(frame.columns) < 2:
        raise ValueError("CSV wajib berisi Date dan minimal satu kolom return aset.")
    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    if data["Date"].isna().any() or data["Date"].duplicated().any():
        raise ValueError("Tanggal harus valid dan unik.")
    assets = [c for c in data.columns if c != "Date"]
    data[assets] = data[assets].apply(pd.to_numeric, errors="coerce")
    data[assets] = data[assets].replace([np.inf, -np.inf], np.nan)
    if data[assets].isna().any().any():
        raise ValueError("Return aset tidak boleh kosong atau non-finite.")
    if (data[assets] <= -1).any().any():
        raise ValueError("Return harian tidak boleh <= -100%.")
    data = data.sort_values("Date").reset_index(drop=True)
    if len(data) < 30:
        raise ValueError("Minimal 30 observasi return diperlukan.")
    return data[["Date"] + assets]


def _weights(assets: list[str], weights: dict[str, float]) -> pd.Series:
    if set(assets) != set(weights):
        raise ValueError("Bobot harus tersedia tepat untuk semua kolom aset.")
    w = pd.Series({k: float(v) for k, v in weights.items()}, dtype=float).reindex(assets)
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Bobot harus finite, non-negatif, dan totalnya positif.")
    return w / w.sum()


def replay_historical_crises(frame: pd.DataFrame, weights: dict[str, float],
                             window_days: int = 20, top_n: int = 10,
                             target_loss_pct: float = 20.0) -> dict:
    data = normalize_return_history(frame)
    assets = [c for c in data.columns if c != "Date"]
    w = _weights(assets, weights)
    if not isinstance(window_days, int) or not 1 <= window_days < len(data):
        raise ValueError("Window harus integer antara 1 dan jumlah observasi - 1.")
    if not isinstance(top_n, int) or not 1 <= top_n <= 50:
        raise ValueError("Top N harus antara 1 dan 50.")
    if not np.isfinite(target_loss_pct) or not 0 < target_loss_pct < 100:
        raise ValueError("Target loss harus di atas 0% dan di bawah 100%.")
    asset_returns = data[assets]
    asset_wealth = (1.0 + asset_returns).cumprod()
    wealth = asset_wealth.mul(w, axis=1).sum(axis=1)
    daily_port = wealth.pct_change()
    daily_port.iloc[0] = float(wealth.iloc[0] - 1.0)
    drawdown = wealth / wealth.cummax() - 1.0
    daily = pd.DataFrame({"Date": data["Date"], "Portfolio Return": daily_port, "Wealth Index": wealth, "Drawdown": drawdown})
    rows = []
    for end in range(window_days - 1, len(data)):
        start = end - window_days + 1
        cumulative = (1.0 + asset_returns.iloc[start:end + 1]).prod(axis=0) - 1.0
        portfolio_return = float(np.dot(w.to_numpy(), cumulative.to_numpy()))
        row = {"Start Date": data["Date"].iloc[start].date().isoformat(),
               "End Date": data["Date"].iloc[end].date().isoformat(),
               "Portfolio Return": portfolio_return}
        row.update({f"{a} Return": float(cumulative[a]) for a in assets})
        rows.append(row)
    scenarios = pd.DataFrame(rows).sort_values("Portfolio Return").head(top_n).reset_index(drop=True)
    worst = scenarios.iloc[0]
    vector = np.array([float(worst[f"{a} Return"]) for a in assets])
    base_loss = max(0.0, -float(np.dot(w.to_numpy(), vector)))
    target = target_loss_pct / 100.0
    def loss_at(scale: float) -> float:
        shocked = np.maximum(vector * scale, -0.999999)
        return max(0.0, -float(np.dot(w.to_numpy(), shocked)))
    lo, hi = 0.0, 1.0
    while loss_at(hi) < target and hi < 1e6:
        hi *= 2.0
    reachable = loss_at(hi) >= target
    scale = np.nan
    reverse = pd.DataFrame()
    if reachable:
        for _ in range(100):
            mid = (lo + hi) / 2.0
            if loss_at(mid) < target:
                lo = mid
            else:
                hi = mid
        scale = (lo + hi) / 2.0
        shocked = np.maximum(vector * scale, -0.999999)
        reverse = pd.DataFrame({"Asset": assets, "Portfolio Weight %": w.to_numpy() * 100,
            "Worst Window Return %": vector * 100, "Reverse Stress Return %": shocked * 100,
            "Contribution to Target Loss (pp)": -w.to_numpy() * shocked * 100})
    return {"daily": daily, "scenarios": scenarios, "weights": w,
            "worst_window_return": float(worst["Portfolio Return"]),
            "worst_window_start": worst["Start Date"], "worst_window_end": worst["End Date"],
            "max_drawdown": float(drawdown.min()), "worst_day": float(daily_port.min()),
            "reverse_stress_reachable": bool(reachable), "reverse_stress_scale": float(scale) if reachable else np.nan,
            "reverse_stress": reverse, "target_loss_pct": float(target_loss_pct),
            "window_days": window_days, "observations": len(data)}


def historical_crisis_replay_page() -> None:
    st.title("HISTORICAL CRISIS REPLAY & REVERSE STRESS")
    st.caption("Replays observed asset-return windows and scales the worst historical cross-asset shock to a user-defined portfolio loss target.")
    st.download_button("DOWNLOAD RETURN HISTORY TEMPLATE",
        pd.DataFrame(columns=["Date", "ASSET_A", "ASSET_B"]).to_csv(index=False).encode(),
        "ulil_crisis_replay_returns_template.csv", "text/csv")
    upload = st.file_uploader("Upload aligned daily asset returns CSV", type=["csv"], key="ulil_crisis_replay_upload")
    if upload is None:
        st.info("Gunakan return decimal, misalnya -0.025 untuk -2.5%. Sertakan Date dan satu kolom per aset.")
        return
    try:
        raw = pd.read_csv(upload)
        clean = normalize_return_history(raw)
        assets = [c for c in clean.columns if c != "Date"]
        st.subheader("Portfolio weights")
        defaults = pd.DataFrame({"Asset": assets, "Weight %": [100.0 / len(assets)] * len(assets)})
        edited = st.data_editor(defaults, use_container_width=True, hide_index=True, key="ulil_crisis_replay_weights")
        left, mid, right = st.columns(3)
        window = left.number_input("Rolling window (observations)", min_value=1, max_value=min(252, len(clean)-1), value=min(20, len(clean)-1))
        target = mid.number_input("Reverse stress target loss (%)", min_value=1.0, max_value=99.0, value=20.0)
        top_n = right.number_input("Worst scenarios to show", min_value=1, max_value=50, value=10)
        if st.button("RUN CRISIS REPLAY", type="primary", use_container_width=True):
            if edited["Asset"].astype(str).tolist() != assets:
                raise ValueError("Jangan ubah nama atau urutan aset.")
            values = pd.to_numeric(edited["Weight %"], errors="coerce")
            if values.isna().any():
                raise ValueError("Bobot harus numerik.")
            result = replay_historical_crises(clean, dict(zip(assets, values)), int(window), int(top_n), float(target))
            st.session_state["ulil_crisis_replay_result"] = result
        result = st.session_state.get("ulil_crisis_replay_result")
        if result:
            k = st.columns(4)
            k[0].metric("WORST WINDOW", f'{result["worst_window_return"]:.2%}')
            k[1].metric("MAX DRAWDOWN", f'{result["max_drawdown"]:.2%}')
            k[2].metric("WORST DAY", f'{result["worst_day"]:.2%}')
            k[3].metric("REVERSE STRESS TARGET", f'{result["target_loss_pct"]:.1f}%')
            st.caption(f'Worst observed window: {result["worst_window_start"]} to {result["worst_window_end"]} · {result["window_days"]} observations · {result["observations"]} return observations')
            st.subheader("Portfolio drawdown path")
            st.area_chart(result["daily"].set_index("Date")["Drawdown"])
            st.subheader("Worst historical rolling windows")
            st.dataframe(result["scenarios"], use_container_width=True, hide_index=True)
            st.subheader("Reverse stress attribution")
            if result["reverse_stress_reachable"]:
                st.metric("Shock multiplier", f'{result["reverse_stress_scale"]:.3f}x')
                st.dataframe(result["reverse_stress"], use_container_width=True, hide_index=True)
            else:
                st.warning("Target loss tidak tercapai dalam batas numerik model untuk shock vector historis ini.")
            st.download_button("EXPORT HISTORICAL SCENARIOS", result["scenarios"].to_csv(index=False).encode(), "ulil_historical_crisis_scenarios.csv", "text/csv")
            if result["reverse_stress_reachable"]:
                st.download_button("EXPORT REVERSE STRESS ATTRIBUTION", result["reverse_stress"].to_csv(index=False).encode(), "ulil_reverse_stress_attribution.csv", "text/csv")
    except (ValueError, KeyError, TypeError, pd.errors.ParserError) as exc:
        st.error(str(exc))
    st.caption("Model assumes fixed starting weights and buy-and-hold compounding for the full daily path and each rolling window. Historical windows are not forecasts; reverse stress scales one observed shock vector and is not a probability estimate.")
