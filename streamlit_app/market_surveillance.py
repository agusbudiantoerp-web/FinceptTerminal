from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

REQUIRED = {"Date", "Symbol", "Open", "High", "Low", "Close", "Volume"}


def normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("OHLCV input is empty.")
    data = frame.copy()
    missing = REQUIRED.difference(data.columns)
    if missing:
        raise ValueError("Missing OHLCV columns: " + ", ".join(sorted(missing)))
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    data["Symbol"] = data["Symbol"].astype(str).str.strip().str.upper()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=list(REQUIRED))
    valid = (
        data["Symbol"].ne("") & data["Open"].gt(0) & data["High"].gt(0) &
        data["Low"].gt(0) & data["Close"].gt(0) & data["Volume"].ge(0) &
        data["High"].ge(data[["Open", "Close", "Low"]].max(axis=1)) &
        data["Low"].le(data[["Open", "Close", "High"]].min(axis=1))
    )
    data = data.loc[valid].sort_values(["Symbol", "Date"]).reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid OHLCV observations after validation.")
    if data.duplicated(["Symbol", "Date"]).any():
        data = data.drop_duplicates(["Symbol", "Date"], keep="last").reset_index(drop=True)
    return data


def _robust_zscore(series: pd.Series, baseline: pd.Series) -> pd.Series:
    median = baseline.median()
    mad = (baseline - median).abs().median()
    if pd.isna(mad) or mad == 0:
        std = baseline.std()
        if pd.isna(std) or std == 0:
            delta = series - baseline.mean()
            return pd.Series(np.where(delta == 0, 0.0, np.sign(delta) * np.inf), index=series.index, dtype=float)
        return (series - baseline.mean()) / std
    return 0.67448975 * (series - median) / mad


def detect_market_anomalies(
    frame: pd.DataFrame,
    lookback: int = 20,
    price_z_threshold: float = 3.5,
    volume_z_threshold: float = 3.5,
    range_z_threshold: float = 3.5,
    gap_threshold_pct: float = 8.0,
    min_history: int = 8,
) -> pd.DataFrame:
    """Historical OHLCV surveillance; baselines use prior observations only."""
    integer_settings = (lookback, min_history)
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
           for value in integer_settings):
        raise ValueError("Lookback and minimum history must be whole integers.")
    if lookback < 2 or min_history < 2 or min_history > lookback:
        raise ValueError("Require lookback >= min_history >= 2.")
    thresholds = (price_z_threshold, volume_z_threshold, range_z_threshold, gap_threshold_pct)
    if any(isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0
           for value in thresholds):
        raise ValueError("Thresholds must be finite positive numbers.")
    data = normalize_ohlcv(frame)
    output = []
    for symbol, group in data.groupby("Symbol", sort=True):
        g = group.copy().sort_values("Date")
        g["Return (%)"] = g["Close"].pct_change() * 100
        g["Gap (%)"] = (g["Open"] / g["Close"].shift(1) - 1) * 100
        g["Range (%)"] = (g["High"] - g["Low"]) / g["Close"] * 100
        g["Dollar Volume"] = g["Close"] * g["Volume"]
        for metric, threshold, label in (
            ("Return (%)", price_z_threshold, "PRICE_RETURN_ANOMALY"),
            ("Volume", volume_z_threshold, "VOLUME_ANOMALY"),
            ("Range (%)", range_z_threshold, "RANGE_ANOMALY"),
        ):
            z_values = []
            values = g[metric]
            for idx in range(len(g)):
                start = max(0, idx - lookback)
                baseline = values.iloc[start:idx].dropna()
                current = values.iloc[idx]
                if pd.isna(current) or len(baseline) < min_history:
                    z_values.append(np.nan)
                else:
                    z_values.append(float(_robust_zscore(pd.Series([current], index=[g.index[idx]]), baseline).iloc[0]))
            g[f"{metric} Robust Z"] = z_values
        flags_list = []
        for _, row in g.iterrows():
            flags = []
            if pd.notna(row["Return (%) Robust Z"]) and abs(row["Return (%) Robust Z"]) >= price_z_threshold:
                flags.append("PRICE_RETURN_ANOMALY")
            if pd.notna(row["Volume Robust Z"]) and row["Volume Robust Z"] >= volume_z_threshold:
                flags.append("VOLUME_ANOMALY")
            if pd.notna(row["Range (%) Robust Z"]) and row["Range (%) Robust Z"] >= range_z_threshold:
                flags.append("RANGE_ANOMALY")
            if pd.notna(row["Gap (%)"]) and abs(row["Gap (%)"]) >= gap_threshold_pct:
                flags.append("LARGE_GAP")
            flags_list.append("|".join(flags) if flags else "NORMAL")
        g["Alert"] = flags_list
        g["Alert Count"] = g["Alert"].ne("NORMAL").astype(int)
        # Strongest signal-to-threshold multiple is a prioritization heuristic,
        # not a calibrated probability or a finding of market manipulation.
        severity_components = pd.DataFrame({
            "Price": g["Return (%) Robust Z"].abs() / price_z_threshold,
            "Volume": g["Volume Robust Z"] / volume_z_threshold,
            "Range": g["Range (%) Robust Z"] / range_z_threshold,
            "Gap": g["Gap (%)"].abs() / gap_threshold_pct,
        }, index=g.index).replace([np.inf, -np.inf], np.nan)
        g["Maximum Threshold Multiple"] = severity_components.max(axis=1).fillna(0).clip(lower=0)
        g["Anomaly Severity Score"] = (g["Maximum Threshold Multiple"] * 40).clip(upper=100)
        g["Severity Tier"] = np.select(
            [g["Maximum Threshold Multiple"] >= 2.5,
             g["Maximum Threshold Multiple"] >= 1.5,
             g["Maximum Threshold Multiple"] >= 1.0],
            ["CRITICAL", "HIGH", "ELEVATED"], default="NORMAL"
        )
        g["Dominant Anomaly"] = severity_components.fillna(-np.inf).idxmax(axis=1).where(
            g["Maximum Threshold Multiple"] > 0, "None"
        )
        output.append(g)
    return pd.concat(output, ignore_index=True).sort_values(["Symbol", "Date"]).reset_index(drop=True)


def market_surveillance_page() -> None:
    st.title("MARKET SURVEILLANCE & ANOMALY DETECTION")
    st.caption("Historical price, gap, volume and range surveillance using rolling robust baselines. Alerts are diagnostics, not manipulation findings or trading signals.")
    upload = st.file_uploader("Upload multi-symbol OHLCV CSV", type=["csv"], key="surveillance_ohlcv")
    st.caption("Required columns: Date, Symbol, Open, High, Low, Close, Volume. Date is interpreted as UTC when no timezone is provided.")
    with st.expander("Detection settings", expanded=True):
        c1, c2, c3 = st.columns(3)
        lookback = c1.slider("Baseline lookback", 5, 120, 20)
        min_history = c2.slider("Minimum prior observations", 3, min(30, lookback), min(8, lookback))
        gap_limit = c3.number_input("Absolute gap alert (%)", min_value=0.0, max_value=100.0, value=8.0, step=0.5)
        c4, c5, c6 = st.columns(3)
        price_z = c4.number_input("Return robust-Z threshold", min_value=0.5, max_value=20.0, value=3.5, step=0.5)
        volume_z = c5.number_input("Volume robust-Z threshold", min_value=0.5, max_value=20.0, value=3.5, step=0.5)
        range_z = c6.number_input("Range robust-Z threshold", min_value=0.5, max_value=20.0, value=3.5, step=0.5)
    if upload is None:
        st.info("Upload historical OHLCV observations to generate surveillance alerts.")
        return
    try:
        raw = pd.read_csv(upload)
        result = detect_market_anomalies(raw, lookback, price_z, volume_z, range_z, gap_limit, min_history)
        alerts = result[result["Alert"] != "NORMAL"].copy()
        a, b, c, d = st.columns(4)
        a.metric("Symbols", f"{result['Symbol'].nunique():,}")
        b.metric("Observations", f"{len(result):,}")
        c.metric("Alert rows", f"{len(alerts):,}")
        d.metric("Alert rate", f"{len(alerts) / len(result) * 100:.1f}%")
        symbol = st.selectbox("Instrument", sorted(result["Symbol"].unique()), key="surveillance_symbol")
        selected = result[result["Symbol"] == symbol]
        st.plotly_chart(px.line(selected, x="Date", y="Close", title=f"{symbol} price history"), use_container_width=True)
        st.dataframe(selected[["Date", "Open", "High", "Low", "Close", "Volume", "Return (%)", "Gap (%)", "Range (%)", "Alert"]], use_container_width=True, hide_index=True)
        st.subheader("Surveillance alert ledger")
        st.dataframe(alerts, use_container_width=True, hide_index=True)
        st.download_button("Download complete surveillance report", result.to_csv(index=False).encode("utf-8"), "market_surveillance_report.csv", "text/csv")
        st.download_button("Download alert ledger", alerts.to_csv(index=False).encode("utf-8"), "market_surveillance_alerts.csv", "text/csv")
        st.warning("Statistical outliers can result from genuine news, corporate actions, illiquidity, bad data or market events. This module does not identify intent, prove manipulation, or provide exchange surveillance certification.")
    except Exception as exc:
        st.error(str(exc))
