from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = [
    "Symbol", "Currency", "Quantity", "Cost per Unit (Local)",
    "Current Price (Local)", "Acquisition FX to Base", "Current FX to Base",
    "Acquisition Date", "Price Date", "FX Date",
]


def build_fx_attribution(frame: pd.DataFrame, as_of: date,
                         max_age_days: int = 3) -> dict:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Attribution input harus berupa DataFrame.")
    if not isinstance(as_of, date):
        raise ValueError("Attribution date harus berupa date.")
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int):
        raise ValueError("Maximum age harus integer non-negatif.")
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError("Kolom wajib hilang: " + ", ".join(missing))
    if max_age_days < 0:
        raise ValueError("Maximum age tidak boleh negatif.")
    data = frame[REQUIRED].copy()
    for col in ("Symbol", "Currency"):
        data[col] = data[col].astype(str).str.strip().str.upper()
        if data[col].eq("").any() or data[col].str.lower().isin(["nan", "none"]).any():
            raise ValueError(f"{col} tidak boleh kosong.")
    numeric = ["Quantity", "Cost per Unit (Local)", "Current Price (Local)",
               "Acquisition FX to Base", "Current FX to Base"]
    for col in numeric:
        if data[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{col} tidak boleh berupa boolean.")
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any() or not np.isfinite(data[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{col} harus numerik dan finite.")
    if (data["Quantity"] <= 0).any() or (data["Cost per Unit (Local)"] <= 0).any() or (data["Current Price (Local)"] <= 0).any():
        raise ValueError("Quantity, cost, dan price harus lebih besar dari nol.")
    if (data["Acquisition FX to Base"] <= 0).any() or (data["Current FX to Base"] <= 0).any():
        raise ValueError("FX rate harus lebih besar dari nol.")
    parsed = {}
    for col in ("Acquisition Date", "Price Date", "FX Date"):
        dt = pd.to_datetime(data[col], errors="coerce", utc=True)
        if dt.isna().any() or (dt.dt.date > as_of).any():
            raise ValueError(f"{col} tidak valid atau setelah tanggal valuasi.")
        data[col] = dt.dt.date.astype(str)
        parsed[col] = dt.dt.date
    data["Price Age (Days)"] = [(as_of - d).days for d in parsed["Price Date"]]
    data["FX Age (Days)"] = [(as_of - d).days for d in parsed["FX Date"]]
    data["Price Status"] = data["Price Age (Days)"].map(lambda x: "STALE" if x > max_age_days else "CURRENT")
    data["FX Status"] = data["FX Age (Days)"].map(lambda x: "STALE" if x > max_age_days else "CURRENT")

    qty = data["Quantity"]
    cost = data["Cost per Unit (Local)"]
    price = data["Current Price (Local)"]
    fx0 = data["Acquisition FX to Base"]
    fx1 = data["Current FX to Base"]
    data["Initial Value (Base)"] = qty * cost * fx0
    data["Ending Value (Base)"] = qty * price * fx1
    data["Local Price P&L (Base)"] = qty * (price - cost) * fx0
    data["FX P&L (Base)"] = qty * price * (fx1 - fx0)
    data["Total P&L (Base)"] = data["Ending Value (Base)"] - data["Initial Value (Base)"]
    data["Attribution Check"] = data["Total P&L (Base)"] - data["Local Price P&L (Base)"] - data["FX P&L (Base)"]
    data["Total Return (%)"] = np.where(data["Initial Value (Base)"] != 0,
        data["Total P&L (Base)"] / data["Initial Value (Base)"] * 100, np.nan)
    derived = ["Initial Value (Base)", "Ending Value (Base)", "Local Price P&L (Base)",
               "FX P&L (Base)", "Total P&L (Base)", "Attribution Check", "Total Return (%)"]
    if not np.isfinite(data[derived].to_numpy(dtype=float)).all():
        raise ValueError("Perhitungan attribution menghasilkan nilai non-finite/overflow.")
    data["Local Price Return (%)"] = (price / cost - 1) * 100
    data["FX Return (%)"] = (fx1 / fx0 - 1) * 100
    summary = {
        "initial_value": float(data["Initial Value (Base)"].sum()),
        "ending_value": float(data["Ending Value (Base)"].sum()),
        "price_pnl": float(data["Local Price P&L (Base)"].sum()),
        "fx_pnl": float(data["FX P&L (Base)"].sum()),
        "total_pnl": float(data["Total P&L (Base)"].sum()),
        "total_return_pct": float((data["Ending Value (Base)"].sum() / data["Initial Value (Base)"].sum() - 1) * 100),
        "stale_price_count": int((data["Price Status"] == "STALE").sum()),
        "stale_fx_count": int((data["FX Status"] == "STALE").sum()),
        "max_attribution_residual": float(data["Attribution Check"].abs().max()),
    }
    if not np.isfinite(list(summary.values())).all():
        raise ValueError("Hasil attribution tidak finite.")
    if summary["max_attribution_residual"] > max(1e-7, abs(summary["total_pnl"]) * 1e-10):
        raise ArithmeticError("Price P&L dan FX P&L tidak merekonsiliasi ke total P&L.")
    return {"positions": data, "summary": summary}


def institutional_fx_attribution_page() -> None:
    st.title("INSTITUTIONAL FX ATTRIBUTION & RETURN BRIDGE")
    st.caption("Separates local-currency security price return from FX translation impact using explicit acquisition and current FX marks. Upload audited inputs; no historical rates are fabricated.")
    as_of = st.date_input("Attribution date", value=date.today(), max_value=date.today(), key="ulil_fx_attr_date")
    max_age = st.number_input("Maximum price / FX age (days)", min_value=0, max_value=365, value=3, key="ulil_fx_attr_age")
    st.markdown("CSV columns: " + ", ".join(f"`{x}`" for x in REQUIRED))
    sample = pd.DataFrame([{
        "Symbol":"AAPL", "Currency":"USD", "Quantity":10,
        "Cost per Unit (Local)":180, "Current Price (Local)":195,
        "Acquisition FX to Base":15000, "Current FX to Base":15800,
        "Acquisition Date":"2026-01-02", "Price Date":as_of.isoformat(), "FX Date":as_of.isoformat()
    }])
    st.download_button("DOWNLOAD CSV TEMPLATE", sample.to_csv(index=False).encode("utf-8"),
                       "ulil_fx_attribution_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload position acquisition/current valuation CSV", type=["csv"], key="ulil_fx_attribution_file")
    if uploaded is None:
        st.info("Unggah CSV untuk menghitung price-vs-FX attribution per posisi dan total portofolio.")
        return
    try:
        result = build_fx_attribution(pd.read_csv(uploaded), as_of, int(max_age))
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        st.error(str(exc))
        return
    s = result["summary"]
    c = st.columns(4)
    c[0].metric("INITIAL VALUE", f'{s["initial_value"]:,.2f}')
    c[1].metric("ENDING VALUE", f'{s["ending_value"]:,.2f}')
    c[2].metric("LOCAL PRICE P&L", f'{s["price_pnl"]:,.2f}')
    c[3].metric("FX P&L", f'{s["fx_pnl"]:,.2f}')
    st.metric("TOTAL RETURN", f'{s["total_return_pct"]:+.2f}%', delta=f'{s["total_pnl"]:+,.2f} base currency')
    if s["stale_price_count"] or s["stale_fx_count"]:
        st.warning(f'Stale inputs: {s["stale_price_count"]} price marks; {s["stale_fx_count"]} FX marks.')
    st.caption(f'Attribution residual: {s["max_attribution_residual"]:.10f} (must be approximately zero).')
    st.dataframe(result["positions"], use_container_width=True, hide_index=True)
    st.download_button("EXPORT FX ATTRIBUTION DETAIL", result["positions"].to_csv(index=False).encode("utf-8"),
                       "ulil_institutional_fx_attribution.csv", "text/csv")
