from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import brentq


def prepare_external_flows(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"Date", "External Flow"}
    if frame is None or not required.issubset(frame.columns):
        raise ValueError("CSV wajib memuat kolom Date dan External Flow.")
    data = frame.loc[:, ["Date", "External Flow"]].copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    data["External Flow"] = pd.to_numeric(data["External Flow"], errors="coerce")
    data = data.dropna(subset=["Date", "External Flow"]).sort_values("Date")
    if data.empty:
        raise ValueError("Tidak ada arus kas eksternal yang valid.")
    if not np.isfinite(data["External Flow"].to_numpy(dtype=float)).all():
        raise ValueError("External Flow harus berupa angka finite.")
    data = data.groupby("Date", as_index=False)["External Flow"].sum()
    if np.isclose(data["External Flow"].abs().sum(), 0.0):
        raise ValueError("Setidaknya satu arus kas eksternal harus non-zero.")
    return data


def xirr(cashflows: pd.DataFrame, initial_value: float,
         ending_value: float, valuation_date: str | pd.Timestamp) -> dict:
    """Annualized money-weighted return. External flows use portfolio perspective."""
    initial_value = float(initial_value)
    ending_value = float(ending_value)
    end_date = pd.to_datetime(valuation_date, errors="coerce", utc=True)
    if not np.isfinite(initial_value) or initial_value < 0:
        raise ValueError("Initial portfolio value harus finite dan tidak negatif.")
    if not np.isfinite(ending_value) or ending_value < 0:
        raise ValueError("Ending portfolio value harus finite dan tidak negatif.")
    if pd.isna(end_date):
        raise ValueError("Valuation date tidak valid.")
    flows = cashflows.copy()
    if not {"Date", "External Flow"}.issubset(flows.columns):
        raise ValueError("Cashflows harus memiliki Date dan External Flow.")
    flows["Date"] = pd.to_datetime(flows["Date"], errors="coerce", utc=True)
    flows["External Flow"] = pd.to_numeric(flows["External Flow"], errors="coerce")
    flows = flows.dropna(subset=["Date", "External Flow"])
    if (flows["Date"] < flows["Date"].min()).any():
        raise ValueError("Tanggal arus kas tidak valid.")
    start_date = flows["Date"].min()
    if end_date <= start_date:
        raise ValueError("Valuation date harus setelah tanggal arus kas pertama.")
    if (flows["Date"] > end_date).any():
        raise ValueError("Arus kas tidak boleh setelah valuation date.")
    # Investor perspective: initial investment and contributions are negative.
    dated = [(start_date, -initial_value)]
    dated.extend((row.Date, -float(row["External Flow"])) for _, row in flows.iterrows())
    dated.append((end_date, ending_value))
    cf = pd.DataFrame(dated, columns=["Date", "Cash Flow"])
    cf = cf.groupby("Date", as_index=False)["Cash Flow"].sum().sort_values("Date")
    amounts = cf["Cash Flow"].to_numpy(dtype=float)
    if not (np.any(amounts < 0) and np.any(amounts > 0)):
        raise ValueError("XIRR membutuhkan setidaknya satu arus kas negatif dan satu positif.")
    years = ((cf["Date"] - start_date).dt.total_seconds() / (365.0 * 86400.0)).to_numpy()

    def npv(rate: float) -> float:
        return float(np.sum(amounts / np.power(1.0 + rate, years)))

    # Search a broad, logarithmically spaced domain and retain every bracketed root.
    grid = np.concatenate((np.linspace(-0.9999, 1.0, 500),
                           np.expm1(np.linspace(np.log(2.0), np.log(1001.0), 300))))
    values = [npv(float(rate)) for rate in grid]
    roots = []
    for i in range(len(grid) - 1):
        left, right = float(grid[i]), float(grid[i + 1])
        fl, fr = values[i], values[i + 1]
        if not np.isfinite(fl) or not np.isfinite(fr):
            continue
        if fl == 0:
            roots.append(left)
        elif fl * fr < 0:
            try:
                roots.append(float(brentq(npv, left, right, maxiter=500)))
            except (ValueError, RuntimeError):
                continue
    if values[-1] == 0:
        roots.append(float(grid[-1]))
    unique = []
    for root in sorted(roots):
        if not unique or abs(root - unique[-1]) > 1e-6:
            unique.append(root)
    if not unique:
        return {"xirr": np.nan, "roots": [], "status": "NO_ROOT",
                "cashflows": cf, "npv_at_zero": npv(0.0)}
    status = "UNIQUE_ROOT" if len(unique) == 1 else "MULTIPLE_ROOTS"
    return {"xirr": unique[0] if len(unique) == 1 else np.nan,
            "roots": unique, "status": status, "cashflows": cf,
            "npv_at_zero": npv(0.0)}


def modified_dietz(cashflows: pd.DataFrame, initial_value: float,
                   ending_value: float, valuation_date: str | pd.Timestamp) -> dict:
    initial_value, ending_value = float(initial_value), float(ending_value)
    end_date = pd.to_datetime(valuation_date, errors="coerce", utc=True)
    if not np.isfinite(initial_value) or initial_value < 0 or not np.isfinite(ending_value) or ending_value < 0:
        raise ValueError("Portfolio values harus finite dan tidak negatif.")
    if pd.isna(end_date):
        raise ValueError("Valuation date tidak valid.")
    flows = cashflows.copy()
    flows["Date"] = pd.to_datetime(flows["Date"], errors="coerce", utc=True)
    flows["External Flow"] = pd.to_numeric(flows["External Flow"], errors="coerce")
    flows = flows.dropna(subset=["Date", "External Flow"])
    if flows.empty:
        raise ValueError("Minimal satu external flow diperlukan.")
    start_date = flows["Date"].min()
    days = (end_date - start_date).total_seconds() / 86400
    if days <= 0 or (flows["Date"] > end_date).any():
        raise ValueError("Periksa tanggal arus kas dan valuation date.")
    elapsed = (flows["Date"] - start_date).dt.total_seconds() / 86400
    weights = (days - elapsed) / days
    net_flow = float(flows["External Flow"].sum())
    denominator = initial_value + float((weights * flows["External Flow"]).sum())
    if denominator <= 0:
        raise ValueError("Modified Dietz denominator harus positif.")
    numerator = ending_value - initial_value - net_flow
    return {"return": numerator / denominator, "pnl": numerator,
            "net_external_flows": net_flow, "weighted_capital": denominator,
            "period_days": days}


def cashflow_analytics_page() -> None:
    st.title("PORTFOLIO CASH FLOW & MONEY-WEIGHTED RETURN")
    st.caption("External contributions/withdrawals · XIRR · Modified Dietz · dated cash-flow audit.")
    st.info("Masukkan External Flow dari perspektif portofolio: kontribusi/deposit positif, withdrawal negatif. Angka awal dan akhir adalah nilai portofolio, bukan arus kas eksternal.")
    template = pd.DataFrame(columns=["Date", "External Flow"])
    st.download_button("DOWNLOAD CASH FLOW TEMPLATE", template.to_csv(index=False).encode(),
                       "ulil_portfolio_cashflows_template.csv", "text/csv")
    upload = st.file_uploader("Upload dated external cash flows CSV", type=["csv"],
                              key="ulil_cashflow_upload")
    a, b, c = st.columns(3)
    with a:
        initial = st.number_input("Initial portfolio value", min_value=0.0, value=100000000.0,
                                  step=1000000.0, key="ulil_cf_initial")
    with b:
        ending = st.number_input("Ending portfolio value", min_value=0.0, value=110000000.0,
                                 step=1000000.0, key="ulil_cf_ending")
    with c:
        valuation_date = st.date_input("Valuation date", key="ulil_cf_valuation")
    if upload is None:
        st.caption("Unggah cash-flow CSV untuk menghitung return berbobot uang. Tidak ada arus kas contoh yang digunakan sebagai hasil.")
        return
    try:
        flows = prepare_external_flows(pd.read_csv(upload))
        xr = xirr(flows, initial, ending, pd.Timestamp(valuation_date))
        md = modified_dietz(flows, initial, ending, pd.Timestamp(valuation_date))
        cols = st.columns(4)
        cols[0].metric("MODIFIED DIETZ", f"{md['return']:.2%}")
        cols[1].metric("PERIOD P&L", f"{md['pnl']:,.2f}")
        cols[2].metric("NET EXTERNAL FLOWS", f"{md['net_external_flows']:,.2f}")
        cols[3].metric("PERIOD DAYS", f"{md['period_days']:,.0f}")
        if xr["status"] == "UNIQUE_ROOT":
            st.metric("ANNUALIZED XIRR", f"{xr['xirr']:.2%}")
        elif xr["status"] == "MULTIPLE_ROOTS":
            st.warning("Arus kas non-konvensional menghasilkan beberapa akar XIRR. Tidak ditampilkan satu angka XIRR yang menyesatkan.")
            st.write("Candidate roots:", [f"{v:.2%}" for v in xr["roots"]])
        else:
            st.warning("Tidak ditemukan akar XIRR pada rentang pencarian. Periksa urutan dan tanda arus kas.")
        cf = xr["cashflows"].copy()
        fig = go.Figure(go.Bar(x=cf["Date"], y=cf["Cash Flow"], name="Investor cash flow"))
        fig.update_layout(template="plotly_dark", height=340, title="Investor-perspective dated cash flows",
                          yaxis_title="Cash flow")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(flows, use_container_width=True, hide_index=True)
        st.download_button("EXPORT XIRR CASH FLOW AUDIT CSV", cf.to_csv(index=False).encode(),
                           "ulil_xirr_cashflow_audit.csv", "text/csv")
        st.download_button("EXPORT CASH FLOW SUMMARY CSV",
                           pd.DataFrame([{"XIRR": xr["xirr"], "XIRR status": xr["status"],
                                          "XIRR candidate roots": len(xr["roots"]),
                                          "Modified Dietz": md["return"], "Period P&L": md["pnl"],
                                          "Net external flows": md["net_external_flows"],
                                          "Weighted capital": md["weighted_capital"],
                                          "Valuation date": str(valuation_date)}]).to_csv(index=False).encode(),
                           "ulil_cashflow_return_summary.csv", "text/csv")
    except Exception as exc:
        st.error(f"Cash-flow analysis failed: {exc}")
    st.caption("XIRR is annualized using actual elapsed days/365. Modified Dietz is a period return estimate. Multiple XIRR roots can occur with non-conventional cash flows. Fees, taxes, FX conversion and unreported external flows are not inferred.")
