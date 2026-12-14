from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import brentq


def prepare_external_flows(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"Date", "External Flow"}
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("CSV arus kas harus berupa DataFrame yang tidak kosong.")
    if frame.columns.has_duplicates:
        raise ValueError("Kolom cash flow tidak boleh duplikat.")
    if not required.issubset(frame.columns):
        raise ValueError("CSV wajib memuat kolom Date dan External Flow.")
    data = frame.loc[:, ["Date", "External Flow"]].copy()
    if data["External Flow"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("External Flow tidak boleh berisi nilai boolean.")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    data["External Flow"] = pd.to_numeric(data["External Flow"], errors="coerce")
    if data[["Date", "External Flow"]].isna().any().any():
        raise ValueError("Date dan External Flow harus valid; baris tidak boleh diabaikan.")
    data = data.sort_values("Date")
    if data.empty:
        raise ValueError("Tidak ada arus kas eksternal yang valid.")
    if not np.isfinite(data["External Flow"].to_numpy(dtype=float)).all():
        raise ValueError("External Flow harus berupa angka finite.")
    data = data.groupby("Date", as_index=False)["External Flow"].sum()
    if not np.isfinite(data["External Flow"].to_numpy(dtype=float)).all():
        raise ValueError("Agregasi External Flow overflowed.")
    gross_flow = float(data["External Flow"].abs().sum())
    if not np.isfinite(gross_flow):
        raise ValueError("Gross external flow aggregation overflowed.")
    if np.isclose(gross_flow, 0.0):
        raise ValueError("Setidaknya satu arus kas eksternal harus non-zero.")
    return data


def xirr(cashflows: pd.DataFrame, initial_value: float,
         ending_value: float, valuation_date: str | pd.Timestamp) -> dict:
    """Annualized money-weighted return. External flows use portfolio perspective."""
    if any(isinstance(value, (bool, np.bool_)) for value in (initial_value, ending_value)):
        raise ValueError("Portfolio values must be numeric, not boolean.")
    initial_value = float(initial_value)
    ending_value = float(ending_value)
    end_date = pd.to_datetime(valuation_date, errors="coerce", utc=True)
    if not np.isfinite(initial_value) or initial_value < 0:
        raise ValueError("Initial portfolio value harus finite dan tidak negatif.")
    if not np.isfinite(ending_value) or ending_value < 0:
        raise ValueError("Ending portfolio value harus finite dan tidak negatif.")
    if pd.isna(end_date):
        raise ValueError("Valuation date tidak valid.")
    if not isinstance(cashflows, pd.DataFrame):
        raise ValueError("Cashflows must be supplied as a pandas DataFrame.")
    flows = cashflows.copy()
    if flows.empty or flows.columns.has_duplicates:
        raise ValueError("Cashflows harus berupa DataFrame non-empty dengan kolom unik.")
    if not {"Date", "External Flow"}.issubset(flows.columns):
        raise ValueError("Cashflows harus memiliki Date dan External Flow.")
    if flows["External Flow"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("External Flow must not contain boolean values.")
    flows["Date"] = pd.to_datetime(flows["Date"], errors="coerce", utc=True)
    flows["External Flow"] = pd.to_numeric(flows["External Flow"], errors="coerce")
    if flows[["Date", "External Flow"]].isna().any().any():
        raise ValueError("Cashflow dates and amounts must all be valid.")
    if not np.isfinite(flows["External Flow"].to_numpy(dtype=float)).all():
        raise ValueError("Cashflow amounts must be finite.")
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
    if not np.isfinite(amounts).all():
        raise ValueError("Aggregated investor cash flows overflowed.")
    if not (np.any(amounts < 0) and np.any(amounts > 0)):
        raise ValueError("XIRR membutuhkan setidaknya satu arus kas negatif dan satu positif.")
    years = ((cf["Date"] - start_date).dt.total_seconds() / (365.0 * 86400.0)).to_numpy()

    def npv(rate: float) -> float:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            result = float(np.sum(amounts / np.power(1.0 + rate, years)))
        return result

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
        elif np.signbit(fl) != np.signbit(fr):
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
    if any(isinstance(value, (bool, np.bool_)) for value in (initial_value, ending_value)):
        raise ValueError("Portfolio values must be numeric, not boolean.")
    initial_value, ending_value = float(initial_value), float(ending_value)
    end_date = pd.to_datetime(valuation_date, errors="coerce", utc=True)
    if not np.isfinite(initial_value) or initial_value < 0 or not np.isfinite(ending_value) or ending_value < 0:
        raise ValueError("Portfolio values harus finite dan tidak negatif.")
    if pd.isna(end_date):
        raise ValueError("Valuation date tidak valid.")
    if not isinstance(cashflows, pd.DataFrame) or cashflows.empty or cashflows.columns.has_duplicates:
        raise ValueError("Cashflows harus berupa DataFrame non-empty dengan kolom unik.")
    if not {"Date", "External Flow"}.issubset(cashflows.columns):
        raise ValueError("Cashflows harus memiliki Date dan External Flow.")
    flows = cashflows.copy()
    if flows["External Flow"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("External Flow must not contain boolean values.")
    flows["Date"] = pd.to_datetime(flows["Date"], errors="coerce", utc=True)
    flows["External Flow"] = pd.to_numeric(flows["External Flow"], errors="coerce")
    if flows[["Date", "External Flow"]].isna().any().any() or not np.isfinite(flows["External Flow"].to_numpy(dtype=float)).all():
        raise ValueError("Cashflow dates and amounts must all be valid and finite.")
    start_date = flows["Date"].min()
    days = (end_date - start_date).total_seconds() / 86400
    if days <= 0 or (flows["Date"] > end_date).any():
        raise ValueError("Periksa tanggal arus kas dan valuation date.")
    elapsed = (flows["Date"] - start_date).dt.total_seconds() / 86400
    weights = (days - elapsed) / days
    weighted_flows = weights.to_numpy(dtype=float) * flows["External Flow"].to_numpy(dtype=float)
    net_flow = float(flows["External Flow"].sum())
    denominator = initial_value + float(weighted_flows.sum())
    numerator = ending_value - initial_value - net_flow
    result_values = np.array([net_flow, denominator, numerator, days], dtype=float)
    if not np.isfinite(weighted_flows).all() or not np.isfinite(result_values).all():
        raise ValueError("Modified Dietz cash-flow calculation overflowed.")
    if denominator <= 0:
        raise ValueError("Modified Dietz denominator harus positif.")
    period_return = numerator / denominator
    if not np.isfinite(period_return):
        raise ValueError("Modified Dietz return calculation overflowed.")
    return {"return": period_return, "pnl": numerator,
            "net_external_flows": net_flow, "weighted_capital": denominator,
            "period_days": days}



def ledger_external_flows(snapshot: dict) -> pd.DataFrame:
    """Extract only explicit external cash adjustments from the paper portfolio ledger.

    BUY/SELL trade settlements and DIVIDEND income are deliberately excluded:
    they are investment activity/return, not investor contributions or withdrawals.
    """
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("transactions"), list):
        raise ValueError("Portfolio ledger snapshot tidak valid.")
    rows = []
    for tx in snapshot["transactions"]:
        if not isinstance(tx, dict):
            raise ValueError("Portfolio ledger transaction tidak valid.")
        if str(tx.get("side", "")).strip().upper() != "CASH_ADJUSTMENT":
            continue
        rows.append({"Date": tx.get("timestamp_utc"), "External Flow": tx.get("cash_delta")})
    if not rows:
        raise ValueError("Ledger belum memiliki external cash adjustment; BUY/SELL dan dividend tidak dihitung sebagai external flow.")
    return prepare_external_flows(pd.DataFrame(rows))


def _time_weighted_return_panel() -> None:
    st.subheader("Institutional time-weighted return (geometrically linked)")
    st.caption("Upload dated portfolio valuations. External flow is assumed to occur at period-end and is excluded from that subperiod's investment return.")
    try:
        try:
            from .time_weighted_return import calculate_time_weighted_return
        except ImportError:
            from time_weighted_return import calculate_time_weighted_return
        template = pd.DataFrame([
            {"Date": "2025-01-01", "Portfolio Value": 100000000.0, "External Flow": 0.0},
            {"Date": "2025-02-01", "Portfolio Value": 112000000.0, "External Flow": 10000000.0},
        ])
        st.download_button("DOWNLOAD TWR VALUATION TEMPLATE", template.to_csv(index=False).encode(),
                           "ulil_time_weighted_return_template.csv", "text/csv")
        upload = st.file_uploader("Upload periodic portfolio valuations CSV", type=["csv"],
                                  key="ulil_twr_valuation_upload")
        if upload is None:
            return
        detail, summary = calculate_time_weighted_return(pd.read_csv(upload))
        a, b, c = st.columns(3)
        a.metric("CHAIN-LINKED TWR", f"{summary['time_weighted_return']:.2%}")
        b.metric("SUBPERIODS", f"{summary['subperiod_count']:,}")
        c.metric("NET EXTERNAL FLOWS", f"{summary['net_external_flows']:,.2f}")
        st.dataframe(detail, use_container_width=True, hide_index=True)
        st.download_button("EXPORT TWR AUDIT CSV", detail.to_csv(index=False).encode(),
                           "ulil_time_weighted_return_audit.csv", "text/csv")
        st.download_button("EXPORT TWR SUMMARY CSV", pd.DataFrame([summary]).to_csv(index=False).encode(),
                           "ulil_time_weighted_return_summary.csv", "text/csv")
    except Exception as exc:
        st.error(f"Time-weighted return calculation failed: {type(exc).__name__}: {exc}")


def cashflow_analytics_page() -> None:
    st.title("PORTFOLIO CASH FLOW & MONEY-WEIGHTED RETURN")
    st.caption("External contributions/withdrawals · XIRR · Modified Dietz · geometrically linked time-weighted return.")
    with st.expander("TIME-WEIGHTED RETURN ANALYSIS", expanded=False):
        _time_weighted_return_panel()
    st.info("Masukkan External Flow dari perspektif portofolio: kontribusi/deposit positif, withdrawal negatif. Angka awal dan akhir adalah nilai portofolio, bukan arus kas eksternal.")
    source = st.radio("Cash-flow source", ["Portfolio ledger", "CSV upload"], horizontal=True,
                      key="ulil_cashflow_source")
    flows = None
    if source == "Portfolio ledger":
        try:
            try:
                from .portfolio_ledger import list_accounts, account_snapshot
            except ImportError:
                from portfolio_ledger import list_accounts, account_snapshot
            accounts = list_accounts()
            if not accounts:
                st.warning("Belum ada portfolio ledger account.")
                return
            labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
            selected = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x],
                                    key="ulil_cashflow_account")
            snapshot = account_snapshot(selected)
            try:
                flows = ledger_external_flows(snapshot)
                st.caption("Sumber ledger: hanya CASH_ADJUSTMENT yang eksplisit. BUY/SELL settlement dan DIVIDEND dikecualikan agar tidak salah diklasifikasikan sebagai setoran investor.")
                st.dataframe(flows, use_container_width=True, hide_index=True)
            except ValueError as exc:
                st.info(str(exc))
        except (ImportError, ValueError, OSError) as exc:
            st.error(f"Portfolio ledger tidak dapat dibaca: {exc}")
            return
    else:
        template = pd.DataFrame(columns=["Date", "External Flow"])
        st.download_button("DOWNLOAD CASH FLOW TEMPLATE", template.to_csv(index=False).encode(),
                           "ulil_portfolio_cashflows_template.csv", "text/csv")
        upload = st.file_uploader("Upload dated external cash flows CSV", type=["csv"],
                                  key="ulil_cashflow_upload")
        if upload is not None:
            try:
                flows = prepare_external_flows(pd.read_csv(upload))
            except (ValueError, pd.errors.ParserError) as exc:
                st.error(f"Cash-flow CSV tidak valid: {exc}")
                return
    a, b, c = st.columns(3)
    with a:
        initial = st.number_input("Initial portfolio value", min_value=0.0, value=100000000.0,
                                  step=1000000.0, key="ulil_cf_initial")
    with b:
        ending = st.number_input("Ending portfolio value", min_value=0.0, value=110000000.0,
                                 step=1000000.0, key="ulil_cf_ending")
    with c:
        valuation_date = st.date_input("Valuation date", key="ulil_cf_valuation")
    if flows is None:
        st.caption("Pilih akun dengan external cash adjustment atau unggah CSV yang tervalidasi. Tidak ada arus kas contoh yang digunakan sebagai hasil.")
        return
    try:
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
