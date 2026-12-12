from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import brentq


REQUIRED_FLOW_COLUMNS = ["Date", "External Flow"]


def normalize_nav_history(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"as_of", "nav", "currency"}
    if frame is None or not required.issubset(frame.columns):
        raise ValueError("NAV history wajib memiliki kolom as_of, nav, currency.")
    data = frame.loc[:, ["as_of", "nav", "currency"]].copy()
    data["Date"] = pd.to_datetime(data["as_of"], errors="coerce", utc=True)
    data["NAV"] = pd.to_numeric(data["nav"], errors="coerce")
    data["Currency"] = data["currency"].astype(str).str.strip().str.upper()
    if data["Date"].isna().any() or data["NAV"].isna().any():
        raise ValueError("Tanggal dan NAV harus valid.")
    if not np.isfinite(data["NAV"].to_numpy(dtype=float)).all() or (data["NAV"] <= 0).any():
        raise ValueError("NAV harus finite dan positif.")
    if data["Currency"].eq("").any() or data["Currency"].nunique() != 1:
        raise ValueError("Riwayat NAV harus menggunakan satu base currency.")
    data = data.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    if len(data) < 2:
        raise ValueError("Minimal dua NAV snapshot pada tanggal berbeda diperlukan.")
    return data[["Date", "NAV", "Currency"]]


def normalize_external_flows(frame: pd.DataFrame, start: pd.Timestamp,
                             end: pd.Timestamp) -> pd.DataFrame:
    missing = [c for c in REQUIRED_FLOW_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Kolom external cash flow wajib hilang: " + ", ".join(missing))
    data = frame.loc[:, REQUIRED_FLOW_COLUMNS].copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    data["External Flow"] = pd.to_numeric(data["External Flow"], errors="coerce")
    if data["Date"].isna().any() or data["External Flow"].isna().any():
        raise ValueError("Tanggal dan External Flow harus valid.")
    if not np.isfinite(data["External Flow"].to_numpy(dtype=float)).all():
        raise ValueError("External Flow harus finite.")
    if ((data["Date"] < start) | (data["Date"] > end)).any():
        raise ValueError("External cash flow harus berada dalam rentang NAV snapshots.")
    return data.groupby("Date", as_index=False)["External Flow"].sum().sort_values("Date").reset_index(drop=True)


def linked_modified_dietz(nav_history: pd.DataFrame, external_flows: pd.DataFrame) -> dict[str, Any]:
    nav = normalize_nav_history(nav_history)
    flows = normalize_external_flows(external_flows, nav["Date"].iloc[0], nav["Date"].iloc[-1])
    rows = []
    linked_growth = 1.0
    for i in range(1, len(nav)):
        start_row, end_row = nav.iloc[i - 1], nav.iloc[i]
        start, end = start_row["Date"], end_row["Date"]
        period_days = (end - start).total_seconds() / 86400.0
        if period_days <= 0:
            raise ValueError("NAV snapshots harus memiliki tanggal berurutan.")
        period_flows = flows[(flows["Date"] >= start) & (flows["Date"] <= end)].copy()
        elapsed = (period_flows["Date"] - start).dt.total_seconds() / 86400.0
        weights = (period_days - elapsed) / period_days
        net_flow = float(period_flows["External Flow"].sum())
        weighted_flow = float((weights * period_flows["External Flow"]).sum())
        denominator = float(start_row["NAV"]) + weighted_flow
        if denominator <= 0:
            raise ValueError(f"Modified Dietz capital base tidak positif untuk {start.date()}–{end.date()}.")
        pnl = float(end_row["NAV"]) - float(start_row["NAV"]) - net_flow
        period_return = pnl / denominator
        if not np.isfinite(period_return) or period_return <= -1:
            raise ValueError("Period return tidak valid atau menyebabkan NAV growth non-positif.")
        linked_growth *= (1.0 + period_return)
        rows.append({
            "Start Date": start.date().isoformat(), "End Date": end.date().isoformat(),
            "Start NAV": float(start_row["NAV"]), "End NAV": float(end_row["NAV"]),
            "External Flows": net_flow, "Weighted External Flows": weighted_flow,
            "Period P&L": pnl, "Modified Dietz Return": period_return,
            "Period Days": period_days,
        })
    periods = pd.DataFrame(rows)
    total_days = (nav["Date"].iloc[-1] - nav["Date"].iloc[0]).total_seconds() / 86400.0
    total_return = linked_growth - 1.0
    annualized = (linked_growth ** (365.0 / total_days) - 1.0) if total_days > 0 and linked_growth > 0 else np.nan
    return {"periods": periods, "linked_return": total_return,
            "annualized_linked_return": annualized, "period_days": total_days,
            "currency": nav["Currency"].iloc[0], "nav": nav, "flows": flows}


def money_weighted_return(nav_history: pd.DataFrame, external_flows: pd.DataFrame) -> dict[str, Any]:
    nav = normalize_nav_history(nav_history)
    flows = normalize_external_flows(external_flows, nav["Date"].iloc[0], nav["Date"].iloc[-1])
    start, end = nav.iloc[0], nav.iloc[-1]
    dated = [(start["Date"], -float(start["NAV"]))]
    dated.extend((row["Date"], -float(row["External Flow"])) for _, row in flows.iterrows())
    dated.append((end["Date"], float(end["NAV"])))
    cf = pd.DataFrame(dated, columns=["Date", "Investor Cash Flow"])
    cf = cf.groupby("Date", as_index=False)["Investor Cash Flow"].sum().sort_values("Date")
    amounts = cf["Investor Cash Flow"].to_numpy(dtype=float)
    origin = cf["Date"].iloc[0]
    years = ((cf["Date"] - origin).dt.total_seconds() / (365.0 * 86400.0)).to_numpy()
    if not (np.any(amounts < 0) and np.any(amounts > 0)):
        return {"xirr": np.nan, "roots": [], "status": "NO_SIGN_CHANGE", "cashflows": cf}
    def npv(rate: float) -> float:
        return float(np.sum(amounts / np.power(1.0 + rate, years)))
    grid = np.concatenate((np.linspace(-0.9999, 1.0, 700),
                           np.expm1(np.linspace(np.log(2.0), np.log(1001.0), 400))))
    values = [npv(float(rate)) for rate in grid]
    roots = []
    for i in range(len(grid) - 1):
        left, right, fl, fr = float(grid[i]), float(grid[i + 1]), values[i], values[i + 1]
        if not np.isfinite(fl) or not np.isfinite(fr):
            continue
        if fl == 0:
            roots.append(left)
        elif fl * fr < 0:
            try:
                roots.append(float(brentq(npv, left, right, maxiter=500)))
            except (ValueError, RuntimeError):
                pass
    unique = []
    for root in sorted(roots):
        if not unique or abs(root - unique[-1]) > 1e-6:
            unique.append(root)
    return {"xirr": unique[0] if len(unique) == 1 else np.nan,
            "roots": unique, "status": "UNIQUE_ROOT" if len(unique) == 1 else
            ("MULTIPLE_ROOTS" if unique else "NO_ROOT"), "cashflows": cf}


def institutional_performance_page() -> None:
    from institutional_nav import load_nav_history
    from portfolio_ledger import list_accounts

    st.title("INSTITUTIONAL PERFORMANCE & RETURN ATTRIBUTION")
    st.caption("Links saved daily NAV snapshots with explicitly classified external contributions and withdrawals.")
    accounts = list_accounts()
    if not accounts:
        st.info("Belum ada portfolio account.")
        return
    selected = st.selectbox("Portfolio account", [a["account_id"] for a in accounts],
        format_func=lambda x: next((f'{a["account_id"]} · {a["account_name"]}' for a in accounts if a["account_id"] == x), x))
    history = load_nav_history(selected)
    if len(history) < 2:
        st.warning("Simpan minimal dua daily NAV snapshots pada tanggal berbeda melalui Institutional NAV & Valuation Control.")
        return
    st.download_button("DOWNLOAD EXTERNAL CASH FLOW TEMPLATE",
        pd.DataFrame(columns=REQUIRED_FLOW_COLUMNS).to_csv(index=False).encode(),
        "ulil_institutional_external_flows_template.csv", "text/csv")
    st.info("Gunakan perspektif portofolio: deposit/kontribusi positif; withdrawal/distribusi negatif. Trade BUY/SELL dan dividen yang sudah masuk NAV bukan external flows.")
    upload = st.file_uploader("Upload external contribution / withdrawal CSV", type=["csv"], key="ulil_inst_performance_flows")
    if upload is None:
        st.dataframe(history, use_container_width=True, hide_index=True)
        return
    try:
        flows = pd.read_csv(upload)
        result = linked_modified_dietz(history, flows)
        xirr_result = money_weighted_return(history, flows)
        a, b, c, d = st.columns(4)
        a.metric("LINKED MODIFIED DIETZ", f'{result["linked_return"]:.2%}')
        b.metric("ANNUALIZED LINKED RETURN", f'{result["annualized_linked_return"]:.2%}')
        c.metric("MONEY-WEIGHTED XIRR", f'{xirr_result["xirr"]:.2%}' if xirr_result["status"] == "UNIQUE_ROOT" else xirr_result["status'])
        d.metric("PERIOD", f'{result["period_days"]:.0f} days')
        st.subheader("Sub-period performance")
        st.dataframe(result["periods"], use_container_width=True, hide_index=True)
        st.subheader("Investor-perspective cash flows")
        st.dataframe(xirr_result["cashflows"], use_container_width=True, hide_index=True)
        if xirr_result["status"] == "MULTIPLE_ROOTS":
            st.warning("Multiple XIRR roots detected; a single annualized return would be misleading.")
            st.write([f"{r:.2%}" for r in xirr_result["roots"]])
        elif xirr_result["status"] == "NO_ROOT":
            st.warning("No XIRR root found in the supported search interval.")
        st.download_button("EXPORT PERFORMANCE PERIODS CSV",
            result["periods"].to_csv(index=False).encode(), "ulil_institutional_performance_periods.csv", "text/csv")
        st.download_button("EXPORT INVESTOR CASH FLOW AUDIT CSV",
            xirr_result["cashflows"].to_csv(index=False).encode(), "ulil_institutional_investor_cashflows.csv", "text/csv")
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(str(exc))
    st.caption("Linked Modified Dietz is a flow-weighted approximation to TWR, not an exact valuation-at-every-flow TWR. For exact TWR, create NAV snapshots immediately before/after every external flow. XIRR is annualized on actual elapsed days/365. Multi-currency and benchmark attribution are not inferred.")
