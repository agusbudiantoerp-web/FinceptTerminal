from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


ALIASES = {
    "Revenue": ["Total Revenue", "Operating Revenue", "Revenue"],
    "Gross Profit": ["Gross Profit"],
    "Operating Income": ["Operating Income", "Operating Income Loss"],
    "EBITDA": ["EBITDA", "Normalized EBITDA"],
    "Net Income": ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"],
    "Total Assets": ["Total Assets"],
    "Total Liabilities": ["Total Liabilities Net Minority Interest", "Total Liabilities"],
    "Equity": ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"],
    "Cash": ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "Cash"],
    "Total Debt": ["Total Debt", "Long Term Debt And Capital Lease Obligation"],
    "Current Assets": ["Current Assets"],
    "Current Liabilities": ["Current Liabilities"],
    "Operating Cash Flow": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "Capital Expenditure": ["Capital Expenditure", "Capital Expenditures"],
    "Free Cash Flow": ["Free Cash Flow"],
}


def _row_value(frame: pd.DataFrame | None, candidates: list[str], period):
    if frame is None or frame.empty:
        return np.nan
    for label in candidates:
        if label in frame.index and period in frame.columns:
            value = pd.to_numeric(pd.Series([frame.loc[label, period]]), errors="coerce").iloc[0]
            if pd.notna(value) and np.isfinite(float(value)):
                return float(value)
    return np.nan


def build_fundamental_panel(income: pd.DataFrame | None, balance: pd.DataFrame | None,
                            cashflow: pd.DataFrame | None) -> pd.DataFrame:
    """Build comparable period-level statement metrics without filling missing provider values."""
    frames = [x for x in (income, balance, cashflow) if x is not None and not x.empty]
    periods = sorted(set().union(*(set(x.columns) for x in frames)), key=lambda x: str(x), reverse=True)
    rows = []
    for period in periods:
        raw = {}
        for key in ALIASES:
            source = income if key in {"Revenue", "Gross Profit", "Operating Income", "EBITDA", "Net Income"} else (
                balance if key in {"Total Assets", "Total Liabilities", "Equity", "Cash", "Total Debt", "Current Assets", "Current Liabilities"}
                else cashflow
            )
            raw[key] = _row_value(source, ALIASES[key], period)
        if np.isfinite(raw["Operating Cash Flow"]) and np.isfinite(raw["Capital Expenditure"]):
            raw["Free Cash Flow"] = raw["Operating Cash Flow"] + raw["Capital Expenditure"]
        metrics = dict(raw)
        def ratio(numerator, denominator, scale=1.0):
            return numerator / denominator * scale if np.isfinite(numerator) and np.isfinite(denominator) and denominator != 0 else np.nan
        metrics.update({
            "Gross Margin (%)": ratio(raw["Gross Profit"], raw["Revenue"], 100),
            "Operating Margin (%)": ratio(raw["Operating Income"], raw["Revenue"], 100),
            "Net Margin (%)": ratio(raw["Net Income"], raw["Revenue"], 100),
            "ROA (%)": ratio(raw["Net Income"], raw["Total Assets"], 100),
            "ROE (%)": ratio(raw["Net Income"], raw["Equity"], 100),
            "Debt / Equity (x)": ratio(raw["Total Debt"], raw["Equity"]),
            "Liabilities / Assets (%)": ratio(raw["Total Liabilities"], raw["Total Assets"], 100),
            "Balance Sheet Check Difference": (raw["Total Assets"] - raw["Total Liabilities"] - raw["Equity"])
                if np.isfinite(raw["Total Assets"]) and np.isfinite(raw["Total Liabilities"]) and np.isfinite(raw["Equity"]) else np.nan,
            "Balance Sheet Check (% Assets)": ratio(
                raw["Total Assets"] - raw["Total Liabilities"] - raw["Equity"],
                raw["Total Assets"], 100
            ) if np.isfinite(raw["Total Liabilities"]) and np.isfinite(raw["Equity"]) else np.nan,
            "Revenue Common Size Gross Profit (%)": ratio(raw["Gross Profit"], raw["Revenue"], 100),
            "Revenue Common Size Operating Income (%)": ratio(raw["Operating Income"], raw["Revenue"], 100),
            "Revenue Common Size Net Income (%)": ratio(raw["Net Income"], raw["Revenue"], 100),
            "Assets Common Size Cash (%)": ratio(raw["Cash"], raw["Total Assets"], 100),
            "Assets Common Size Debt (%)": ratio(raw["Total Debt"], raw["Total Assets"], 100),
            "Current Ratio (x)": ratio(raw["Current Assets"], raw["Current Liabilities"]),
            "Cash Ratio (x)": ratio(raw["Cash"], raw["Current Liabilities"]),
            "Working Capital": (raw["Current Assets"] - raw["Current Liabilities"])
                if np.isfinite(raw["Current Assets"]) and np.isfinite(raw["Current Liabilities"]) else np.nan,
            "Net Debt": (raw["Total Debt"] - raw["Cash"])
                if np.isfinite(raw["Total Debt"]) and np.isfinite(raw["Cash"]) else np.nan,
            "Net Debt / EBITDA (x)": ratio(raw["Total Debt"] - raw["Cash"], raw["EBITDA"])
                if np.isfinite(raw["Total Debt"]) and np.isfinite(raw["Cash"]) else np.nan,
            "Operating Cash Flow / Net Income (x)": ratio(raw["Operating Cash Flow"], raw["Net Income"]),
            "Operating Cash Flow / EBITDA (x)": ratio(raw["Operating Cash Flow"], raw["EBITDA"]),
            "FCF Margin (%)": ratio(raw["Free Cash Flow"], raw["Revenue"], 100),
        })
        rows.append({"Period": str(period), **metrics})
    panel = pd.DataFrame(rows)
    if panel.empty:
        return panel
    # Provider periods are sorted newest-first above. Compute changes against the
    # immediately preceding available statement period, then restore that order.
    ascending = panel.iloc[::-1].reset_index(drop=True)
    for field, output in [
        ("Revenue", "Revenue Growth vs Prior Period (%)"),
        ("Net Income", "Net Income Growth vs Prior Period (%)"),
        ("Free Cash Flow", "FCF Growth vs Prior Period (%)"),
    ]:
        prior = ascending[field].shift(1)
        valid = ascending[field].notna() & prior.notna() & prior.ne(0)
        values = pd.Series(np.nan, index=ascending.index, dtype=float)
        values.loc[valid] = (ascending.loc[valid, field] / prior.loc[valid] - 1.0) * 100.0
        ascending[output] = values
    # Three-factor DuPont decomposition uses average opening/closing balance-sheet balances.
    # The oldest period has no observed opening balance and is intentionally left missing.
    ascending["Average Total Assets"] = (ascending["Total Assets"] + ascending["Total Assets"].shift(1)) / 2.0
    ascending["Average Equity"] = (ascending["Equity"] + ascending["Equity"].shift(1)) / 2.0
    def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        valid = numerator.notna() & denominator.notna() & denominator.ne(0)
        output = pd.Series(np.nan, index=ascending.index, dtype=float)
        output.loc[valid] = numerator.loc[valid] / denominator.loc[valid]
        output = output.where(np.isfinite(output), np.nan)
        return output
    ascending["DuPont Net Profit Margin (%)"] = safe_ratio(ascending["Net Income"], ascending["Revenue"]) * 100.0
    ascending["DuPont Asset Turnover (x)"] = safe_ratio(ascending["Revenue"], ascending["Average Total Assets"])
    ascending["DuPont Equity Multiplier (x)"] = safe_ratio(ascending["Average Total Assets"], ascending["Average Equity"])
    ascending["DuPont ROE (%)"] = (ascending["DuPont Net Profit Margin (%)"] / 100.0 *
        ascending["DuPont Asset Turnover (x)"] * ascending["DuPont Equity Multiplier (x)"] * 100.0)
    ascending["Average Equity ROE (%)"] = safe_ratio(ascending["Net Income"], ascending["Average Equity"]) * 100.0
    ascending["DuPont Reconciliation Difference (pp)"] = ascending["DuPont ROE (%)"] - ascending["Average Equity ROE (%)"]
    for column in ["DuPont Net Profit Margin (%)", "DuPont Asset Turnover (x)", "DuPont Equity Multiplier (x)", "DuPont ROE (%)", "Average Equity ROE (%)", "DuPont Reconciliation Difference (pp)"]:
        ascending[column] = ascending[column].where(np.isfinite(ascending[column]), np.nan)
    for field, output in [
        ("Gross Margin (%)", "Gross Margin Change (pp)"),
        ("Operating Margin (%)", "Operating Margin Change (pp)"),
        ("Net Margin (%)", "Net Margin Change (pp)"),
        ("FCF Margin (%)", "FCF Margin Change (pp)"),
    ]:
        ascending[output] = ascending[field].diff()
    return ascending.iloc[::-1].reset_index(drop=True)


def fundamental_research_page():
    st.title("FUNDAMENTAL RESEARCH & FINANCIAL QUALITY")
    st.caption("Multi-period income statement, balance sheet and cash-flow diagnostics · Provider data only")
    symbol = st.text_input("Ticker (IDX / US)", "BBCA.JK", key="fundamental_quality_ticker").strip().upper()
    frequency = st.radio("Statement frequency", ["Annual", "Quarterly"], horizontal=True)
    if not symbol:
        st.info("Masukkan ticker untuk memuat laporan keuangan.")
        return
    if st.button("LOAD FINANCIAL STATEMENTS", type="primary", key="load_fundamental_quality"):
        try:
            ticker = yf.Ticker(symbol)
            income = ticker.income_stmt if frequency == "Annual" else ticker.quarterly_income_stmt
            balance = ticker.balance_sheet if frequency == "Annual" else ticker.quarterly_balance_sheet
            cashflow = ticker.cashflow if frequency == "Annual" else ticker.quarterly_cashflow
            panel = build_fundamental_panel(income, balance, cashflow)
            st.session_state["fundamental_panel"] = panel
            st.session_state["fundamental_symbol"] = symbol
            st.session_state["fundamental_frequency"] = frequency
        except Exception as exc:
            st.error(f"Provider tidak dapat memuat laporan: {type(exc).__name__}: {exc}")
            return
    panel = st.session_state.get("fundamental_panel", pd.DataFrame())
    if panel.empty or st.session_state.get("fundamental_symbol") != symbol or st.session_state.get("fundamental_frequency") != frequency:
        st.info("Tekan LOAD FINANCIAL STATEMENTS untuk mengambil data. Ketersediaan bergantung pada emiten dan provider.")
        return
    ratio_cols = ["Gross Margin (%)", "Operating Margin (%)", "Net Margin (%)", "ROA (%)",
                  "ROE (%)", "Debt / Equity (x)", "Liabilities / Assets (%)",
                  "Current Ratio (x)", "Cash Ratio (x)", "Net Debt / EBITDA (x)", "FCF Margin (%)"]
    st.subheader("Financial quality & balance-sheet diagnostics")
    st.dataframe(panel[["Period"] + [x for x in ratio_cols if x in panel]], use_container_width=True, hide_index=True)
    trend_cols = ["Revenue Growth vs Prior Period (%)", "Net Income Growth vs Prior Period (%)",
                  "FCF Growth vs Prior Period (%)", "Gross Margin Change (pp)",
                  "Operating Margin Change (pp)", "Net Margin Change (pp)", "FCF Margin Change (pp)"]
    st.subheader("Growth & margin trend")
    st.dataframe(panel[["Period"] + [x for x in trend_cols if x in panel]], use_container_width=True, hide_index=True)
    st.subheader("Three-factor DuPont ROE decomposition")
    dupont_cols = ["Period", "DuPont Net Profit Margin (%)", "DuPont Asset Turnover (x)", "DuPont Equity Multiplier (x)", "DuPont ROE (%)", "Average Equity ROE (%)", "DuPont Reconciliation Difference (pp)"]
    st.dataframe(panel[[x for x in dupont_cols if x in panel]], use_container_width=True, hide_index=True)
    st.caption("DuPont ROE = net profit margin × revenue / average assets × average assets / average equity. Average balances use the immediately prior available statement period; the oldest period and unavailable/zero denominators remain blank. This is a decomposition, not a forecast.")
    st.subheader("Common-size & accounting consistency")
    control_cols = ["Period", "Balance Sheet Check Difference", "Balance Sheet Check (% Assets)",
                    "Revenue Common Size Gross Profit (%)", "Revenue Common Size Operating Income (%)",
                    "Revenue Common Size Net Income (%)", "Assets Common Size Cash (%)",
                    "Assets Common Size Debt (%)"]
    controls = panel[[x for x in control_cols if x in panel]].copy()
    st.dataframe(controls, use_container_width=True, hide_index=True)
    st.caption("Balance-sheet check = total assets − total liabilities − reported equity. Selisih tidak otomatis berarti salah saji: definisi equity, non-controlling interests, dan klasifikasi provider dapat berbeda. Tinjau laporan asli sebelum menyimpulkan.")
    st.subheader("Statement line items")
    line_cols = [x for x in ALIASES if x in panel.columns]
    st.dataframe(panel[["Period"] + line_cols], use_container_width=True, hide_index=True)
    available = [x for x in ["Revenue", "Gross Profit", "Operating Income", "Net Income", "Operating Cash Flow", "Free Cash Flow"] if x in panel and panel[x].notna().any()]
    if available:
        long = panel[["Period"] + available].melt("Period", var_name="Financial line", value_name="Value").dropna()
        if not long.empty:
            fig = px.line(long, x="Period", y="Value", color="Financial line", markers=True, title=f"{symbol} · financial trend")
            fig.update_layout(template="plotly_dark", height=420)
            st.plotly_chart(fig, use_container_width=True)
    st.download_button("EXPORT FUNDAMENTAL DATA CSV", panel.to_csv(index=False).encode("utf-8"),
                       f"{symbol.lower()}_fundamental_quality.csv", "text/csv")
    st.caption("FCF dihitung sebagai operating cash flow + capital expenditure ketika kedua komponen tersedia; provider biasanya melaporkan capex sebagai angka negatif. Rasio memakai nilai pada periode yang sama, bukan rata-rata saldo. Tidak ada angka hilang yang direkayasa. Periksa mata uang, satuan, klasifikasi akun dan periode sebelum membandingkan emiten.")
