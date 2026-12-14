from __future__ import annotations

import sqlite3
from datetime import date
import pandas as pd
import streamlit as st

from portfolio_ledger import list_accounts as list_oms_accounts, account_snapshot as oms_snapshot
from fx_cash_ledger import list_accounts as list_fx_accounts, account_snapshot as fx_snapshot
from fx_cash_reconciliation import audit_fx_cash_ledger
from institutional_fx_valuation import build_multicurrency_valuation



def summarize_portfolio_ledger_activity(oms: dict) -> dict:
    """Separate investor flows, dividend income and trading cash movements."""
    transactions = oms.get("transactions", [])
    if not isinstance(transactions, list):
        raise ValueError("OMS transactions must be a list.")
    totals = {
        "external_contributions": 0.0, "external_withdrawals": 0.0,
        "dividend_income": 0.0, "buy_cash_outflow": 0.0,
        "sell_cash_inflow": 0.0, "unclassified_cash": 0.0,
        "external_flow_count": 0, "contribution_count": 0, "withdrawal_count": 0, "dividend_count": 0,
        "buy_count": 0, "sell_count": 0,
    }
    for tx in transactions:
        if not isinstance(tx, dict):
            raise ValueError("OMS transaction row must be a dictionary.")
        side = str(tx.get("side", "")).strip().upper()
        try:
            amount = float(tx.get("cash_delta", 0.0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("OMS transaction cash_delta must be numeric.") from exc
        if not __import__("math").isfinite(amount):
            raise ValueError("OMS transaction cash_delta must be finite.")
        if side == "CASH_ADJUSTMENT":
            if amount > 0:
                totals["external_contributions"] += amount
                totals["contribution_count"] += 1
            elif amount < 0:
                totals["external_withdrawals"] += abs(amount)
                totals["withdrawal_count"] += 1
            totals["external_flow_count"] += 1
        elif side == "DIVIDEND":
            totals["dividend_income"] += amount
            totals["dividend_count"] += 1
        elif side == "BUY":
            totals["buy_cash_outflow"] += abs(amount)
            totals["buy_count"] += 1
        elif side == "SELL":
            totals["sell_cash_inflow"] += amount
            totals["sell_count"] += 1
        else:
            totals["unclassified_cash"] += amount
    numeric_keys = ("external_contributions", "external_withdrawals", "dividend_income",
                    "buy_cash_outflow", "sell_cash_inflow", "unclassified_cash")
    if not all(__import__("math").isfinite(totals[k]) for k in numeric_keys):
        raise ValueError("OMS ledger activity totals overflowed.")
    totals["net_external_flow"] = totals["external_contributions"] - totals["external_withdrawals"]
    totals["net_external_flow_count"] = totals["external_flow_count"]
    return totals



def build_institutional_nav_bridge(
    cash_source: str,
    oms_cash: float,
    fx_cash_market_value: float,
    securities_market_value: float,
    base_currency: str,
    cash_reconciliation: str = "NOT_CHECKED",
    fx_base_cash_balance: float | None = None,
) -> dict:
    """Build a NAV bridge using exactly one explicit cash source to prevent double counting."""
    import math

    source = str(cash_source or "").strip().upper()
    currency = str(base_currency or "").strip().upper()
    if source not in {"OMS_LEDGER", "FX_CASH_LEDGER"}:
        raise ValueError("Cash source must be OMS_LEDGER or FX_CASH_LEDGER.")
    if not currency:
        raise ValueError("Base currency is required.")
    values = {
        "OMS cash": oms_cash,
        "FX cash market value": fx_cash_market_value,
        "Securities market value": securities_market_value,
    }
    normalized = {}
    for label, value in values.items():
        if isinstance(value, bool):
            raise ValueError(f"{label} must be a finite number.")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be a finite number.") from exc
        if not math.isfinite(number):
            raise ValueError(f"{label} must be a finite number.")
        normalized[label] = number
    if normalized["Securities market value"] < 0 or normalized["FX cash market value"] < 0:
        raise ValueError("Market values cannot be negative.")
    selected_cash = normalized["OMS cash"] if source == "OMS_LEDGER" else normalized["FX cash market value"]
    omitted_cash = normalized["FX cash market value"] if source == "OMS_LEDGER" else normalized["OMS cash"]
    if fx_base_cash_balance is None:
        cash_difference = None
    else:
        if isinstance(fx_base_cash_balance, bool):
            raise ValueError("FX base-currency cash balance must be finite.")
        try:
            fx_base_cash = float(fx_base_cash_balance)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("FX base-currency cash balance must be finite.") from exc
        if not math.isfinite(fx_base_cash):
            raise ValueError("FX base-currency cash balance must be finite.")
        cash_difference = normalized["OMS cash"] - fx_base_cash
        if not math.isfinite(cash_difference):
            raise ValueError("Cash reconciliation difference overflowed.")
    nav = selected_cash + normalized["Securities market value"]
    if not math.isfinite(nav):
        raise ValueError("NAV aggregation overflowed.")
    reconciliation = str(cash_reconciliation or "NOT_CHECKED").strip().upper()
    control_status = "CONTROLLED" if reconciliation == "MATCHED" and cash_difference is not None else "REVIEW_REQUIRED"
    components = pd.DataFrame([
        {"Component": "Cash", "Source": source, "Value": selected_cash, "Currency": currency,
         "NAV Weight (%)": selected_cash / nav * 100.0 if nav else None},
        {"Component": "Securities", "Source": "OMS_POSITIONS", "Value": normalized["Securities market value"],
         "Currency": currency, "NAV Weight (%)": normalized["Securities market value"] / nav * 100.0 if nav else None},
        {"Component": "Total NAV", "Source": "Explicit single-cash-source bridge", "Value": nav,
         "Currency": currency, "NAV Weight (%)": 100.0 if nav else None},
    ])
    return {
        "base_currency": currency, "cash_source": source, "selected_cash": selected_cash,
        "omitted_alternative_cash": omitted_cash, "securities_market_value": normalized["Securities market value"],
        "nav": nav, "cash_reconciliation": reconciliation,
        "nav_control_status": control_status,
        "cash_reconciliation_difference": cash_difference,
        "double_counting_prevented": True, "components": components,
    }


def build_unified_multicurrency_view(oms: dict, fx: dict, fx_rates: pd.DataFrame,
                                     as_of: date, max_age_days: int = 3,
                                     tolerance: float = 0.01) -> dict:
    if not isinstance(oms, dict) or not isinstance(fx, dict) or not isinstance(oms.get("account"), dict) or not isinstance(fx.get("account"), dict):
        raise ValueError("OMS and FX account snapshots must be valid dictionaries.")
    if not isinstance(as_of, date):
        raise ValueError("Valuation date must be a date.")
    base = str(oms["account"]["currency"]).strip().upper()
    fx_base = str(fx["account"]["base_currency"]).strip().upper()
    if base != fx_base:
        raise ValueError(f"Base currency berbeda: OMS {base}, FX ledger {fx_base}.")
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
        raise ValueError("Maximum FX age must be a non-negative whole number.")
    if isinstance(tolerance, bool):
        raise ValueError("Cash reconciliation tolerance must be finite and non-negative.")
    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Cash reconciliation tolerance must be finite and non-negative.") from exc
    if not pd.notna(tolerance) or not __import__("math").isfinite(tolerance) or tolerance < 0:
        raise ValueError("Cash reconciliation tolerance must be finite and non-negative.")
    if not isinstance(fx_rates, pd.DataFrame) or fx_rates.columns.has_duplicates:
        raise ValueError("FX rates must be a DataFrame with unique column names.")
    required = {"Currency", "Rate to Base", "Valuation Date"}
    if not required.issubset(fx_rates.columns):
        raise ValueError("FX CSV wajib memiliki Currency, Rate to Base, Valuation Date.")
    rates = fx_rates[list(required)].copy()
    rates["Currency"] = rates["Currency"].astype(str).str.strip().str.upper()
    rates["Rate to Base"] = pd.to_numeric(rates["Rate to Base"], errors="coerce")
    parsed = pd.to_datetime(rates["Valuation Date"], errors="coerce", utc=True)
    if rates["Currency"].eq("").any() or rates["Currency"].duplicated().any():
        raise ValueError("Currency FX kosong atau duplikat.")
    if rates["Rate to Base"].isna().any() or not __import__("numpy").isfinite(rates["Rate to Base"].to_numpy(dtype=float)).all() or (rates["Rate to Base"] <= 0).any():
        raise ValueError("FX rate harus finite, numerik dan positif.")
    if parsed.isna().any() or (parsed.dt.date > as_of).any():
        raise ValueError("Tanggal FX tidak valid atau setelah tanggal valuasi.")
    rates["Valuation Date"] = parsed.dt.date.astype(str)
    rates["Age (Days)"] = [(as_of - date.fromisoformat(x)).days for x in rates["Valuation Date"]]
    rates["Status"] = rates["Age (Days)"].map(lambda x: "STALE" if x > max_age_days else "CURRENT")
    rate_map = rates.set_index("Currency").to_dict("index")
    if base not in rate_map:
        raise ValueError(f"FX rate base currency {base} wajib tersedia.")
    if abs(float(rate_map[base]["Rate to Base"]) - 1.0) > 1e-9:
        raise ValueError(f"FX rate base currency {base} harus 1.0.")
    if not isinstance(fx.get("balances"), list):
        raise ValueError("FX account balances must be a list.")
    rows = []
    missing = []
    for row in fx["balances"]:
        if not isinstance(row, dict) or not {"currency", "quantity", "average_cost_to_base", "base_cost"}.issubset(row):
            raise ValueError("Each FX balance requires currency, quantity, average_cost_to_base and base_cost.")
        cur = str(row["currency"]).strip().upper()
        if cur not in rate_map:
            missing.append(cur)
            continue
        try:
            quantity, average_cost, carrying_cost = float(row["quantity"]), float(row["average_cost_to_base"]), float(row["base_cost"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"FX balance values must be numeric for {cur}.") from exc
        if not pd.Series([quantity, average_cost, carrying_cost]).map(__import__("math").isfinite).all():
            raise ValueError(f"FX balance values must be finite for {cur}.")
        rate = float(rate_map[cur]["Rate to Base"])
        market_value = quantity * rate
        unrealized = market_value - carrying_cost
        if not __import__("math").isfinite(market_value) or not __import__("math").isfinite(unrealized):
            raise ValueError(f"FX valuation overflowed for {cur}.")
        rows.append({"Currency": cur, "Quantity": quantity,
            "Average Cost (Base)": average_cost,
            "Carrying Cost (Base)": carrying_cost,
            "FX Rate to Base": rate, "Market Value (Base)": market_value,
            "Unrealized FX vs Carrying Cost (Base)": unrealized,
            "FX Date": rate_map[cur]["Valuation Date"], "FX Age (Days)": rate_map[cur]["Age (Days)"],
            "FX Status": rate_map[cur]["Status"]})
    if missing:
        raise ValueError("FX rates belum tersedia untuk currency: " + ", ".join(sorted(missing)))
    cash_frame = pd.DataFrame(rows)
    fx_cash_value = float(cash_frame["Market Value (Base)"].sum()) if not cash_frame.empty else 0.0
    fx_carrying_cost = float(cash_frame["Carrying Cost (Base)"].sum()) if not cash_frame.empty else 0.0
    try:
        oms_cash = float(oms["cash"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("OMS cash must be numeric and finite.") from exc
    base_cash_row = next((r for r in fx["balances"] if str(r["currency"]).strip().upper() == base), None)
    fx_base_cash = float(base_cash_row["quantity"]) if base_cash_row else 0.0
    difference = oms_cash - fx_base_cash
    if not all(__import__("math").isfinite(x) for x in (oms_cash, fx_base_cash, difference, fx_cash_value, fx_carrying_cost)):
        raise ValueError("Unified cash totals overflowed or contain non-finite values.")
    reconciliation = "MATCHED" if abs(difference) <= tolerance else "CASH_MISMATCH"
    ledger_activity = summarize_portfolio_ledger_activity(oms)
    return {"base_currency": base, "oms_cash": oms_cash, "fx_base_cash": fx_base_cash,
        "cash_difference": difference, "cash_reconciliation": reconciliation,
        "ledger_activity": ledger_activity,
        "fx_cash": cash_frame, "fx_cash_market_value": fx_cash_value,
        "fx_cash_carrying_cost": fx_carrying_cost,
        "fx_cash_unrealized": fx_cash_value - fx_carrying_cost,
        "fx_stale_count": int((cash_frame["FX Status"] == "STALE").sum()) if not cash_frame.empty else 0,
        "fx_rates": rates.sort_values("Currency").reset_index(drop=True)}


def unified_multicurrency_portfolio_page():
    st.title("UNIFIED MULTI-CURRENCY PORTFOLIO ACCOUNTING")
    st.caption("Read-only control tower across OMS positions/cash and the separate FX cash sub-ledger. No automatic posting, merging, or double-counting.")
    oms_accounts = list_oms_accounts()
    fx_accounts = list_fx_accounts()
    if not oms_accounts or not fx_accounts:
        st.info("Diperlukan minimal satu akun OMS dan satu FX cash account. Buat akun melalui modul masing-masing.")
        return
    left, right = st.columns(2)
    oms_labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in oms_accounts}
    fx_labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["base_currency"]}' for a in fx_accounts}
    oms_id = left.selectbox("OMS portfolio account", list(oms_labels), format_func=lambda x: oms_labels[x])
    fx_id = right.selectbox("FX cash account", list(fx_labels), format_func=lambda x: fx_labels[x])
    if oms_labels[oms_id].split(" · ")[-1] != fx_labels[fx_id].split(" · ")[-1]:
        st.error("Pilih akun dengan base currency yang sama.")
        return
    try:
        oms = oms_snapshot(oms_id)
        fx = fx_snapshot(fx_id)
        integrity = audit_fx_cash_ledger(fx_id)
    except (ValueError, sqlite3.Error) as exc:
        st.error(str(exc))
        return
    if integrity["status"] != "PASS":
        st.error("FX cash ledger memiliki exception. Selesaikan investigasi sebelum menggunakan ringkasan terpadu.")
        st.dataframe(integrity["exceptions"], use_container_width=True, hide_index=True)
        return
    st.subheader("Cash reconciliation")
    st.caption("Membandingkan saldo OMS dengan saldo FX ledger dalam base currency. Ini adalah kontrol potensi duplikasi, bukan instruksi untuk menjumlahkan keduanya.")
    as_of = st.date_input("FX valuation date", value=date.today(), max_value=date.today(), key="ulil_unified_fx_date")
    max_age = st.number_input("Maximum FX age (days)", min_value=0, max_value=90, value=3, key="ulil_unified_fx_age")
    tolerance = st.number_input("Cash reconciliation tolerance", min_value=0.0, value=0.01, format="%.4f")
    st.subheader("FX rate marks")
    st.caption("CSV: Currency, Rate to Base, Valuation Date. Rate = base currency per 1 unit currency.")
    fx_file = st.file_uploader("Upload FX rates CSV", type=["csv"], key="ulil_unified_fx_rates")
    if fx_file is None:
        st.info("Upload FX rates untuk valuasi seluruh saldo mata uang. Rate tidak diambil atau direka secara otomatis.")
        return
    try:
        fx_rates_frame = pd.read_csv(fx_file)
        result = build_unified_multicurrency_view(oms, fx, fx_rates_frame, as_of, int(max_age), float(tolerance))
    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))
        return
    cols = st.columns(4)
    cols[0].metric("OMS CASH", f'{result["oms_cash"]:,.2f} {result["base_currency"]}')
    cols[1].metric("FX BASE CASH", f'{result["fx_base_cash"]:,.2f} {result["base_currency"]}')
    cols[2].metric("CASH DIFFERENCE", f'{result["cash_difference"]:,.2f} {result["base_currency"]}')
    cols[3].metric("RECONCILIATION", result["cash_reconciliation"])
    st.dataframe(pd.DataFrame([{"Control":"OMS cash vs FX base-currency cash",
        "OMS cash":result["oms_cash"],"FX cash":result["fx_base_cash"],
        "Difference":result["cash_difference"],"Status":result["cash_reconciliation"]}]),
        use_container_width=True, hide_index=True)
    st.subheader("Portfolio ledger activity classification")
    st.caption("External contributions/withdrawals, dividend income and trading settlements are reported separately. These figures are audit breakdowns and are not added again to NAV.")
    activity = result["ledger_activity"]
    activity_frame = pd.DataFrame([
        {"Activity":"Investor contributions","Amount":activity["external_contributions"],"Events":activity["contribution_count"]},
        {"Activity":"Investor withdrawals","Amount":activity["external_withdrawals"],"Events":activity["withdrawal_count"]},
        {"Activity":"Net external flows","Amount":activity["net_external_flow"],"Events":activity["net_external_flow_count"]},
        {"Activity":"Dividend income","Amount":activity["dividend_income"],"Events":activity["dividend_count"]},
        {"Activity":"BUY cash outflow","Amount":activity["buy_cash_outflow"],"Events":activity["buy_count"]},
        {"Activity":"SELL cash inflow","Amount":activity["sell_cash_inflow"],"Events":activity["sell_count"]},
        {"Activity":"Unclassified cash movement","Amount":activity["unclassified_cash"],"Events":0},
    ])
    st.dataframe(activity_frame, use_container_width=True, hide_index=True)
    st.download_button("EXPORT PORTFOLIO LEDGER ACTIVITY AUDIT",
        activity_frame.to_csv(index=False).encode("utf-8"),
        "ulil_portfolio_ledger_activity_audit.csv", "text/csv")
    st.subheader("FX cash portfolio valuation")
    metrics = st.columns(3)
    metrics[0].metric("FX CASH MARKET VALUE", f'{result["fx_cash_market_value"]:,.2f} {result["base_currency"]}')
    metrics[1].metric("FX CASH CARRYING COST", f'{result["fx_cash_carrying_cost"]:,.2f} {result["base_currency"]}')
    metrics[2].metric("UNREALIZED FX", f'{result["fx_cash_unrealized"]:,.2f} {result["base_currency"]}')
    if result["fx_stale_count"]:
        st.warning(f'{result["fx_stale_count"]} currency FX mark(s) stale.')
    st.dataframe(result["fx_cash"], use_container_width=True, hide_index=True)
    positions = pd.DataFrame(oms["positions"])
    st.subheader("OMS securities inventory & cross-currency valuation")
    if positions.empty:
        st.info("Tidak ada posisi terbuka pada akun OMS.")
    else:
        st.caption("CSV price marks: Symbol, Price, Currency, Valuation Date. Menggunakan FX rates yang sama; valuasi sekuritas ditampilkan terpisah dari kas.")
        price_file = st.file_uploader("Upload security price marks CSV", type=["csv"], key="ulil_unified_security_marks")
        if price_file is not None:
            try:
                account_context = dict(oms["account"])
                account_context["cash"] = 0.0
                security_result = build_multicurrency_valuation(
                    account_context, oms["positions"], pd.read_csv(price_file),
                    fx_rates_frame, as_of, int(max_age))
                k = st.columns(3)
                k[0].metric("SECURITIES MARKET VALUE", f'{security_result["market_value_base"]:,.2f} {result["base_currency"]}')
                k[1].metric("SECURITIES COST AT CURRENT FX", f'{security_result["positions"]["Cost Basis at Current FX (Base)"].sum():,.2f} {result["base_currency"]}')
                k[2].metric("SECURITIES UNREALIZED P&L", f'{security_result["positions"]["Unrealized P&L (Base, current-FX translated)"].sum():,.2f} {result["base_currency"]}')
                stale_total = security_result["stale_price_count"] + security_result["stale_fx_count"]
                if stale_total:
                    st.warning(f"{stale_total} security price/FX mark(s) stale.")
                st.dataframe(security_result["positions"], use_container_width=True, hide_index=True)
                st.download_button("EXPORT SECURITIES FX VALUATION",
                    security_result["positions"].to_csv(index=False).encode("utf-8"),
                    "ulil_unified_multicurrency_securities_valuation.csv", "text/csv")
                st.subheader("Institutional NAV consolidation bridge")
                st.caption("Pilih satu sumber kas secara eksplisit. OMS cash dan FX cash tidak pernah dijumlahkan bersamaan; sumber kas alternatif ditampilkan sebagai nilai yang dikecualikan.")
                cash_source_label = st.radio(
                    "NAV cash source",
                    ["OMS ledger cash", "Full FX cash ledger"],
                    horizontal=True,
                    key="ulil_institutional_nav_cash_source",
                )
                cash_source = "OMS_LEDGER" if cash_source_label == "OMS ledger cash" else "FX_CASH_LEDGER"
                nav_bridge = build_institutional_nav_bridge(
                    cash_source, result["oms_cash"], result["fx_cash_market_value"],
                    security_result["market_value_base"], result["base_currency"],
                    result["cash_reconciliation"], result["fx_base_cash"],
                )
                nav_metrics = st.columns(3)
                nav_metrics[0].metric("INSTITUTIONAL NAV", f'{nav_bridge["nav"]:,.2f} {result["base_currency"]}')
                nav_metrics[1].metric("SELECTED CASH", f'{nav_bridge["selected_cash"]:,.2f} {result["base_currency"]}')
                nav_metrics[2].metric("SECURITIES", f'{nav_bridge["securities_market_value"]:,.2f} {result["base_currency"]}')
                st.dataframe(nav_bridge["components"], use_container_width=True, hide_index=True)
                st.caption(
                    f'Control: {nav_bridge["nav_control_status"]} · cash source: {nav_bridge["cash_source"]} · '
                    f'excluded alternative cash: {nav_bridge["omitted_alternative_cash"]:,.2f} {result["base_currency"]} · '
                    f'OMS vs FX base-currency cash difference: {nav_bridge["cash_reconciliation_difference"] if nav_bridge["cash_reconciliation_difference"] is not None else "not supplied"} · '
                    f'cash reconciliation: {nav_bridge["cash_reconciliation"]}. '
                    "NAV ini adalah bridge kontrol berbasis mark yang diunggah, bukan NAV kustodian/audited."
                )
                st.download_button(
                    "EXPORT INSTITUTIONAL NAV BRIDGE",
                    nav_bridge["components"].to_csv(index=False).encode("utf-8"),
                    "ulil_institutional_nav_bridge.csv", "text/csv",
                )
            except (ValueError, KeyError, TypeError) as exc:
                st.error(f"Security valuation failed: {exc}")
        else:
            st.info("Upload price marks untuk menilai posisi OMS dalam base currency.")
    st.download_button("EXPORT UNIFIED FX CASH VALUATION",
        result["fx_cash"].to_csv(index=False).encode("utf-8"),
        "ulil_unified_multicurrency_cash_valuation.csv", "text/csv")
    st.download_button("EXPORT FX RATE AUDIT",
        result["fx_rates"].to_csv(index=False).encode("utf-8"),
        "ulil_unified_multicurrency_fx_rates.csv", "text/csv")
    st.info("NAV bridge dihitung setelah tersedia price marks untuk posisi terbuka. Gunakan satu sumber kas secara eksplisit; status REVIEW_REQUIRED berarti rekonsiliasi kas belum MATCHED dan perlu ditinjau sebelum angka dipakai sebagai laporan.")
