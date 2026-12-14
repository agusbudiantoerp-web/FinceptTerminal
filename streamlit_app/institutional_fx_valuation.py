from __future__ import annotations

from datetime import date
import sqlite3

import pandas as pd
import streamlit as st

from portfolio_ledger import account_snapshot, list_accounts
try:
    from .fx_exposure_sensitivity import calculate_fx_exposure_sensitivity
except ImportError:  # Streamlit direct-script execution
    from fx_exposure_sensitivity import calculate_fx_exposure_sensitivity

PRICE_COLUMNS = ["Symbol", "Price", "Currency", "Valuation Date"]
FX_COLUMNS = ["Currency", "Rate to Base", "Valuation Date"]


def normalize_fx_rates(frame: pd.DataFrame, base_currency: str, as_of: date,
                       max_age_days: int = 3) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("FX rates harus berupa DataFrame.")
    if not isinstance(as_of, date):
        raise ValueError("As-of harus berupa date.")
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
        raise ValueError("Batas usia FX harus integer non-negatif.")
    missing = [c for c in FX_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Kolom FX wajib hilang: " + ", ".join(missing))
    data = frame[FX_COLUMNS].copy()
    data["Currency"] = data["Currency"].astype(str).str.strip().str.upper()
    if data["Rate to Base"].map(lambda value: isinstance(value, (bool,))).any():
        raise ValueError("FX rate tidak boleh berupa boolean.")
    data["Rate to Base"] = pd.to_numeric(data["Rate to Base"], errors="coerce")
    parsed = pd.to_datetime(data["Valuation Date"], errors="coerce", utc=True)
    if data["Currency"].eq("").any() or data["Currency"].str.lower().isin(["nan", "none"]).any():
        raise ValueError("Currency FX tidak boleh kosong.")
    if data["Currency"].duplicated().any():
        raise ValueError("Setiap currency hanya boleh memiliki satu FX rate.")
    if (data["Rate to Base"].isna().any()
            or not pd.Series(data["Rate to Base"]).map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all()
            or (data["Rate to Base"] <= 0).any()):
        raise ValueError("FX rate harus finite dan lebih besar dari nol.")
    if parsed.isna().any() or (parsed.dt.date > as_of).any():
        raise ValueError("Tanggal FX tidak valid atau berada setelah tanggal valuasi.")
    data["Valuation Date"] = parsed.dt.date.astype(str)
    base = str(base_currency).strip().upper()
    base_row = data[data["Currency"].eq(base)]
    if len(base_row) != 1 or abs(float(base_row.iloc[0]["Rate to Base"]) - 1.0) > 1e-10:
        raise ValueError(f"FX table wajib memuat {base} dengan Rate to Base = 1.")
    data["Rate Age (Days)"] = [(as_of - date.fromisoformat(x)).days for x in data["Valuation Date"]]
    data["FX Status"] = data["Rate Age (Days)"].map(lambda age: "STALE" if age > max_age_days else "CURRENT")
    return data.sort_values("Currency").reset_index(drop=True)


def build_multicurrency_valuation(account: dict, positions: list[dict],
                                  marks: pd.DataFrame, fx_rates: pd.DataFrame,
                                  as_of: date, max_age_days: int = 3) -> dict:
    if not isinstance(account, dict) or not isinstance(positions, list):
        raise ValueError("Account harus mapping dan positions harus list.")
    if not isinstance(as_of, date):
        raise ValueError("As-of harus berupa date.")
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
        raise ValueError("Batas usia data harus integer non-negatif.")
    if not isinstance(marks, pd.DataFrame):
        raise ValueError("Price marks harus berupa DataFrame.")
    base = str(account.get("currency", "")).strip().upper()
    if not base:
        raise ValueError("Base currency akun tidak tersedia.")
    missing = [c for c in PRICE_COLUMNS if c not in marks.columns]
    if missing:
        raise ValueError("Kolom price mark wajib hilang: " + ", ".join(missing))
    clean = marks[PRICE_COLUMNS].copy()
    clean["Symbol"] = clean["Symbol"].astype(str).str.strip().str.upper()
    clean["Currency"] = clean["Currency"].astype(str).str.strip().str.upper()
    if clean["Price"].map(lambda value: isinstance(value, (bool,))).any():
        raise ValueError("Price mark tidak boleh berupa boolean.")
    clean["Price"] = pd.to_numeric(clean["Price"], errors="coerce")
    parsed = pd.to_datetime(clean["Valuation Date"], errors="coerce", utc=True)
    if clean["Symbol"].eq("").any() or clean["Symbol"].str.lower().isin(["nan", "none"]).any():
        raise ValueError("Symbol price mark tidak boleh kosong.")
    if clean["Symbol"].duplicated().any():
        raise ValueError("Duplikasi symbol pada price mark.")
    if (clean["Price"].isna().any()
            or not clean["Price"].map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all()
            or (clean["Price"] <= 0).any()):
        raise ValueError("Price mark harus finite dan lebih besar dari nol.")
    if clean["Currency"].eq("").any() or clean["Currency"].str.lower().isin(["nan", "none"]).any():
        raise ValueError("Currency price mark wajib diisi.")
    if parsed.isna().any() or (parsed.dt.date > as_of).any():
        raise ValueError("Tanggal price mark tidak valid atau berada setelah tanggal valuasi.")
    clean["Valuation Date"] = parsed.dt.date.astype(str)
    clean["Mark Age (Days)"] = [(as_of - date.fromisoformat(x)).days for x in clean["Valuation Date"]]
    clean["Mark Status"] = clean["Mark Age (Days)"].map(lambda age: "STALE" if age > max_age_days else "CURRENT")
    fx = normalize_fx_rates(fx_rates, base, as_of, max_age_days)
    fx_map = fx.set_index("Currency").to_dict("index")
    mark_map = clean.set_index("Symbol").to_dict("index")
    rows = []
    missing_symbols, missing_fx = [], set()
    for pos in positions:
        symbol = str(pos["symbol"]).strip().upper()
        if any(isinstance(pos.get(k), bool) for k in ("quantity", "average_cost")):
            raise ValueError(f"Quantity/average cost tidak boleh boolean untuk {symbol}.")
        qty, avg = float(pos["quantity"]), float(pos.get("average_cost", 0))
        if not pd.notna(qty) or not pd.notna(avg) or abs(qty) == float("inf") or abs(avg) == float("inf") or qty < 0 or avg < 0:
            raise ValueError(f"Quantity/average cost tidak valid untuk {symbol}.")
        if symbol not in mark_map:
            missing_symbols.append(symbol)
            continue
        mark = mark_map[symbol]
        currency = mark["Currency"]
        if currency not in fx_map:
            missing_fx.add(currency)
            continue
        rate = float(fx_map[currency]["Rate to Base"])
        local_mv, local_cost = qty * float(mark["Price"]), qty * avg
        values = [local_mv, local_cost, local_mv * rate, local_cost * rate,
                  (local_mv - local_cost) * rate]
        if not all(pd.notna(value) and abs(value) != float("inf") for value in values):
            raise ValueError(f"Valuasi menghasilkan overflow/non-finite untuk {symbol}.")
        rows.append({
            "Symbol": symbol, "Quantity": qty, "Currency": currency,
            "Local Price": float(mark["Price"]), "Local Market Value": local_mv,
            "Local Cost Basis": local_cost, "FX Rate to Base": rate,
            "Market Value (Base)": local_mv * rate,
            "Cost Basis at Current FX (Base)": local_cost * rate,
            "Unrealized P&L (Base, current-FX translated)": (local_mv - local_cost) * rate,
            "Price Date": mark["Valuation Date"], "Price Status": mark["Mark Status"],
            "FX Date": fx_map[currency]["Valuation Date"], "FX Status": fx_map[currency]["FX Status"],
        })
    if missing_symbols:
        raise ValueError("Price mark belum tersedia untuk posisi: " + ", ".join(sorted(missing_symbols)))
    if missing_fx:
        raise ValueError("FX rate belum tersedia untuk currency: " + ", ".join(sorted(missing_fx)))
    frame = pd.DataFrame(rows)
    market_value = float(frame["Market Value (Base)"].sum()) if not frame.empty else 0.0
    cash = float(account.get("cash", 0.0))
    if isinstance(account.get("cash", 0.0), bool) or not pd.notna(cash) or abs(cash) == float("inf"):
        raise ValueError("Cash balance harus finite dan bukan boolean.")
    nav = cash + market_value
    if not pd.notna(nav) or abs(nav) == float("inf"):
        raise ValueError("NAV menghasilkan overflow/non-finite.")
    if nav <= 0:
        raise ValueError("NAV harus positif.")
    if not frame.empty:
        frame["Weight (%)"] = frame["Market Value (Base)"] / nav * 100.0
    return {"base_currency": base, "cash_base": cash, "market_value_base": market_value,
            "nav_base": nav, "positions": frame, "fx_rates": fx,
            "stale_price_count": int((frame["Price Status"] == "STALE").sum()) if not frame.empty else 0,
            "stale_fx_count": int((frame["FX Status"] == "STALE").sum()) if not frame.empty else 0}


def institutional_fx_valuation_page() -> None:
    st.title("MULTI-CURRENCY INSTITUTIONAL VALUATION")
    st.caption("Cross-currency position valuation using explicit price marks and user-supplied FX rates. No synthetic FX or broker cash conversion.")
    try:
        accounts = list_accounts()
        labels = {a["account_id"]: f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
        account_id = st.selectbox("Portfolio account", list(labels), format_func=lambda x: labels[x])
        snapshot = account_snapshot(account_id)
    except (ValueError, sqlite3.Error) as exc:
        st.error(str(exc))
        return
    st.info(f"Cash ledger tetap dianggap dalam base currency {snapshot['account']['currency']}. FX valuation hanya mengonversi market value dan cost basis posisi; transaksi multi-currency belum didukung ledger.")
    today = date.today()
    as_of = st.date_input("Valuation date", value=today, max_value=today)
    max_age = st.number_input("Maximum mark / FX age (days)", min_value=0, max_value=60, value=3)
    p1, p2 = st.columns(2)
    with p1:
        st.subheader("Security price marks")
        st.caption("CSV: Symbol, Price, Currency, Valuation Date")
        price_file = st.file_uploader("Upload price marks CSV", type=["csv"], key="ulil_fx_prices")
    with p2:
        st.subheader("FX rates")
        st.caption("CSV: Currency, Rate to Base, Valuation Date. Rate = base-currency units per 1 unit foreign currency.")
        fx_file = st.file_uploader("Upload FX rates CSV", type=["csv"], key="ulil_fx_rates")
    if price_file is None or fx_file is None:
        st.warning("Upload kedua CSV untuk menghitung valuasi. Tidak ada data harga/FX yang dibuat otomatis.")
        return
    try:
        account_context = dict(snapshot["account"])
        account_context["cash"] = snapshot["cash"]
        result = build_multicurrency_valuation(account_context, snapshot["positions"],
            pd.read_csv(price_file), pd.read_csv(fx_file), as_of, int(max_age))
    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))
        return
    cols = st.columns(4)
    cols[0].metric("Base Currency", result["base_currency"])
    cols[1].metric("Cash (Base)", f'{result["cash_base"]:,.2f}')
    cols[2].metric("Position MV (Base)", f'{result["market_value_base"]:,.2f}')
    cols[3].metric("Institutional NAV", f'{result["nav_base"]:,.2f}')
    st.dataframe(result["positions"], use_container_width=True, hide_index=True)
    st.subheader("FX conversion table")
    st.dataframe(result["fx_rates"], use_container_width=True, hide_index=True)
    st.subheader("Currency exposure & FX sensitivity")
    st.caption("Deterministic spot-FX shock applied to security market values by currency. Base-currency cash is excluded; this is a sensitivity, not an FX forecast or VaR.")
    if not result["positions"].empty:
        fx_currencies = sorted(currency for currency in result["positions"]["Currency"].dropna().astype(str).str.upper().unique() if currency != result["base_currency"])
        with st.expander("Configure currency shocks", expanded=False):
            shock_cols = st.columns(min(4, max(1, len(fx_currencies))))
            fx_shocks = {}
            for index, currency in enumerate(fx_currencies):
                fx_shocks[currency] = shock_cols[index % len(shock_cols)].number_input(
                    f"{currency} shock (%)", min_value=-100.0, max_value=100.0,
                    value=0.0, step=1.0, key=f"ulil_fx_exposure_shock_{currency}")
            selected_fx_shocks = {key: value for key, value in fx_shocks.items() if value != 0.0}
            if selected_fx_shocks:
                fx_detail, fx_currency_detail, fx_summary = calculate_fx_exposure_sensitivity(
                    result["positions"], selected_fx_shocks, base_currency=result["base_currency"])
                fx_cols = st.columns(4)
                fx_cols[0].metric("SECURITY FX EXPOSURE", f'{fx_summary["base_exposure"]:,.2f} {result["base_currency"]}')
                fx_cols[1].metric("FX SCENARIO P&L", f'{fx_summary["fx_pnl_impact"]:+,.2f} {result["base_currency"]}')
                fx_cols[2].metric("FX SCENARIO RETURN", f'{fx_summary["return_pct"]:+.2f}%')
                fx_cols[3].metric("STRESSED VALUE", f'{fx_summary["stressed_market_value"]:,.2f} {result["base_currency"]}')
                st.dataframe(fx_currency_detail, use_container_width=True, hide_index=True)
                st.download_button("EXPORT CURRENCY FX SENSITIVITY CSV",
                    fx_currency_detail.to_csv(index=False).encode("utf-8"),
                    "ulil_currency_fx_sensitivity.csv", "text/csv")
                st.dataframe(fx_detail, use_container_width=True, hide_index=True)
                st.download_button("EXPORT POSITION FX SENSITIVITY CSV",
                    fx_detail.to_csv(index=False).encode("utf-8"),
                    "ulil_position_fx_sensitivity.csv", "text/csv")
    if result["stale_price_count"] or result["stale_fx_count"]:
        st.warning(f"Stale inputs detected: {result['stale_price_count']} price marks, {result['stale_fx_count']} FX rates.")
    st.warning("Unrealized P&L diterjemahkan memakai FX saat ini. Ini bukan pemisahan security return vs FX return; historical acquisition FX tidak tersedia pada ledger saat ini.")
    if not result["positions"].empty:
        st.download_button("EXPORT MULTI-CURRENCY VALUATION CSV",
            result["positions"].to_csv(index=False).encode("utf-8"),
            "ulil_multicurrency_valuation.csv", "text/csv")
