from __future__ import annotations

import json
import os
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

REQUIRED_MARK_COLUMNS = ["Symbol", "Price", "Currency", "Valuation Date"]


def normalize_price_marks(frame: pd.DataFrame, base_currency: str, as_of: date | None = None) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
        raise ValueError("Price marks must be a DataFrame with unique columns.")
    missing = [c for c in REQUIRED_MARK_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Kolom price mark wajib hilang: " + ", ".join(missing))
    data = frame[REQUIRED_MARK_COLUMNS].copy()
    data["Symbol"] = data["Symbol"].astype(str).str.strip().str.upper()
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    data["Currency"] = data["Currency"].astype(str).str.strip().str.upper()
    parsed = pd.to_datetime(data["Valuation Date"], errors="coerce", utc=True)
    if data["Symbol"].eq("").any() or data["Symbol"].str.lower().isin(["nan", "none"]).any():
        raise ValueError("Symbol tidak boleh kosong.")
    if data["Symbol"].duplicated().any():
        raise ValueError("Setiap Symbol hanya boleh memiliki satu price mark.")
    if frame["Price"].map(lambda x: isinstance(x, (bool, np.bool_))).any():
        raise ValueError("Price marks must be numeric, not boolean.")
    if data["Price"].isna().any() or not np.isfinite(data["Price"].to_numpy(dtype=float)).all() or (data["Price"] <= 0).any():
        raise ValueError("Price harus numerik dan lebih besar dari nol.")
    if data["Currency"].eq("").any() or data["Currency"].str.lower().isin(["nan", "none"]).any():
        raise ValueError("Currency wajib diisi.")
    if not data["Currency"].eq(str(base_currency).upper()).all():
        currencies = ", ".join(sorted(data.loc[~data["Currency"].eq(str(base_currency).upper()), "Currency"].unique()))
        raise ValueError(f"Mata uang mark ({currencies}) berbeda dari base currency akun ({base_currency}). FX conversion belum diaktifkan; jangan campur mata uang.")
    if parsed.isna().any():
        raise ValueError("Valuation Date harus tanggal valid (YYYY-MM-DD).")
    data["Valuation Date"] = parsed.dt.date.astype(str)
    if as_of is not None and (parsed.dt.date > as_of).any():
        raise ValueError("Price mark tidak boleh bertanggal setelah tanggal valuasi.")
    return data.sort_values("Symbol").reset_index(drop=True)


def build_nav_snapshot(account: dict[str, Any], positions: list[dict[str, Any]], cash: float,
                       marks: pd.DataFrame, as_of: date, max_mark_age_days: int = 3) -> dict[str, Any]:
    if isinstance(max_mark_age_days, (bool, np.bool_)) or not isinstance(max_mark_age_days, (int, np.integer)) or max_mark_age_days < 0:
        raise ValueError("Batas usia price mark harus bilangan bulat non-negatif.")
    if not isinstance(account, dict) or not isinstance(positions, list) or not isinstance(as_of, date):
        raise ValueError("Account, positions, or valuation date is invalid.")
    if isinstance(cash, (bool, np.bool_)):
        raise ValueError("Cash balance must be numeric, not boolean.")
    try:
        cash = float(cash)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Cash balance is invalid.") from exc
    if not np.isfinite(cash):
        raise ValueError("Cash balance must be finite.")
    base = str(account.get("currency", "")).upper()
    if not base:
        raise ValueError("Base currency akun tidak tersedia.")
    if not account.get("account_id"):
        raise ValueError("Account ID is required.")
    clean = normalize_price_marks(marks, base, as_of)
    mark_map = clean.set_index("Symbol").to_dict("index")
    rows = []
    missing = []
    for pos in positions:
        symbol = str(pos["symbol"]).upper()
        if not isinstance(pos, dict) or any(isinstance(pos.get(k), (bool, np.bool_)) for k in ("quantity", "average_cost") if k in pos):
            raise ValueError("Position quantity and average cost must be numeric, not boolean.")
        try:
            qty = float(pos["quantity"])
            avg = float(pos.get("average_cost", 0))
        except (TypeError, ValueError, OverflowError, KeyError) as exc:
            raise ValueError("Position quantity and average cost must be numeric.") from exc
        if not np.isfinite([qty, avg]).all() or qty < 0 or avg < 0:
            raise ValueError(f"Quantity/average cost tidak valid untuk {symbol}.")
        if symbol not in mark_map:
            missing.append(symbol)
            continue
        mark = mark_map[symbol]
        mark_date = date.fromisoformat(mark["Valuation Date"])
        age = (as_of - mark_date).days
        market_value = qty * float(mark["Price"])
        cost_value = qty * avg
        rows.append({
            "Symbol": symbol, "Quantity": qty, "Average Cost": avg,
            "Price": float(mark["Price"]), "Currency": mark["Currency"],
            "Valuation Date": mark["Valuation Date"], "Mark Age (Days)": age,
            "Market Value": market_value, "Cost Value": cost_value,
            "Unrealized P&L": market_value - cost_value,
            "Weight (%)": None,
            "Mark Status": "STALE" if age > max_mark_age_days else "CURRENT",
        })
    if missing:
        raise ValueError("Price mark belum tersedia untuk posisi: " + ", ".join(sorted(missing)))
    market_value_total = float(sum(r["Market Value"] for r in rows))
    nav = cash + market_value_total
    aggregate_values = [market_value_total, nav, sum(r["Cost Value"] for r in rows), sum(r["Unrealized P&L"] for r in rows)]
    if not np.isfinite(np.asarray(aggregate_values, dtype=float)).all():
        raise ValueError("NAV aggregation overflowed; review cash, quantities and marks.")
    if nav <= 0:
        raise ValueError("NAV harus positif untuk menghitung bobot portofolio.")
    for row in rows:
        row["Weight (%)"] = row["Market Value"] / nav * 100.0
    frame = pd.DataFrame(rows, columns=[
        "Symbol", "Quantity", "Average Cost", "Price", "Currency", "Valuation Date",
        "Mark Age (Days)", "Market Value", "Cost Value", "Unrealized P&L", "Weight (%)", "Mark Status"
    ])
    return {
        "account_id": str(account["account_id"]), "account_name": str(account.get("account_name", "")),
        "currency": base, "as_of": as_of.isoformat(), "cash": cash,
        "market_value": market_value_total, "nav": nav,
        "cost_value": sum(r["Cost Value"] for r in rows),
        "unrealized_pnl": sum(r["Unrealized P&L"] for r in rows),
        "position_count": len(rows), "stale_mark_count": sum(r["Mark Status"] == "STALE" for r in rows),
        "positions": frame,
    }


def nav_db_path() -> Path:
    configured = os.environ.get("ULIL_NAV_DB", "").strip()
    return Path(configured).expanduser() if configured else Path(".ulil_nav") / "nav_snapshots.sqlite3"


def save_nav_snapshot(snapshot: dict[str, Any], path: str | Path | None = None) -> None:
    target = Path(path) if path is not None else nav_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = snapshot["positions"].to_json(orient="records", date_format="iso")
    with sqlite3.connect(str(target), timeout=20) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS nav_snapshots (
            account_id TEXT NOT NULL, as_of TEXT NOT NULL, currency TEXT NOT NULL,
            cash REAL NOT NULL, market_value REAL NOT NULL, nav REAL NOT NULL,
            cost_value REAL NOT NULL, unrealized_pnl REAL NOT NULL,
            position_count INTEGER NOT NULL, stale_mark_count INTEGER NOT NULL,
            positions_json TEXT NOT NULL, saved_utc TEXT NOT NULL,
            PRIMARY KEY(account_id, as_of)
        )""")
        conn.execute("""INSERT INTO nav_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(account_id, as_of) DO UPDATE SET
            currency=excluded.currency, cash=excluded.cash, market_value=excluded.market_value,
            nav=excluded.nav, cost_value=excluded.cost_value, unrealized_pnl=excluded.unrealized_pnl,
            position_count=excluded.position_count, stale_mark_count=excluded.stale_mark_count,
            positions_json=excluded.positions_json, saved_utc=excluded.saved_utc""",
            (snapshot["account_id"], snapshot["as_of"], snapshot["currency"], snapshot["cash"],
             snapshot["market_value"], snapshot["nav"], snapshot["cost_value"],
             snapshot["unrealized_pnl"], snapshot["position_count"], snapshot["stale_mark_count"],
             payload, datetime.now(timezone.utc).isoformat(timespec="seconds")))


def load_nav_history(account_id: str, path: str | Path | None = None) -> pd.DataFrame:
    target = Path(path) if path is not None else nav_db_path()
    if not target.exists():
        return pd.DataFrame(columns=["as_of", "nav", "cash", "market_value", "currency"])
    with sqlite3.connect(str(target)) as conn:
        try:
            return pd.read_sql_query(
                "SELECT as_of, nav, cash, market_value, currency FROM nav_snapshots WHERE account_id=? ORDER BY as_of",
                conn, params=(account_id,))
        except sqlite3.OperationalError:
            return pd.DataFrame(columns=["as_of", "nav", "cash", "market_value", "currency"])


def institutional_nav_page() -> None:
    from portfolio_ledger import account_snapshot, list_accounts

    st.title("INSTITUTIONAL NAV & VALUATION CONTROL")
    st.caption("Daily portfolio NAV from ledger positions and explicitly supplied price marks. Valuation is read-only and never posts trades or cash.")
    accounts = list_accounts()
    if not accounts:
        st.info("Belum ada portfolio account.")
        return
    selected = st.selectbox("Portfolio account", [a["account_id"] for a in accounts],
        format_func=lambda x: next((f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts if a["account_id"] == x), x))
    snap = account_snapshot(selected)
    account = snap["account"]
    as_of = st.date_input("Valuation date", value=date.today(), key="ulil_nav_asof")
    max_age = st.number_input("Maximum mark age (days)", min_value=0, max_value=365, value=3)
    st.download_button("DOWNLOAD PRICE MARK TEMPLATE",
        pd.DataFrame(columns=REQUIRED_MARK_COLUMNS).to_csv(index=False).encode(),
        "ulil_nav_price_marks_template.csv", "text/csv")
    upload = st.file_uploader("Upload closing price marks CSV", type=["csv"], key="ulil_nav_marks")
    if upload is not None:
        try:
            marks = pd.read_csv(upload)
            valuation = build_nav_snapshot(account, snap["positions"], snap["cash"], marks, as_of, int(max_age))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("NAV", f'{valuation["currency"]} {valuation["nav"]:,.2f}')
            m2.metric("Cash", f'{valuation["cash"]:,.2f}')
            m3.metric("Market value", f'{valuation["market_value"]:,.2f}')
            m4.metric("Unrealized P&L", f'{valuation["unrealized_pnl"]:,.2f}')
            st.dataframe(valuation["positions"], use_container_width=True, hide_index=True)
            if valuation["stale_mark_count"]:
                st.warning(f'{valuation["stale_mark_count"]} posisi memakai mark lebih tua dari {int(max_age)} hari.')
            if st.button("SAVE DAILY NAV SNAPSHOT", type="primary"):
                save_nav_snapshot(valuation)
                st.success("NAV snapshot tersimpan pada database valuasi terpisah.")
            st.download_button("EXPORT NAV & POSITION VALUATION",
                valuation["positions"].to_csv(index=False).encode(),
                f'ulil_nav_{selected}_{as_of.isoformat()}.csv', "text/csv")
        except (ValueError, pd.errors.ParserError, KeyError) as exc:
            st.error(str(exc))
    else:
        st.info("Upload price marks untuk seluruh posisi aktif. Tidak ada harga pasar yang diasumsikan atau dibuat.")
    history = load_nav_history(selected)
    if not history.empty:
        st.subheader("Saved NAV history")
        st.line_chart(history.set_index("as_of")["nav"])
        st.dataframe(history, use_container_width=True, hide_index=True)
    st.caption("Base-currency only; cross-currency FX translation, external-flow TWR/MWR and benchmark attribution are separate controls and are not inferred here.")
