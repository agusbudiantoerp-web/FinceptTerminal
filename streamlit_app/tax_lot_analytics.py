from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = ["timestamp_utc", "symbol", "side", "quantity", "price", "fees"]


def calculate_tax_lots(transactions: pd.DataFrame, method: str = "FIFO") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match long-only paper-ledger fills to tax lots; fees are included in basis/proceeds."""
    method = str(method).upper()
    if method not in {"FIFO", "LIFO", "HIFO"}:
        raise ValueError("Metode harus FIFO, LIFO, atau HIFO.")
    if not isinstance(transactions, pd.DataFrame) or transactions.empty:
        raise ValueError("Transaksi harus berupa DataFrame yang tidak kosong.")
    if transactions.columns.has_duplicates:
        raise ValueError("Kolom transaksi tidak boleh duplikat.")
    missing = [c for c in REQUIRED if c not in transactions.columns]
    if missing:
        raise ValueError(f"Kolom transaksi tidak tersedia: {', '.join(missing)}")
    data = transactions.copy()
    data["timestamp_utc"] = pd.to_datetime(data["timestamp_utc"], utc=True, errors="coerce")
    for col in ["quantity", "price", "fees"]:
        if data[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{col} tidak boleh berisi nilai boolean.")
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["symbol"] = data["symbol"].astype(str).str.strip().str.upper()
    data["side"] = data["side"].astype(str).str.strip().str.upper()
    if data[REQUIRED].isna().any().any() or data["symbol"].eq("").any():
        raise ValueError("Transaksi berisi timestamp, symbol, atau angka yang tidak valid.")
    if not data["side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Side hanya boleh BUY atau SELL.")
    if (data[["quantity", "price"]] <= 0).any().any() or (data["fees"] < 0).any():
        raise ValueError("Quantity dan price harus positif; fees tidak boleh negatif.")
    if "transaction_id" in data:
        if data["transaction_id"].isna().any() or data["transaction_id"].duplicated().any():
            raise ValueError("transaction_id harus terisi dan unik.")
    data = data.sort_values(["timestamp_utc"] + (["transaction_id"] if "transaction_id" in data else []), kind="stable")
    open_lots: dict[str, list[dict]] = {}
    realized_rows: list[dict] = []
    for row in data.to_dict("records"):
        symbol, side = row["symbol"], row["side"]
        qty, price, fees = float(row["quantity"]), float(row["price"]), float(row["fees"])
        lots = open_lots.setdefault(symbol, [])
        if side == "BUY":
            fee_per_unit = fees / qty
            unit_basis = price + fee_per_unit
            if not np.isfinite([fee_per_unit, unit_basis, qty * unit_basis]).all():
                raise ValueError("Perhitungan cost basis BUY tidak valid: overflowed.")
            lots.append({"acquired": row["timestamp_utc"], "remaining": qty,
                         "unit_basis": unit_basis, "buy_price": price,
                         "buy_fee_per_unit": fee_per_unit})
            continue
        available = sum(x["remaining"] for x in lots)
        if not np.isfinite(available):
            raise ValueError("Agregasi quantity lot overflowed.")
        if qty > available + 1e-9:
            raise ValueError(f"SELL {symbol} melebihi lot tersedia: {available:g} < {qty:g}.")
        # Stable tie-breaking: original acquisition order for equal HIFO basis.
        if method == "FIFO":
            ordered = sorted(lots, key=lambda x: x["acquired"])
        elif method == "LIFO":
            ordered = sorted(lots, key=lambda x: x["acquired"], reverse=True)
        else:
            ordered = sorted(lots, key=lambda x: (-x["unit_basis"], x["acquired"]))
        remaining_to_match = qty
        sell_fee_per_unit = fees / qty
        for lot in ordered:
            if remaining_to_match <= 1e-9:
                break
            matched = min(lot["remaining"], remaining_to_match)
            allocated_buy_fee = lot["buy_fee_per_unit"] * matched
            allocated_sell_fee = sell_fee_per_unit * matched
            basis = lot["unit_basis"] * matched
            proceeds = price * matched - allocated_sell_fee
            gain_loss = proceeds - basis
            if not np.isfinite([allocated_buy_fee, allocated_sell_fee, basis, proceeds, gain_loss]).all():
                raise ValueError("Perhitungan disposal tax lot overflowed.")
            realized_rows.append({
                "Symbol": symbol, "Method": method, "Acquired UTC": lot["acquired"],
                "Disposed UTC": row["timestamp_utc"], "Quantity": matched,
                "Buy Price": lot["buy_price"], "Sell Price": price,
                "Allocated Buy Fees": allocated_buy_fee, "Allocated Sell Fees": allocated_sell_fee,
                "Cost Basis": basis, "Net Proceeds": proceeds,
                "Realized Gain/Loss": gain_loss,
                "Holding Days": (row["timestamp_utc"] - lot["acquired"]).total_seconds() / 86400,
            })
            lot["remaining"] -= matched
            remaining_to_match -= matched
        open_lots[symbol] = [x for x in lots if x["remaining"] > 1e-9]
    open_rows = []
    for symbol, lots in open_lots.items():
        for lot in lots:
            open_rows.append({"Symbol": symbol, "Acquired UTC": lot["acquired"],
                              "Remaining Quantity": lot["remaining"],
                              "Unit Cost Basis": lot["unit_basis"],
                              "Remaining Cost Basis": lot["remaining"] * lot["unit_basis"]})
    realized = pd.DataFrame(realized_rows, columns=[
        "Symbol","Method","Acquired UTC","Disposed UTC","Quantity","Buy Price","Sell Price",
        "Allocated Buy Fees","Allocated Sell Fees","Cost Basis","Net Proceeds",
        "Realized Gain/Loss","Holding Days"])
    open_positions = pd.DataFrame(open_rows, columns=[
        "Symbol","Acquired UTC","Remaining Quantity","Unit Cost Basis","Remaining Cost Basis"])
    return realized, open_positions



def ledger_trade_transactions(snapshot: dict) -> pd.DataFrame:
    """Select only executed BUY/SELL fills from a portfolio ledger snapshot."""
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("transactions"), list):
        raise ValueError("Portfolio ledger snapshot tidak valid.")
    rows = []
    for tx in snapshot["transactions"]:
        if not isinstance(tx, dict):
            raise ValueError("Portfolio ledger transaction tidak valid.")
        side = str(tx.get("side", "")).strip().upper()
        if side not in {"BUY", "SELL"}:
            continue
        rows.append({key: tx.get(key) for key in
                     ("transaction_id", "timestamp_utc", "symbol", "side", "quantity", "price", "fees")})
    return pd.DataFrame(rows, columns=["transaction_id", *REQUIRED])


def tax_lot_page() -> None:
    try:
        from .portfolio_ledger import account_snapshot, list_accounts
    except ImportError:
        from portfolio_ledger import account_snapshot, list_accounts
    st.title("TAX LOT & CAPITAL GAINS ANALYTICS")
    st.caption("Paper-ledger transaction matching with FIFO, LIFO and HIFO cost-basis methods. Estimates only; not tax advice or a tax filing.")
    accounts = list_accounts()
    selected = st.selectbox("Portfolio account", [a["account_id"] for a in accounts],
        format_func=lambda x: next((f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts if a["account_id"] == x), x))
    method = st.selectbox("Cost-basis matching method", ["FIFO", "LIFO", "HIFO"])
    snap = account_snapshot(selected)
    tx = ledger_trade_transactions(snap)
    if tx.empty:
        st.info("Belum ada transaksi BUY/SELL pada akun ini.")
        return
    try:
        realized, open_lots = calculate_tax_lots(tx, method)
    except ValueError as exc:
        st.error(str(exc))
        return
    total = float(realized["Realized Gain/Loss"].sum()) if not realized.empty else 0.0
    cols = st.columns(4)
    cols[0].metric("REALIZED GAIN / LOSS", f'{total:,.2f}')
    cols[1].metric("DISPOSAL MATCHES", len(realized))
    cols[2].metric("OPEN TAX LOTS", len(open_lots))
    cols[3].metric("OPEN COST BASIS", f'{open_lots["Remaining Cost Basis"].sum():,.2f}' if not open_lots.empty else "0.00")
    st.subheader("Realized disposal matching")
    if not realized.empty:
        st.dataframe(realized, use_container_width=True, hide_index=True)
        st.download_button("EXPORT REALIZED GAINS CSV", realized.to_csv(index=False).encode("utf-8"),
                           f"ulil_tax_lots_{method.lower()}.csv", "text/csv")
        by_symbol = realized.groupby("Symbol", as_index=False).agg(
            Quantity=("Quantity", "sum"), Cost_Basis=("Cost Basis", "sum"),
            Net_Proceeds=("Net Proceeds", "sum"), Realized_Gain_Loss=("Realized Gain/Loss", "sum"))
        st.subheader("Realized result by symbol")
        st.dataframe(by_symbol, use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada SELL yang dapat dimatching.")
    st.subheader("Remaining open lots")
    if not open_lots.empty:
        st.dataframe(open_lots, use_container_width=True, hide_index=True)
        st.download_button("EXPORT OPEN LOTS CSV", open_lots.to_csv(index=False).encode("utf-8"),
                           "ulil_open_tax_lots.csv", "text/csv")
    else:
        st.success("Seluruh lot telah ditutup.")
    st.caption("Biaya beli dan jual dialokasikan proporsional ke lot. Tidak menghitung pajak final, wash-sale rules, corporate-action basis adjustments, withholding, kurs lintas mata uang, atau ketentuan pajak negara tertentu. Hasil dapat berbeda dari metode pajak yang diwajibkan yurisdiksi Anda.")
