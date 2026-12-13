from __future__ import annotations

from datetime import date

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




def translate_tax_lot_analytics_to_base(
    realized: pd.DataFrame,
    open_lots: pd.DataFrame,
    source_currency: str,
    base_currency: str,
    fx_rates: pd.DataFrame,
    as_of,
    max_age_days: int = 3,
) -> dict:
    """Add base-currency views using an explicit, dated FX mark; never infer a rate."""
    import math
    from datetime import date

    source = str(source_currency or "").strip().upper()
    base = str(base_currency or "").strip().upper()
    if not source or not base:
        raise ValueError("Source and base currency are required.")
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
        raise ValueError("Maximum FX age must be a non-negative whole number.")
    valuation_date = pd.Timestamp(as_of).date()
    if not isinstance(valuation_date, date):
        raise ValueError("Valuation date must be a date.")
    if not isinstance(realized, pd.DataFrame) or not isinstance(open_lots, pd.DataFrame):
        raise ValueError("Tax-lot results must be DataFrames.")
    if not isinstance(fx_rates, pd.DataFrame) or fx_rates.columns.has_duplicates:
        raise ValueError("FX rates must be a DataFrame with unique columns.")
    required = {"Currency", "Rate to Base", "Valuation Date"}
    if not required.issubset(fx_rates.columns):
        raise ValueError("FX rates require Currency, Rate to Base and Valuation Date.")
    rates = fx_rates[list(required)].copy()
    rates["Currency"] = rates["Currency"].astype(str).str.strip().str.upper()
    rates["Rate to Base"] = pd.to_numeric(rates["Rate to Base"], errors="coerce")
    parsed = pd.to_datetime(rates["Valuation Date"], errors="coerce", utc=True)
    if rates["Currency"].eq("").any() or rates["Currency"].duplicated().any():
        raise ValueError("FX currencies must be non-empty and unique.")
    values = rates["Rate to Base"].to_numpy(dtype=float)
    if not rates["Rate to Base"].notna().all() or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("FX rates must be finite and positive.")
    if parsed.isna().any() or (parsed.dt.date > valuation_date).any():
        raise ValueError("FX mark date is invalid or after valuation date.")
    rates["FX Date"] = parsed.dt.date
    rates["FX Age (Days)"] = [(valuation_date - value).days for value in rates["FX Date"]]
    rate_map = rates.set_index("Currency").to_dict("index")
    if base not in rate_map or abs(float(rate_map[base]["Rate to Base"]) - 1.0) > 1e-9:
        raise ValueError("A base-currency FX mark equal to 1.0 is required.")
    if source not in rate_map:
        raise ValueError(f"Explicit FX mark is missing for {source}.")
    mark = rate_map[source]
    age = int(mark["FX Age (Days)"])
    if age > max_age_days:
        raise ValueError(f"FX mark for {source} is stale ({age} days; maximum {max_age_days}).")
    rate = float(mark["Rate to Base"])
    if not math.isfinite(rate):
        raise ValueError("FX conversion rate must be finite.")
    realized_out = realized.copy()
    open_out = open_lots.copy()
    realized_money = ["Buy Price", "Sell Price", "Allocated Buy Fees", "Allocated Sell Fees",
                      "Cost Basis", "Net Proceeds", "Realized Gain/Loss"]
    open_money = ["Unit Cost Basis", "Remaining Cost Basis"]
    for frame, columns in ((realized_out, realized_money), (open_out, open_money)):
        for column in columns:
            if column in frame.columns:
                numeric = pd.to_numeric(frame[column], errors="coerce")
                if numeric.isna().any() or not math.isfinite(float(numeric.sum())):
                    raise ValueError(f"Invalid or non-finite tax-lot amount in {column}.")
                converted = numeric * rate
                if not converted.map(math.isfinite).all():
                    raise ValueError(f"FX conversion overflowed for {column}.")
                frame[f"{column} ({base})"] = converted
    return {
        "source_currency": source, "base_currency": base, "fx_rate_to_base": rate,
        "fx_date": mark["FX Date"].isoformat(), "fx_age_days": age,
        "fx_status": "CURRENT", "realized": realized_out, "open_lots": open_out,
        "realized_gain_loss_base": float(realized_out.get(f"Realized Gain/Loss ({base})", pd.Series(dtype=float)).sum()),
        "open_cost_basis_base": float(open_out.get(f"Remaining Cost Basis ({base})", pd.Series(dtype=float)).sum()),
    }



def mark_open_tax_lots(
    open_lots: pd.DataFrame,
    market_prices: pd.DataFrame,
    as_of,
    max_quote_age_days: int = 3,
) -> dict:
    """Mark remaining tax lots to explicit dated prices; reject missing or stale marks."""
    from datetime import date
    if isinstance(max_quote_age_days, bool) or not isinstance(max_quote_age_days, int) or max_quote_age_days < 0:
        raise ValueError("Maximum quote age must be a non-negative whole number.")
    valuation_date = pd.Timestamp(as_of).date()
    if not isinstance(valuation_date, date):
        raise ValueError("Valuation date must be a date.")
    if not isinstance(open_lots, pd.DataFrame) or open_lots.columns.has_duplicates:
        raise ValueError("Open tax lots must be a DataFrame with unique columns.")
    required_lots = {"Symbol", "Acquired UTC", "Remaining Quantity", "Unit Cost Basis", "Remaining Cost Basis"}
    if not required_lots.issubset(open_lots.columns):
        raise ValueError("Open tax lots are missing required columns.")
    if not isinstance(market_prices, pd.DataFrame) or market_prices.columns.has_duplicates:
        raise ValueError("Market prices must be a DataFrame with unique columns.")
    required_prices = {"Symbol", "Price", "Valuation Date"}
    if not required_prices.issubset(market_prices.columns):
        raise ValueError("Market prices require Symbol, Price and Valuation Date.")
    marks = market_prices[list(required_prices)].copy()
    marks["Symbol"] = marks["Symbol"].astype(str).str.strip().str.upper()
    marks["Price"] = pd.to_numeric(marks["Price"], errors="coerce")
    parsed = pd.to_datetime(marks["Valuation Date"], errors="coerce", utc=True)
    if marks["Symbol"].eq("").any() or marks["Symbol"].duplicated().any():
        raise ValueError("Market-price symbols must be non-empty and unique.")
    prices = marks["Price"].to_numpy(dtype=float)
    if not marks["Price"].notna().all() or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Market prices must be finite and positive.")
    if parsed.isna().any() or (parsed.dt.date > valuation_date).any():
        raise ValueError("Market-price date is invalid or after valuation date.")
    marks["Quote Date"] = parsed.dt.date
    marks["Quote Age (Days)"] = [(valuation_date - d).days for d in marks["Quote Date"]]
    mark_map = marks.set_index("Symbol").to_dict("index")
    out = open_lots.copy()
    if out.empty:
        for col in ["Market Price", "Market Value", "Unrealized Gain/Loss", "Unrealized Return (%)", "Holding Days", "Quote Age (Days)"]:
            out[col] = pd.Series(dtype=float)
        return {"lots": out, "market_value": 0.0, "unrealized_gain_loss": 0.0, "quote_status": "CURRENT"}
    out["Symbol"] = out["Symbol"].astype(str).str.strip().str.upper()
    if out["Symbol"].eq("").any():
        raise ValueError("Open tax-lot symbols must be non-empty.")
    acquired = pd.to_datetime(out["Acquired UTC"], utc=True, errors="coerce")
    if acquired.isna().any() or (acquired.dt.date > valuation_date).any():
        raise ValueError("Open tax-lot acquisition date is invalid or after valuation date.")
    for col in ["Remaining Quantity", "Unit Cost Basis", "Remaining Cost Basis"]:
        numeric = pd.to_numeric(out[col], errors="coerce")
        values = numeric.to_numpy(dtype=float)
        if numeric.isna().any() or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Open tax-lot {col} must be finite and non-negative.")
        out[col] = numeric
    missing = sorted(set(out["Symbol"]) - set(mark_map))
    if missing:
        raise ValueError("Missing market-price marks for: " + ", ".join(missing))
    selected = out["Symbol"].map(mark_map)
    ages = selected.map(lambda item: int(item["Quote Age (Days)"]))
    if (ages > max_quote_age_days).any():
        stale = sorted(set(out.loc[ages > max_quote_age_days, "Symbol"]))
        raise ValueError("Stale market-price marks for: " + ", ".join(stale))
    out["Market Price"] = selected.map(lambda item: float(item["Price"]))
    out["Quote Age (Days)"] = ages
    out["Market Value"] = out["Remaining Quantity"] * out["Market Price"]
    out["Unrealized Gain/Loss"] = out["Market Value"] - out["Remaining Cost Basis"]
    denominator = out["Remaining Cost Basis"].replace(0, np.nan)
    out["Unrealized Return (%)"] = (out["Unrealized Gain/Loss"] / denominator) * 100.0
    out["Holding Days"] = [(valuation_date - d.date()).days for d in acquired]
    calculated = out[["Market Value", "Unrealized Gain/Loss"]].to_numpy(dtype=float)
    if not np.isfinite(calculated).all():
        raise ValueError("Open tax-lot market valuation overflowed.")
    market_value = float(out["Market Value"].sum())
    unrealized = float(out["Unrealized Gain/Loss"].sum())
    if not np.isfinite([market_value, unrealized]).all():
        raise ValueError("Open tax-lot aggregate valuation overflowed.")
    return {"lots": out, "market_value": market_value, "unrealized_gain_loss": unrealized, "quote_status": "CURRENT"}


def build_portfolio_pnl_income_summary(
    realized: pd.DataFrame,
    marked_open_lots: pd.DataFrame | None,
    dividend_events: pd.DataFrame,
    account_id: str,
    account_currency: str,
) -> pd.DataFrame:
    """Consolidate portfolio P&L and dividend income by currency without FX assumptions."""
    account = str(account_id or "").strip().upper()
    base = str(account_currency or "").strip().upper()
    if not account or not base:
        raise ValueError("Portfolio account and currency are required.")
    if not isinstance(realized, pd.DataFrame) or not isinstance(dividend_events, pd.DataFrame):
        raise ValueError("Realized results and dividend events must be DataFrames.")
    if marked_open_lots is not None and not isinstance(marked_open_lots, pd.DataFrame):
        raise ValueError("Marked open lots must be a DataFrame.")
    required_realized = {"Realized Gain/Loss"}
    required_dividends = {"account_id", "currency", "gross_amount", "withholding", "net_amount", "status"}
    if not required_realized.issubset(realized.columns):
        raise ValueError("Realized results are missing Realized Gain/Loss.")
    if dividend_events.empty and not required_dividends.issubset(dividend_events.columns):
        dividend_events = pd.DataFrame(columns=sorted(required_dividends))
    elif not required_dividends.issubset(dividend_events.columns):
        raise ValueError("Dividend events are missing required accounting columns.")
    def finite_total(frame: pd.DataFrame, column: str) -> float:
        values = pd.to_numeric(frame[column], errors="coerce")
        raw = values.to_numpy(dtype=float)
        if values.isna().any() or not np.isfinite(raw).all():
            raise ValueError(f"Non-finite accounting amount in {column}.")
        total = float(values.sum())
        if not np.isfinite(total):
            raise ValueError(f"Accounting aggregate overflowed in {column}.")
        return total
    realized_pnl = finite_total(realized, "Realized Gain/Loss") if not realized.empty else 0.0
    unrealized_pnl = 0.0
    market_value = 0.0
    valuation_status = "UNMARKED"
    if marked_open_lots is not None:
        if not {"Market Value", "Unrealized Gain/Loss"}.issubset(marked_open_lots.columns):
            raise ValueError("Marked open lots require Market Value and Unrealized Gain/Loss.")
        market_value = finite_total(marked_open_lots, "Market Value") if not marked_open_lots.empty else 0.0
        unrealized_pnl = finite_total(marked_open_lots, "Unrealized Gain/Loss") if not marked_open_lots.empty else 0.0
        valuation_status = "MARKED"
    events = dividend_events.copy()
    events["account_id"] = events["account_id"].astype(str).str.strip().str.upper()
    events = events[events["account_id"] == account]
    if not events.empty:
        events["currency"] = events["currency"].astype(str).str.strip().str.upper()
        if events["currency"].eq("").any():
            raise ValueError("Dividend currency cannot be empty.")
        for column in ["gross_amount", "withholding", "net_amount"]:
            values = pd.to_numeric(events[column], errors="coerce")
            if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"Dividend {column} must be finite.")
            events[column] = values
        if (events["gross_amount"] < 0).any() or (events["withholding"] < 0).any() or (events["net_amount"] < 0).any():
            raise ValueError("Dividend amounts cannot be negative.")
        if (events["withholding"] > events["gross_amount"] + 0.01).any():
            raise ValueError("Dividend withholding cannot exceed gross amount.")
    currencies = sorted(set(events["currency"].tolist()) | {base})
    rows = []
    for currency in currencies:
        group = events[events["currency"] == currency] if not events.empty else events
        received = group[group["status"].astype(str).str.upper() == "RECEIVED"]
        expected = group[group["status"].astype(str).str.upper() == "EXPECTED"]
        rows.append({
            "Currency": currency,
            "Realized Gain/Loss": realized_pnl if currency == base else None,
            "Unrealized Gain/Loss": unrealized_pnl if currency == base else None,
            "Open-Lot Market Value": market_value if currency == base else None,
            "Valuation Status": valuation_status if currency == base else "NOT_APPLICABLE",
            "Received Dividend Gross": finite_total(received, "gross_amount") if not received.empty else 0.0,
            "Received Withholding": finite_total(received, "withholding") if not received.empty else 0.0,
            "Received Dividend Net": finite_total(received, "net_amount") if not received.empty else 0.0,
            "Expected Dividend Net": finite_total(expected, "net_amount") if not expected.empty else 0.0,
            "Received Events": len(received), "Expected Events": len(expected),
        })
    return pd.DataFrame(rows)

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
    marked_open_lots = None
    st.subheader("Remaining open lots")
    if not open_lots.empty:
        st.dataframe(open_lots, use_container_width=True, hide_index=True)
        st.download_button("EXPORT OPEN LOTS CSV", open_lots.to_csv(index=False).encode("utf-8"),
                           "ulil_open_tax_lots.csv", "text/csv")
        st.subheader("Open-lot market valuation")
        st.caption("Upload explicit dated market prices. CSV columns: Symbol, Price, Valuation Date. No automatic or inferred marks.")
        quote_file = st.file_uploader("Upload market-price marks CSV", type=["csv"], key="ulil_tax_lot_market_marks")
        if quote_file is not None:
            valuation_date = st.date_input("Market valuation date", value=date.today(), max_value=date.today(), key="ulil_tax_lot_market_date")
            quote_age = st.number_input("Maximum quote age (days)", min_value=0, max_value=90, value=3, key="ulil_tax_lot_quote_age")
            try:
                marked = mark_open_tax_lots(open_lots, pd.read_csv(quote_file), valuation_date, int(quote_age))
                marked_open_lots = marked["lots"]
                metrics = st.columns(3)
                metrics[0].metric("OPEN LOT MARKET VALUE", f'{marked["market_value"]:,.2f}')
                metrics[1].metric("UNREALIZED GAIN / LOSS", f'{marked["unrealized_gain_loss"]:,.2f}')
                metrics[2].metric("QUOTE CONTROL", marked["quote_status"])
                st.dataframe(marked["lots"], use_container_width=True, hide_index=True)
                st.download_button("EXPORT MARKED OPEN LOTS CSV", marked["lots"].to_csv(index=False).encode("utf-8"),
                                   "ulil_tax_lots_marked_to_market.csv", "text/csv")
            except (ValueError, KeyError, TypeError) as exc:
                st.error(str(exc))
    else:
        st.success("Seluruh lot telah ditutup.")

    st.subheader("Consolidated portfolio P&L & dividend income")
    try:
        try:
            from .dividend_income import list_events as list_dividend_events
        except ImportError:
            from dividend_income import list_events as list_dividend_events
        dividend_events = list_dividend_events(selected)
        pnl_summary = build_portfolio_pnl_income_summary(
            realized, marked_open_lots, dividend_events, selected, snap["account"]["currency"]
        )
        st.caption("Realized P&L, dividend cash income and expected income are separated by currency. Unrealized P&L appears after dated market-price marks are supplied above.")
        st.dataframe(pnl_summary, use_container_width=True, hide_index=True)
        st.download_button("EXPORT CONSOLIDATED P&L & INCOME CSV", pnl_summary.to_csv(index=False).encode("utf-8"),
                           "ulil_portfolio_pnl_income_by_currency.csv", "text/csv")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Portfolio P&L summary: {exc}")

    st.subheader("Base-currency tax-lot translation")
    st.caption("Opsional: unggah FX marks dengan kolom Currency, Rate to Base, Valuation Date. Nilai native tetap dipertahankan; kurs tidak pernah ditebak.")
    fx_upload = st.file_uploader("Upload dated FX marks CSV", type=["csv"], key="tax_lot_fx_marks")
    if fx_upload is not None:
        try:
            fx_marks = pd.read_csv(fx_upload)
            if "Currency" not in fx_marks.columns:
                raise ValueError("Kolom Currency tidak ditemukan.")
            currencies = sorted(set(fx_marks["Currency"].astype(str).str.strip().str.upper()))
            base_currency = st.selectbox("Reporting base currency", currencies, key="tax_lot_reporting_currency")
            as_of = st.date_input("FX valuation date", value=date.today(), key="tax_lot_fx_as_of")
            max_fx_age = st.number_input("Maximum FX mark age (days)", min_value=0, max_value=365, value=3, step=1, key="tax_lot_fx_max_age")
            try:
                translated = translate_tax_lot_analytics_to_base(
                    realized, open_lots, snap["account"]["currency"], base_currency,
                    fx_marks, as_of, int(max_fx_age)
                )
                st.metric(f"REALIZED GAIN / LOSS ({base_currency})", f'{translated["realized_gain_loss_base"]:,.2f}')
                st.metric(f"OPEN COST BASIS ({base_currency})", f'{translated["open_cost_basis_base"]:,.2f}')
                st.caption(f'FX {translated["source_currency"]} → {base_currency}: {translated["fx_rate_to_base"]:,.8g} · {translated["fx_date"]} · age {translated["fx_age_days"]} day(s)')
                if not translated["realized"].empty:
                    st.dataframe(translated["realized"], use_container_width=True, hide_index=True)
                    st.download_button("EXPORT BASE-CURRENCY REALIZED CSV", translated["realized"].to_csv(index=False).encode("utf-8"), f"ulil_tax_lots_{method.lower()}_{base_currency.lower()}.csv", "text/csv")
                if not translated["open_lots"].empty:
                    st.dataframe(translated["open_lots"], use_container_width=True, hide_index=True)
                    st.download_button("EXPORT BASE-CURRENCY OPEN LOTS CSV", translated["open_lots"].to_csv(index=False).encode("utf-8"), f"ulil_open_tax_lots_{base_currency.lower()}.csv", "text/csv")
            except ValueError as exc:
                st.error(f"FX translation tidak dilakukan: {exc}")
        except (ValueError, TypeError, pd.errors.ParserError) as exc:
            st.error(f"FX CSV tidak valid: {exc}")
    st.caption("Biaya beli dan jual dialokasikan proporsional ke lot. Tidak menghitung pajak final, wash-sale rules, corporate-action basis adjustments, withholding, kurs lintas mata uang, atau ketentuan pajak negara tertentu. Hasil dapat berbeda dari metode pajak yang diwajibkan yurisdiksi Anda.")
