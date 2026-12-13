"""Pre-trade risk controls and compliance gate for paper-order workflows."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

HOLDING_COLUMNS = ["Symbol", "Quantity", "Market Price"]
ORDER_COLUMNS = ["Symbol", "Side", "Quantity", "Reference Price"]


def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if out[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Numeric field {column} cannot contain boolean values.")
        out[column] = pd.to_numeric(out[column], errors="coerce")
    values = out[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Kolom numerik berisi nilai kosong, non-numerik, atau tidak finite.")
    if (out[columns] < 0).any().any():
        raise ValueError("Nilai numerik tidak boleh negatif.")
    return out


def validate_holdings(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
        raise ValueError("Holdings must be a DataFrame with unique columns.")
    missing = [c for c in HOLDING_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Kolom holdings wajib: " + ", ".join(missing))
    d = frame[HOLDING_COLUMNS].copy()
    if d["Symbol"].isna().any():
        raise ValueError("Symbol holdings wajib diisi.")
    d["Symbol"] = d["Symbol"].astype(str).str.strip().str.upper()
    if d["Symbol"].eq("").any():
        raise ValueError("Symbol holdings wajib diisi.")
    d = _numeric(d, ["Quantity", "Market Price"])
    if (d["Quantity"] > 0).any() and (d.loc[d["Quantity"] > 0, "Market Price"] <= 0).any():
        raise ValueError("Market Price untuk posisi dengan quantity positif harus lebih besar dari nol.")
    market_values = d["Quantity"].to_numpy(dtype=float) * d["Market Price"].to_numpy(dtype=float)
    if not np.isfinite(market_values).all():
        raise ValueError("Market value holdings harus finite; periksa overflow pada quantity × price.")
    return d


def validate_orders(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
        raise ValueError("Orders must be a DataFrame with unique columns.")
    missing = [c for c in ORDER_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Kolom orders wajib: " + ", ".join(missing))
    d = frame.copy()
    if d["Symbol"].isna().any() or d["Side"].isna().any():
        raise ValueError("Order Symbol and Side identifiers must be populated.")
    d["Symbol"] = d["Symbol"].astype(str).str.strip().str.upper()
    d["Side"] = d["Side"].astype(str).str.strip().str.upper()
    if d["Symbol"].eq("").any() or not d["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Symbol wajib diisi dan Side hanya BUY/SELL.")
    d = _numeric(d, ["Quantity", "Reference Price"])
    if (d[["Quantity", "Reference Price"]] <= 0).any().any():
        raise ValueError("Quantity dan Reference Price order harus lebih besar dari nol.")
    if "ADV" not in d:
        d["ADV"] = np.nan
    else:
        if d["ADV"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError("ADV cannot contain boolean values.")
        d["ADV"] = pd.to_numeric(d["ADV"], errors="coerce")
        provided = d["ADV"].notna()
        if not np.isfinite(d.loc[provided, "ADV"].to_numpy(dtype=float)).all():
            raise ValueError("ADV yang diisi harus finite.")
        if (d.loc[provided, "ADV"] <= 0).any():
            raise ValueError("ADV yang diisi harus lebih besar dari nol.")
    return d



def build_rebalance_pretrade_orders(rebalance_result: dict, reference_prices: dict,
                                    adv_by_symbol: dict | None = None) -> pd.DataFrame:
    """Convert rebalance notionals to paper-order quantities using user-confirmed prices."""
    if not isinstance(rebalance_result, dict) or not isinstance(rebalance_result.get("trades"), pd.DataFrame):
        raise ValueError("A valid portfolio rebalancing result is required.")
    trades = rebalance_result["trades"].copy()
    required = {"Ticker", "Trade Value", "Action"}
    if not required.issubset(trades.columns):
        raise ValueError("Rebalancing result requires Ticker, Trade Value and Action.")
    if trades["Ticker"].isna().any():
        raise ValueError("Rebalancing symbols must be populated.")
    trades["Ticker"] = trades["Ticker"].astype(str).str.strip().str.upper()
    if trades["Ticker"].eq("").any() or trades["Ticker"].duplicated().any():
        raise ValueError("Rebalancing symbols must be non-empty and unique.")
    raw_values = trades["Trade Value"].to_numpy(dtype=object)
    if any(isinstance(value, (bool, np.bool_)) for value in raw_values):
        raise ValueError("Rebalancing trade values cannot be boolean.")
    values = pd.to_numeric(trades["Trade Value"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Rebalancing trade values must be finite.")
    expected = np.where(values > 0.005, "BUY", np.where(values < -0.005, "SELL", "HOLD"))
    if not np.array_equal(expected, trades["Action"].astype(str).str.upper().to_numpy()):
        raise ValueError("Rebalancing actions do not reconcile with signed trade values.")
    prices = {}
    for symbol, value in (reference_prices or {}).items():
        key = str(symbol).strip().upper()
        if not key or key in prices or isinstance(value, (bool, np.bool_)):
            raise ValueError("Reference prices must have unique symbols and numeric values.")
        try:
            price = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Reference prices must be numeric.") from exc
        if not np.isfinite(price) or price <= 0:
            raise ValueError("Reference prices must be finite and greater than zero.")
        prices[key] = price
    advs = {}
    for symbol, value in (adv_by_symbol or {}).items():
        key = str(symbol).strip().upper()
        if not key or key in advs or isinstance(value, (bool, np.bool_)):
            raise ValueError("ADV values must have unique symbols and numeric values.")
        try:
            adv = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("ADV values must be numeric.") from exc
        if not np.isfinite(adv) or adv <= 0:
            raise ValueError("Provided ADV values must be finite and greater than zero.")
        advs[key] = adv
    active = trades.loc[expected != "HOLD"].copy()
    missing_prices = sorted(set(active["Ticker"]) - set(prices))
    if missing_prices:
        raise ValueError("User-confirmed reference prices are required for: " + ", ".join(missing_prices))
    rows = []
    for _, trade in active.iterrows():
        symbol = trade["Ticker"]
        notional = abs(float(trade["Trade Value"]))
        price = prices[symbol]
        quantity = notional / price
        if not np.isfinite([notional, quantity]).all() or quantity <= 0:
            raise ValueError(f"Converted order quantity is invalid for {symbol}.")
        row = {"Symbol": symbol, "Side": str(trade["Action"]).upper(),
               "Quantity": quantity, "Reference Price": price}
        if symbol in advs:
            row["ADV"] = advs[symbol]
        rows.append(row)
    result = pd.DataFrame(rows, columns=["Symbol", "Side", "Quantity", "Reference Price", "ADV"])
    return validate_orders(result)

def evaluate_pretrade(holdings: pd.DataFrame, orders: pd.DataFrame, *,
                      cash_available: float, max_order_notional: float,
                      max_gross_exposure: float, max_symbol_concentration_pct: float,
                      max_adv_participation_pct: float = 10.0,
                      restricted_symbols: list[str] | None = None,
                      allowed_symbols: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Evaluate hypothetical orders sequentially; never routes or executes them."""
    h = validate_holdings(holdings)
    o = validate_orders(orders)
    limit_inputs = [cash_available, max_order_notional, max_gross_exposure,
                    max_symbol_concentration_pct, max_adv_participation_pct]
    if any(isinstance(value, (bool, np.bool_)) for value in limit_inputs):
        raise ValueError("Pre-trade limits must be numeric, not boolean.")
    limits = np.asarray([cash_available, max_order_notional, max_gross_exposure], dtype=float)
    if not np.isfinite(limits).all() or (limits < 0).any():
        raise ValueError("Cash dan batas eksposur harus finite dan non-negatif.")
    if not 0 <= max_symbol_concentration_pct <= 100:
        raise ValueError("Batas konsentrasi harus berada pada 0–100%.")
    if not 0 < max_adv_participation_pct <= 100:
        raise ValueError("Batas partisipasi ADV harus berada pada (0, 100].")

    # Aggregate duplicate holding rows and retain a quantity-weighted mark per symbol.
    h = h.assign(Market_Value=h["Quantity"] * h["Market Price"])
    grouped = h.groupby("Symbol", sort=False).agg(
        Quantity=("Quantity", "sum"), Market_Value=("Market_Value", "sum")
    )
    quantities = grouped["Quantity"].to_dict()
    positions = grouped["Market_Value"].to_dict()
    marks = {
        symbol: (positions[symbol] / quantities[symbol] if quantities[symbol] > 0 else 0.0)
        for symbol in positions
    }
    gross = float(sum(positions.values()))
    cash = float(cash_available)
    if not np.isfinite(gross):
        raise ValueError("Total gross exposure holdings harus finite.")
    restricted = {str(x).strip().upper() for x in (restricted_symbols or []) if str(x).strip()}
    allowed = {str(x).strip().upper() for x in (allowed_symbols or []) if str(x).strip()}
    rows = []

    for idx, order in o.reset_index(drop=True).iterrows():
        symbol, side = order["Symbol"], order["Side"]
        qty, price = float(order["Quantity"]), float(order["Reference Price"])
        notional = qty * price
        if not np.isfinite(notional):
            raise ValueError(f"Order notional tidak finite untuk {symbol}; quantity × reference price overflow.")
        reasons, warnings = [], []
        if notional > max_order_notional:
            reasons.append("ORDER_NOTIONAL_LIMIT")
        if symbol in restricted:
            reasons.append("RESTRICTED_SYMBOL")
        if allowed and symbol not in allowed:
            reasons.append("NOT_ON_ALLOWLIST")
        current_qty = float(quantities.get(symbol, 0.0))
        if side == "SELL" and qty > current_qty:
            reasons.append("INSUFFICIENT_POSITION")
        adv = order.get("ADV")
        if pd.notna(adv) and qty / float(adv) * 100 > max_adv_participation_pct:
            reasons.append("ADV_PARTICIPATION_LIMIT")
        elif pd.isna(adv):
            warnings.append("ADV_NOT_PROVIDED")

        # Exposure uses the portfolio mark for existing shares, not the order limit price.
        current_symbol_value = float(positions.get(symbol, 0.0))
        if side == "BUY":
            projected_symbol = current_symbol_value + qty * price
            projected_gross = gross + qty * price
            projected_cash = cash - notional
        else:
            mark = float(marks.get(symbol, price))
            projected_symbol = max(0.0, current_symbol_value - qty * mark)
            projected_gross = max(0.0, gross - qty * mark)
            projected_cash = cash + notional

        if not np.isfinite(projected_symbol) or not np.isfinite(projected_gross) or not np.isfinite(projected_cash):
            raise ValueError(f"Projected exposure/cash tidak finite setelah order {idx + 1} ({symbol}).")
        concentration = projected_symbol / projected_gross * 100 if projected_gross > 0 else 0.0
        if projected_gross > max_gross_exposure:
            reasons.append("GROSS_EXPOSURE_LIMIT")
        if concentration > max_symbol_concentration_pct:
            reasons.append("SYMBOL_CONCENTRATION_LIMIT")
        if side == "BUY" and notional > cash:
            reasons.append("INSUFFICIENT_CASH")

        decision = "REJECT" if reasons else ("WARNING" if warnings else "APPROVE")
        rows.append({
            "Sequence": idx + 1, "Symbol": symbol, "Side": side, "Quantity": qty,
            "Reference Price": price, "Order Notional": notional,
            "Projected Gross Exposure": projected_gross,
            "Projected Symbol Concentration %": concentration,
            "Projected Available Cash": projected_cash,
            "Decision": decision, "Reasons": "; ".join(reasons),
            "Warnings": "; ".join(warnings),
        })
        # Only fully approved orders reserve cash and update the next order's portfolio state.
        if decision == "APPROVE":
            positions[symbol] = projected_symbol
            gross = projected_gross
            quantities[symbol] = current_qty + (qty if side == "BUY" else -qty)
            if side == "BUY":
                cash -= notional
            else:
                cash += notional
            if quantities[symbol] <= 0:
                quantities[symbol] = 0.0
                positions[symbol] = 0.0
                marks[symbol] = 0.0

    report = {
        "Orders Reviewed": len(rows),
        "Approved": sum(r["Decision"] == "APPROVE" for r in rows),
        "Warnings": sum(r["Decision"] == "WARNING" for r in rows),
        "Rejected": sum(r["Decision"] == "REJECT" for r in rows),
        "Ending Cash Available": cash,
        "Projected Gross Exposure": gross,
    }
    return pd.DataFrame(rows), report



def build_oms_paper_order_handoff(decisions: pd.DataFrame) -> pd.DataFrame:
    """Return only fully approved pre-trade rows as paper OMS parent-order tickets."""
    if not isinstance(decisions, pd.DataFrame) or decisions.empty:
        raise ValueError("A non-empty pre-trade decision ledger is required.")
    required = {"Symbol", "Side", "Quantity", "Reference Price", "Decision", "Warnings", "Reasons"}
    missing = required.difference(decisions.columns)
    if missing:
        raise ValueError("Pre-trade decisions missing columns: " + ", ".join(sorted(missing)))
    if not decisions["Decision"].eq("APPROVE").all():
        raise ValueError("OMS handoff requires every order to have an APPROVE decision.")
    warnings = decisions["Warnings"].fillna("").astype(str).str.strip()
    reasons = decisions["Reasons"].fillna("").astype(str).str.strip()
    if warnings.ne("").any() or reasons.ne("").any():
        raise ValueError("OMS handoff is blocked when any warning or rejection reason remains.")
    rows = decisions[["Symbol", "Side", "Quantity", "Reference Price"]].copy()
    if rows[["Symbol", "Side"]].isna().any().any():
        raise ValueError("Approved OMS tickets require populated symbols and sides.")
    rows["Symbol"] = rows["Symbol"].astype(str).str.strip().str.upper()
    rows["Side"] = rows["Side"].astype(str).str.strip().str.upper()
    if rows["Symbol"].eq("").any() or not rows["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("OMS ticket symbols and BUY/SELL sides must be valid.")
    if rows["Symbol"].duplicated().any():
        raise ValueError("Aggregate duplicate symbols before creating OMS parent orders.")
    for column in ("Quantity", "Reference Price"):
        if rows[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} cannot contain boolean values.")
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    numeric = rows[["Quantity", "Reference Price"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError("OMS ticket quantities and reference prices must be finite and positive.")
    if not np.isfinite(numeric[:, 0] * numeric[:, 1]).all():
        raise ValueError("OMS ticket notional overflowed.")
    return rows.reset_index(drop=True)

def pretrade_risk_page() -> None:
    st.title("PRE-TRADE RISK CONTROLS & COMPLIANCE GATE")
    st.caption("Sequential policy checks for proposed paper orders. A pass is a local policy result, not broker/exchange approval.")
    hold_template = pd.DataFrame([
        {"Symbol": "BBCA.JK", "Quantity": 1000, "Market Price": 9500},
        {"Symbol": "TLKM.JK", "Quantity": 2000, "Market Price": 3000},
    ])
    order_template = pd.DataFrame([
        {"Symbol": "BBCA.JK", "Side": "BUY", "Quantity": 100, "Reference Price": 9500, "ADV": 250000},
        {"Symbol": "TLKM.JK", "Side": "SELL", "Quantity": 100, "Reference Price": 3000, "ADV": 180000},
    ])
    rebalance_result = st.session_state.get("ulil_rebalance_result")
    if isinstance(rebalance_result, dict) and isinstance(rebalance_result.get("trades"), pd.DataFrame):
        active_trades = rebalance_result["trades"]
        active_trades = active_trades[active_trades["Action"].isin(["BUY", "SELL"])]
        if not active_trades.empty:
            with st.expander("REBALANCING → PRE-TRADE RISK HANDOFF", expanded=True):
                st.caption("Notional dikonversi menjadi quantity setelah Anda mengisi reference price. ADV opsional; jika kosong, risk gate memberi warning.")
                handoff_prices, handoff_adv = {}, {}
                handoff_cols = st.columns(min(3, len(active_trades)))
                for idx, trade in active_trades.reset_index(drop=True).iterrows():
                    symbol = str(trade["Ticker"]).strip().upper()
                    with handoff_cols[idx % len(handoff_cols)]:
                        handoff_prices[symbol] = st.number_input(
                            f"{symbol} reference price", min_value=0.0, value=0.0,
                            key=f"ulil_pretrade_ref_{symbol}")
                        handoff_adv[symbol] = st.number_input(
                            f"{symbol} ADV (optional; 0 = not supplied)", min_value=0.0, value=0.0,
                            key=f"ulil_pretrade_adv_{symbol}")
                if st.button("TRANSFER REBALANCING ORDERS TO PRE-TRADE", type="primary"):
                    try:
                        supplied_adv = {k: v for k, v in handoff_adv.items() if v > 0}
                        st.session_state["ulil_pretrade_handoff_orders"] = build_rebalance_pretrade_orders(
                            rebalance_result, handoff_prices, supplied_adv)
                        st.session_state.pop("ulil_pretrade_last_report", None)
                        st.session_state.pop("ulil_pretrade_last_summary", None)
                        st.success("Orders transferred. Review converted quantities and run the risk gate.")
                    except (ValueError, TypeError) as exc:
                        st.error(str(exc))
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("HOLDINGS CSV TEMPLATE", hold_template.to_csv(index=False).encode(), "ulil_risk_holdings_template.csv", "text/csv")
        holdings_file = st.file_uploader("Upload current holdings CSV", type=["csv"], key="pretrade_holdings")
    with c2:
        st.download_button("ORDERS CSV TEMPLATE", order_template.to_csv(index=False).encode(), "ulil_pretrade_orders_template.csv", "text/csv")
        orders_file = st.file_uploader("Upload proposed orders CSV", type=["csv"], key="pretrade_orders")
    try:
        holdings = pd.read_csv(holdings_file) if holdings_file else hold_template
        handoff_orders = st.session_state.get("ulil_pretrade_handoff_orders")
        orders = (pd.read_csv(orders_file) if orders_file else
                  handoff_orders.copy() if isinstance(handoff_orders, pd.DataFrame) else order_template)
    except Exception as exc:
        st.error(f"CSV tidak dapat dibaca: {exc}")
        return
    st.subheader("Policy limits")
    a, b, c = st.columns(3)
    cash = a.number_input("Available cash", min_value=0.0, value=25_000_000.0, step=1_000_000.0)
    max_order = b.number_input("Maximum order notional", min_value=0.0, value=10_000_000.0, step=500_000.0)
    max_gross = c.number_input("Maximum gross exposure", min_value=0.0, value=100_000_000.0, step=1_000_000.0)
    d, e = st.columns(2)
    concentration = d.slider("Maximum single-symbol concentration (%)", 1, 100, 30)
    participation = e.slider("Maximum ADV participation (%)", 1, 100, 10)
    restricted_text = st.text_input("Restricted symbols (comma-separated)", "GOTO.JK, BUKA.JK")
    allow_text = st.text_input("Optional allowlist (blank = unrestricted)", "")
    st.subheader("Input review")
    st.write("Holdings")
    st.dataframe(holdings, use_container_width=True)
    st.write("Proposed orders")
    st.dataframe(orders, use_container_width=True)
    if st.button("RUN PRE-TRADE RISK CHECK", type="primary"):
        try:
            restricted = [x.strip() for x in restricted_text.split(",") if x.strip()]
            allowed = [x.strip() for x in allow_text.split(",") if x.strip()]
            result, summary = evaluate_pretrade(
                holdings, orders, cash_available=cash, max_order_notional=max_order,
                max_gross_exposure=max_gross, max_symbol_concentration_pct=concentration,
                max_adv_participation_pct=participation,
                restricted_symbols=restricted, allowed_symbols=allowed,
            )
            st.session_state["ulil_pretrade_last_report"] = result
            st.session_state["ulil_pretrade_last_summary"] = summary
        except Exception as exc:
            st.error(f"Risk check gagal: {exc}")
    result = st.session_state.get("ulil_pretrade_last_report")
    summary = st.session_state.get("ulil_pretrade_last_summary")
    if result is not None:
        st.subheader("Risk decision ledger")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Orders reviewed", summary["Orders Reviewed"])
        k2.metric("Approved", summary["Approved"])
        k3.metric("Warnings", summary["Warnings"])
        k4.metric("Rejected", summary["Rejected"])
        st.dataframe(result, use_container_width=True, hide_index=True)
        st.download_button("EXPORT RISK DECISION AUDIT CSV", result.to_csv(index=False).encode(), "ulil_pretrade_risk_audit.csv", "text/csv")
        st.download_button("EXPORT SUMMARY CSV", pd.DataFrame([summary]).to_csv(index=False).encode(), "ulil_pretrade_risk_summary.csv", "text/csv")
        st.markdown("**PRE-TRADE → OMS PAPER ORDER HANDOFF**")
        st.caption("Only fully APPROVE rows with no warnings can become OMS parent tickets. This creates paper records; it does not route to a broker.")
        if summary["Approved"] == len(result) and summary["Warnings"] == 0 and summary["Rejected"] == 0:
            try:
                oms_tickets = build_oms_paper_order_handoff(result)
                try:
                    from .order_management import create_order
                    from .oms_persistence import save_order_events_batch, load_state
                    from .portfolio_ledger import list_accounts
                except ImportError:
                    from order_management import create_order
                    from oms_persistence import save_order_events_batch, load_state
                    from portfolio_ledger import list_accounts
                account_rows = list_accounts()
                account_options = [row["account_id"] for row in account_rows]
                if account_options:
                    selected_account = st.selectbox("OMS paper account", account_options, key="pretrade_oms_account")
                    import hashlib
                    import json
                    batch_identity = {
                        "account": selected_account,
                        "tickets": oms_tickets.to_dict("records"),
                    }
                    batch_key = hashlib.sha256(
                        json.dumps(batch_identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
                    ).hexdigest()
                    created_keys = st.session_state.setdefault("ulil_pretrade_oms_batches", [])
                    if batch_key in created_keys:
                        st.info("This exact approved batch has already been transferred to OMS in this session.")
                    elif st.button("CREATE APPROVED PAPER PARENT ORDERS IN OMS", type="primary", key=f"pretrade_oms_create_{batch_key}"):
                        try:
                            if not st.session_state.get("ulil_oms_persistence_loaded"):
                                stored_orders, stored_events = load_state()
                                st.session_state.setdefault("ulil_oms_orders", stored_orders)
                                st.session_state.setdefault("ulil_oms_events", stored_events)
                                st.session_state["ulil_oms_persistence_loaded"] = True
                            orders = st.session_state.setdefault("ulil_oms_orders", [])
                            events = st.session_state.setdefault("ulil_oms_events", [])
                            existing_ids = {str(row.get("Order ID")) for row in orders}
                            created = []
                            for _, ticket in oms_tickets.iterrows():
                                order = create_order(
                                    ticket["Symbol"], ticket["Side"], "MARKET",
                                    float(ticket["Quantity"]), float(ticket["Reference Price"]),
                                    tif="DAY", account_id=selected_account,
                                )
                                if order["Order ID"] in existing_ids:
                                    raise ValueError("Generated OMS order ID collision; no further tickets were created.")
                                event = {
                                    "Timestamp UTC": order["Created UTC"], "Order ID": order["Order ID"],
                                    "Action": "CREATE", "Previous Status": None, "New Status": order["Status"],
                                    "Fill Quantity": 0.0, "Fill Price": None,
                                    "Remaining Quantity": order["Remaining Quantity"],
                                    "Source": "PRETRADE_APPROVED_HANDOFF", "Pre-Trade Batch Key": batch_key,
                                }
                                created.append((order, event))
                                existing_ids.add(order["Order ID"])
                            save_order_events_batch(created)
                            for order, event in created:
                                orders.insert(0, order)
                                events.append(event)
                            st.session_state["ulil_oms_orders"] = orders
                            st.session_state["ulil_oms_events"] = events
                            created_keys.append(batch_key)
                            st.success(f"{len(created)} approved parent order(s) created in OMS · PAPER ONLY. Open Order Management to review.")
                        except (ValueError, TypeError, KeyError) as exc:
                            st.error(f"OMS handoff failed: {exc}")
                else:
                    st.warning("No paper account is configured. Create a paper account in Portfolio Ledger first.")
            except (ValueError, TypeError) as exc:
                st.error(f"OMS handoff is unavailable: {exc}")
        else:
            st.info("OMS handoff remains locked until every order is APPROVE with zero warnings and zero rejections.")
        if summary["Rejected"]:
            st.error("Terdapat order yang ditolak oleh policy gate. Jangan teruskan order tersebut pada paper OMS.")
        elif summary["Warnings"]:
            st.warning("Terdapat order dengan data pendukung yang belum lengkap.")
        else:
            st.success("Seluruh order lolos batas yang dikonfigurasi. Tetap periksa asumsi dan data input.")
    st.caption("Sequential local checks only. Does not model derivatives margin, intraday buying power, taxes, settlement, short locate, borrow availability, issuer/group exposure, correlated stress, live ADV, exchange rules or broker permissions. No order is routed, modified or executed.")
