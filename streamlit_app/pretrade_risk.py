"""Pre-trade risk controls and compliance gate for paper-order workflows."""
from __future__ import annotations

import pandas as pd
import streamlit as st

HOLDING_COLUMNS = ["Symbol", "Quantity", "Market Price"]
ORDER_COLUMNS = ["Symbol", "Side", "Quantity", "Reference Price"]


def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    if out[columns].isna().any().any():
        raise ValueError("Kolom numerik berisi nilai kosong atau non-numerik.")
    if (out[columns] < 0).any().any():
        raise ValueError("Nilai numerik tidak boleh negatif.")
    return out


def validate_holdings(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in HOLDING_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Kolom holdings wajib: " + ", ".join(missing))
    d = frame[HOLDING_COLUMNS].copy()
    d["Symbol"] = d["Symbol"].astype(str).str.strip().str.upper()
    if d["Symbol"].eq("").any():
        raise ValueError("Symbol holdings wajib diisi.")
    d = _numeric(d, ["Quantity", "Market Price"])
    return d


def validate_orders(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ORDER_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Kolom orders wajib: " + ", ".join(missing))
    d = frame.copy()
    d["Symbol"] = d["Symbol"].astype(str).str.strip().str.upper()
    d["Side"] = d["Side"].astype(str).str.strip().str.upper()
    if d["Symbol"].eq("").any() or not d["Side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Symbol wajib diisi dan Side hanya BUY/SELL.")
    d = _numeric(d, ["Quantity", "Reference Price"])
    if (d[["Quantity", "Reference Price"]] <= 0).any().any():
        raise ValueError("Quantity dan Reference Price order harus lebih besar dari nol.")
    if "ADV" not in d:
        d["ADV"] = float("nan")
    else:
        d["ADV"] = pd.to_numeric(d["ADV"], errors="coerce")
        if (d["ADV"].dropna() <= 0).any():
            raise ValueError("ADV yang diisi harus lebih besar dari nol.")
    return d


def evaluate_pretrade(holdings: pd.DataFrame, orders: pd.DataFrame, *,
                      cash_available: float, max_order_notional: float,
                      max_gross_exposure: float, max_symbol_concentration_pct: float,
                      max_adv_participation_pct: float = 10.0,
                      restricted_symbols: list[str] | None = None,
                      allowed_symbols: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Evaluate sequential hypothetical orders; this function never routes or executes them."""
    h = validate_holdings(holdings)
    o = validate_orders(orders)
    limits = [cash_available, max_order_notional, max_gross_exposure]
    if any(pd.isna(x) or float(x) < 0 for x in limits):
        raise ValueError("Cash dan batas eksposur harus bernilai non-negatif.")
    if not 0 <= max_symbol_concentration_pct <= 100:
        raise ValueError("Batas konsentrasi harus berada pada 0–100%.")
    if not 0 < max_adv_participation_pct <= 100:
        raise ValueError("Batas partisipasi ADV harus berada pada (0, 100].")

    positions = (h.assign(Market_Value=h["Quantity"] * h["Market Price"])
                   .groupby("Symbol")["Market_Value"].sum().to_dict())
    quantities = h.groupby("Symbol")["Quantity"].sum().to_dict()
    gross = float(sum(positions.values()))
    cash = float(cash_available)
    restricted = {str(x).strip().upper() for x in (restricted_symbols or []) if str(x).strip()}
    allowed = {str(x).strip().upper() for x in (allowed_symbols or []) if str(x).strip()}
    rows = []

    for idx, order in o.reset_index(drop=True).iterrows():
        symbol, side = order["Symbol"], order["Side"]
        qty, price = float(order["Quantity"]), float(order["Reference Price"])
        notional = qty * price
        reasons, warnings = [], []
        if notional > max_order_notional:
            reasons.append("ORDER_NOTIONAL_LIMIT")
        if symbol in restricted:
            reasons.append("RESTRICTED_SYMBOL")
        if allowed and symbol not in allowed:
            reasons.append("NOT_ON_ALLOWLIST")
        if side == "SELL" and qty > float(quantities.get(symbol, 0.0)):
            reasons.append("INSUFFICIENT_POSITION")
        adv = order.get("ADV")
        if pd.notna(adv) and qty / float(adv) * 100 > max_adv_participation_pct:
            reasons.append("ADV_PARTICIPATION_LIMIT")
        elif pd.isna(adv):
            warnings.append("ADV_NOT_PROVIDED")

        signed = notional if side == "BUY" else -notional
        projected_symbol = max(0.0, float(positions.get(symbol, 0.0)) + signed)
        projected_gross = max(0.0, gross + signed)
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
            "Decision": decision, "Reasons": "; ".join(reasons),
            "Warnings": "; ".join(warnings),
        })
        # Conservative sequential reservation: only approved orders alter subsequent projected state.
        if decision == "APPROVE":
            positions[symbol] = projected_symbol
            gross = projected_gross
            quantities[symbol] = float(quantities.get(symbol, 0.0)) + (qty if side == "BUY" else -qty)
            if side == "BUY":
                cash -= notional

    report = {
        "Orders Reviewed": len(rows),
        "Approved": sum(r["Decision"] == "APPROVE" for r in rows),
        "Warnings": sum(r["Decision"] == "WARNING" for r in rows),
        "Rejected": sum(r["Decision"] == "REJECT" for r in rows),
        "Ending Cash Reserved": cash,
        "Projected Gross Exposure": gross,
    }
    return pd.DataFrame(rows), report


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
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("HOLDINGS CSV TEMPLATE", hold_template.to_csv(index=False).encode(), "ulil_risk_holdings_template.csv", "text/csv")
        holdings_file = st.file_uploader("Upload current holdings CSV", type=["csv"], key="pretrade_holdings")
    with c2:
        st.download_button("ORDERS CSV TEMPLATE", order_template.to_csv(index=False).encode(), "ulil_pretrade_orders_template.csv", "text/csv")
        orders_file = st.file_uploader("Upload proposed orders CSV", type=["csv"], key="pretrade_orders")
    holdings = pd.read_csv(holdings_file) if holdings_file else hold_template
    orders = pd.read_csv(orders_file) if orders_file else order_template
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
    st.dataframe(holdings, use_container_width=True, hide_index=True)
    st.write("Proposed orders")
    st.dataframe(orders, use_container_width=True, hide_index=True)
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
        if summary["Rejected"]:
            st.error("Terdapat order yang ditolak oleh policy gate. Jangan teruskan order tersebut pada paper OMS.")
        elif summary["Warnings"]:
            st.warning("Terdapat order dengan data pendukung yang belum lengkap.")
        else:
            st.success("Seluruh order lolos batas yang dikonfigurasi. Tetap periksa asumsi dan data input.")
    st.caption("Sequential local checks only. Does not model derivatives margin, intraday buying power, taxes, settlement, short locate, borrow availability, issuer/group exposure, correlated stress, live ADV, exchange rules or broker permissions. No order is routed, modified or executed.")
