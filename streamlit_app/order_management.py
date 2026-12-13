from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
import numpy as np
import pandas as pd
import streamlit as st

try:
    from .oms_persistence import database_path, load_state, save_order_event, save_ems_artifact, load_latest_ems_artifact
    from .portfolio_ledger import list_accounts, post_fill
except ImportError:  # Streamlit adds streamlit_app/ directly to sys.path.
    from oms_persistence import database_path, load_state, save_order_event, save_ems_artifact, load_latest_ems_artifact
    from portfolio_ledger import list_accounts, post_fill


try:
    from .oms_ems_bridge import build_ems_plan, apply_pretrade_gate, reconcile_ems_fills, summarize_parent_fill
except ImportError:
    from oms_ems_bridge import build_ems_plan, apply_pretrade_gate, reconcile_ems_fills, summarize_parent_fill

try:
    from .broker_acknowledgement import normalize_broker_acknowledgements
except ImportError:
    from broker_acknowledgement import normalize_broker_acknowledgements


ACTIVE = {"PAPER NEW", "PAPER OPEN", "PAPER PARTIALLY FILLED", "PAPER TRIGGERED"}
TERMINAL = {"PAPER FILLED", "PAPER CANCELLED", "PAPER REJECTED", "PAPER EXPIRED"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def create_order(symbol: str, side: str, order_type: str, quantity: float,
                 reference_price: float, limit_price: float | None = None,
                 stop_price: float | None = None, tif: str = "DAY",
                 account_id: str = "PAPER-DEFAULT") -> dict:
    symbol = str(symbol).strip().upper()
    side = str(side).strip().upper()
    order_type = str(order_type).strip().upper()
    tif = str(tif).strip().upper()
    account_id = str(account_id).strip().upper()
    if any(isinstance(value, (bool, np.bool_)) for value in (quantity, reference_price, limit_price, stop_price) if value is not None):
        raise ValueError("Order quantities and prices must be numeric, not boolean.")
    try:
        quantity, reference_price = float(quantity), float(reference_price)
        limit_price = None if limit_price is None else float(limit_price)
        stop_price = None if stop_price is None else float(stop_price)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Order quantities and prices must be numeric.") from exc
    if not symbol or len(symbol) > 40 or any(ch.isspace() for ch in symbol) or side not in {"BUY", "SELL"}:
        raise ValueError("Symbol dan side BUY/SELL wajib valid.")
    if not account_id:
        raise ValueError("Account ID wajib diisi.")
    if order_type not in {"MARKET", "LIMIT", "STOP", "STOP_LIMIT"}:
        raise ValueError("Order type tidak didukung.")
    if not math.isfinite(quantity) or not math.isfinite(reference_price) or quantity <= 0 or reference_price <= 0:
        raise ValueError("Quantity dan reference price harus finite dan positif.")
    if not math.isfinite(quantity * reference_price):
        raise ValueError("Order notional must be finite; quantity × reference price overflowed.")
    if tif not in {"DAY", "GTC", "IOC", "FOK"}:
        raise ValueError("Time-in-force tidak valid.")
    if order_type in {"LIMIT", "STOP_LIMIT"} and (limit_price is None or not math.isfinite(limit_price) or limit_price <= 0):
        raise ValueError("Limit price wajib finite dan positif.")
    if order_type in {"STOP", "STOP_LIMIT"} and (stop_price is None or not math.isfinite(stop_price) or stop_price <= 0):
        raise ValueError("Stop price wajib finite dan positif.")
    return {
        "Order ID": f"ULIL-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}",
        "Created UTC": _now(), "Updated UTC": _now(), "Account ID": str(account_id).strip().upper(), "Symbol": symbol,
        "Side": side, "Order Type": order_type, "Time in Force": tif,
        "Quantity": float(quantity), "Filled Quantity": 0.0,
        "Remaining Quantity": float(quantity), "Reference Price": float(reference_price),
        "Limit Price": limit_price, "Stop Price": stop_price,
        "Average Fill Price": None, "Status": "PAPER NEW",
        "Notional Filled": 0.0, "Execution Mode": "SIMULATED ONLY",
    }


def transition_order(order: dict, action: str, fill_quantity: float = 0.0,
                     fill_price: float | None = None) -> tuple[dict, dict]:
    row = dict(order)
    status = row.get("Status", "PAPER NEW")
    if status in TERMINAL:
        raise ValueError(f"Order sudah terminal: {status}.")
    action = action.upper()
    remaining = float(row.get("Remaining Quantity", row.get("Quantity", 0)))
    filled = float(row.get("Filled Quantity", 0))
    if not math.isfinite(remaining) or not math.isfinite(filled) or remaining < 0 or filled < 0:
        raise ValueError("Order remaining and filled quantities must be finite and non-negative.")
    if action == "CANCEL":
        row["Status"] = "PAPER CANCELLED"
    elif action == "EXPIRE":
        if row.get("Time in Force") != "DAY":
            raise ValueError("Hanya order DAY yang dapat expired pada akhir sesi.")
        row["Status"] = "PAPER EXPIRED"
    elif action == "REJECT":
        row["Status"] = "PAPER REJECTED"
    elif action == "TRIGGER":
        if row.get("Order Type") not in {"STOP", "STOP_LIMIT"}:
            raise ValueError("Hanya STOP atau STOP_LIMIT yang dapat trigger.")
        if status != "PAPER NEW":
            raise ValueError("Order stop hanya dapat trigger dari status NEW.")
        row["Status"] = "PAPER TRIGGERED"
    elif action in {"FILL", "PARTIAL_FILL"}:
        if isinstance(fill_quantity, (bool, np.bool_)) or isinstance(fill_price, (bool, np.bool_)):
            raise ValueError("Fill quantity and price must be numeric, not boolean.")
        try:
            fill_quantity = float(fill_quantity)
            fill_price = float(fill_price) if fill_price is not None else None
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Fill quantity and price must be finite numeric values.") from exc
        if not math.isfinite(fill_quantity) or (fill_price is not None and not math.isfinite(fill_price)):
            raise ValueError("Fill quantity and price must be finite numeric values.")
        if status == "PAPER NEW" and row.get("Order Type") in {"STOP", "STOP_LIMIT"}:
            raise ValueError("Trigger stop order sebelum mengisi.")
        if fill_quantity <= 0 or fill_quantity > remaining:
            raise ValueError("Fill quantity harus lebih dari 0 dan tidak melebihi sisa order.")
        if fill_price is None or fill_price <= 0:
            raise ValueError("Fill price harus positif.")
        tif = row.get("Time in Force", "DAY")
        if tif == "FOK" and action != "FILL":
            raise ValueError("FOK tidak mengizinkan partial fill; gunakan FILL untuk seluruh kuantitas.")
        if action == "FILL" and abs(fill_quantity - remaining) > 1e-9:
            raise ValueError("FILL harus mengisi seluruh remaining quantity; gunakan PARTIAL_FILL.")
        order_type = row.get("Order Type")
        limit_price = row.get("Limit Price")
        if order_type in {"LIMIT", "STOP_LIMIT"} and limit_price is not None:
            limit_price = float(limit_price)
            if row.get("Side") == "BUY" and float(fill_price) > limit_price:
                raise ValueError("BUY limit tidak boleh terisi di atas limit price.")
            if row.get("Side") == "SELL" and float(fill_price) < limit_price:
                raise ValueError("SELL limit tidak boleh terisi di bawah limit price.")
        old_notional = float(row.get("Notional Filled", 0.0))
        fill_notional = float(fill_quantity) * float(fill_price)
        new_filled = filled + float(fill_quantity)
        new_notional = old_notional + fill_notional
        if not all(math.isfinite(value) for value in (old_notional, fill_notional, new_filled, new_notional)) or old_notional < 0:
            raise ValueError("Fill notional and cumulative order accounting must remain finite.")
        row["Filled Quantity"] = new_filled
        row["Remaining Quantity"] = max(0.0, remaining - float(fill_quantity))
        average_fill = new_notional / new_filled
        if not math.isfinite(average_fill):
            raise ValueError("Average fill price must remain finite.")
        row["Notional Filled"] = new_notional
        row["Average Fill Price"] = average_fill
        if row["Remaining Quantity"] <= 1e-9:
            row["Status"] = "PAPER FILLED"
        elif tif == "IOC":
            row["Status"] = "PAPER CANCELLED"
            row["Event Note"] = "IOC_REMAINDER_CANCELLED"
        else:
            row["Status"] = "PAPER PARTIALLY FILLED"
    else:
        raise ValueError("Action tidak dikenal.")
    row["Updated UTC"] = _now()
    event = {
        "Timestamp UTC": _now(), "Order ID": row.get("Order ID"),
        "Action": action, "Previous Status": status, "New Status": row["Status"],
        "Fill Quantity": float(fill_quantity) if action in {"FILL", "PARTIAL_FILL"} else 0.0,
        "Fill Price": float(fill_price) if action in {"FILL", "PARTIAL_FILL"} else None,
        "Remaining Quantity": float(row.get("Remaining Quantity", remaining)),
    }
    return row, event


def amend_order(order: dict, new_quantity: float | None = None,
                new_limit_price: float | None = None,
                new_stop_price: float | None = None) -> tuple[dict, dict]:
    row=dict(order)
    status=row.get("Status","PAPER NEW")
    if status not in ACTIVE:
        raise ValueError("Only active paper orders can be amended.")
    filled=float(row.get("Filled Quantity",0.0))
    old_qty=float(row.get("Quantity",0.0))
    if any(isinstance(value, (bool, np.bool_)) for value in (new_quantity, new_limit_price, new_stop_price) if value is not None):
        raise ValueError("Amended quantities and prices must be numeric, not boolean.")
    qty=old_qty if new_quantity is None else float(new_quantity)
    if not math.isfinite(qty) or not math.isfinite(filled) or not math.isfinite(old_qty):
        raise ValueError("Order quantities must be finite.")
    if qty < filled or qty <= 0:
        raise ValueError("Amended quantity must be positive and cannot be below already filled quantity.")
    order_type=row.get("Order Type")
    limit=row.get("Limit Price") if new_limit_price is None else float(new_limit_price)
    stop=row.get("Stop Price") if new_stop_price is None else float(new_stop_price)
    if order_type in {"LIMIT","STOP_LIMIT"} and (limit is None or not math.isfinite(limit) or limit <= 0):
        raise ValueError("A positive limit price is required for this order type.")
    if order_type in {"STOP","STOP_LIMIT"} and (stop is None or not math.isfinite(stop) or stop <= 0):
        raise ValueError("A positive stop trigger price is required for this order type.")
    if not math.isfinite(qty * float(row.get("Reference Price", 0.0))):
        raise ValueError("Amended order notional must remain finite.")
    row["Quantity"]=qty
    row["Remaining Quantity"]=max(0.0,qty-filled)
    row["Limit Price"]=limit
    row["Stop Price"]=stop
    row["Updated UTC"]=_now()
    event={"Timestamp UTC":_now(),"Order ID":row.get("Order ID"),
           "Action":"AMEND","Previous Status":status,"New Status":status,
           "Previous Quantity":old_qty,"New Quantity":qty,
           "Previous Limit Price":order.get("Limit Price"),"New Limit Price":limit,
           "Previous Stop Price":order.get("Stop Price"),"New Stop Price":stop,
           "Filled Quantity":filled,"Remaining Quantity":row["Remaining Quantity"]}
    return row,event


def audit_order_history(orders: list[dict], events: list[dict]) -> pd.DataFrame:
    """Reconcile persisted order snapshots against their append-only lifecycle events."""
    if not isinstance(orders, list) or not isinstance(events, list):
        raise ValueError("OMS audit inputs must be lists of dictionaries.")
    if any(not isinstance(item, dict) for item in orders + events):
        raise ValueError("OMS audit records must be dictionaries.")
    order_ids = [str(item.get("Order ID", "")).strip() for item in orders]
    duplicate_ids = {value for value in order_ids if value and order_ids.count(value) > 1}
    known_ids = {value for value in order_ids if value}
    rows = []
    for order in orders:
        order_id = str(order.get("Order ID", "")).strip()
        related = [item for item in events if str(item.get("Order ID", "")).strip() == order_id]
        issues = []
        if not order_id:
            issues.append("MISSING_ORDER_ID")
        if order_id in duplicate_ids:
            issues.append("DUPLICATE_ORDER_ID")
        if not related:
            issues.append("MISSING_AUDIT_EVENTS")
        else:
            if str(related[0].get("Action", "")).upper() != "CREATE":
                issues.append("MISSING_CREATE_EVENT")
            for previous, current in zip(related, related[1:]):
                if current.get("Previous Status") != previous.get("New Status"):
                    issues.append("STATUS_CHAIN_BREAK")
                    break
            last = related[-1]
            if last.get("New Status") != order.get("Status"):
                issues.append("SNAPSHOT_STATUS_MISMATCH")
            try:
                event_remaining = float(last.get("Remaining Quantity"))
                snapshot_remaining = float(order.get("Remaining Quantity"))
                if not math.isfinite(event_remaining) or not math.isfinite(snapshot_remaining):
                    raise ValueError
                if not math.isclose(event_remaining, snapshot_remaining, rel_tol=1e-9, abs_tol=1e-8):
                    issues.append("REMAINING_QUANTITY_MISMATCH")
            except (TypeError, ValueError, OverflowError):
                issues.append("INVALID_REMAINING_QUANTITY")
        rows.append({
            "Order ID": order_id,
            "Symbol": order.get("Symbol", ""),
            "Snapshot Status": order.get("Status", ""),
            "Last Event Status": related[-1].get("New Status") if related else None,
            "Event Count": len(related),
            "Integrity": "PASS" if not issues else "CHECK",
            "Issues": "|".join(dict.fromkeys(issues)),
        })
    for event in events:
        event_order_id = str(event.get("Order ID", "")).strip()
        if event_order_id not in known_ids:
            rows.append({
                "Order ID": event_order_id,
                "Symbol": "",
                "Snapshot Status": None,
                "Last Event Status": event.get("New Status"),
                "Event Count": sum(str(item.get("Order ID", "")).strip() == event_order_id for item in events),
                "Integrity": "CHECK",
                "Issues": "ORPHAN_EVENT_WITHOUT_ORDER",
            })
    return pd.DataFrame(rows, columns=[
        "Order ID", "Symbol", "Snapshot Status", "Last Event Status",
        "Event Count", "Integrity", "Issues",
    ])


def order_management_page() -> None:
    if not st.session_state.get("ulil_oms_persistence_loaded"):
        stored_orders, stored_events = load_state()
        st.session_state.setdefault("ulil_oms_orders", stored_orders)
        st.session_state.setdefault("ulil_oms_events", stored_events)
        st.session_state["ulil_oms_persistence_loaded"] = True
    st.title("ORDER MANAGEMENT & TRADE LIFECYCLE")
    st.caption("Order ticket, state transitions, partial-fill accounting, time-in-force and audit trail. All orders are simulated paper records.")
    st.subheader("Create paper order")
    with st.form("ulil_oms_new_order"):
        a, b, c = st.columns(3)
        account_rows = list_accounts()
        account_options = [r["account_id"] for r in account_rows]
        account_id = a.selectbox("Portfolio account", account_options, format_func=lambda x: next((f"{r['account_id']} · {r['account_name']}" for r in account_rows if r["account_id"] == x), x))
        symbol = a.text_input("Symbol", "BBCA.JK")
        side = b.selectbox("Side", ["BUY", "SELL"])
        order_type = c.selectbox("Order type", ["MARKET", "LIMIT", "STOP", "STOP_LIMIT"])
        d, e, f = st.columns(3)
        qty = d.number_input("Quantity", min_value=0.000001, value=100.0)
        ref = e.number_input("Reference price", min_value=0.000001, value=1000.0)
        tif = f.selectbox("Time in force", ["DAY", "GTC", "IOC", "FOK"])
        g, h = st.columns(2)
        limit_price = g.number_input("Limit price (LIMIT / STOP_LIMIT)", min_value=0.0, value=0.0)
        stop_price = h.number_input("Stop trigger price (STOP / STOP_LIMIT)", min_value=0.0, value=0.0)
        submitted = st.form_submit_button("CREATE PAPER ORDER", type="primary")
    if submitted:
        try:
            order = create_order(symbol, side, order_type, float(qty), float(ref),
                                 float(limit_price) if limit_price > 0 else None,
                                 float(stop_price) if stop_price > 0 else None, tif, account_id)
            created_event = {
                "Timestamp UTC": _now(), "Order ID": order["Order ID"], "Action": "CREATE",
                "Previous Status": None, "New Status": order["Status"],
                "Fill Quantity": 0.0, "Fill Price": None,
                "Remaining Quantity": order["Remaining Quantity"]}
            save_order_event(order, created_event)
            st.session_state.setdefault("ulil_oms_orders", []).insert(0, order)
            st.session_state.setdefault("ulil_oms_events", []).append(created_event)
            st.success(f"Created {order['Order ID']} · PAPER ONLY")
        except (ValueError, TypeError) as exc:
            st.error(str(exc))

    if st.session_state.get("ulil_oms_orders"):
        st.subheader("Amend / replace active order")
        current_orders=st.session_state["ulil_oms_orders"]
        amendable=[i for i,o in enumerate(current_orders) if o.get("Status") in ACTIVE]
        if amendable:
            with st.form("ulil_oms_amend_form"):
                idx=st.selectbox("Order to amend",amendable,
                    format_func=lambda i:f"{current_orders[i].get('Order ID')} · {current_orders[i].get('Symbol')}")
                selected_order=current_orders[idx]
                a,b,c=st.columns(3)
                new_qty=a.number_input("New total quantity",min_value=float(selected_order.get("Filled Quantity",0))+0.000001,
                    value=float(selected_order.get("Quantity",1)),key="oms_amend_qty")
                limit_default=float(selected_order.get("Limit Price") or 0)
                stop_default=float(selected_order.get("Stop Price") or 0)
                new_limit=b.number_input("New limit price (0 = unchanged)",min_value=0.0,value=limit_default,key="oms_amend_limit")
                new_stop=c.number_input("New stop price (0 = unchanged)",min_value=0.0,value=stop_default,key="oms_amend_stop")
                amend=st.form_submit_button("AMEND / REPLACE PAPER ORDER")
            if amend:
                try:
                    updated,event=amend_order(selected_order,float(new_qty),
                        float(new_limit) if new_limit>0 else None,
                        float(new_stop) if new_stop>0 else None)
                    save_order_event(updated, event)
                    current_orders[idx]=updated
                    st.session_state["ulil_oms_orders"]=current_orders
                    st.session_state.setdefault("ulil_oms_events",[]).append(event)
                    st.success("Paper order amended and audit event recorded.")
                    st.rerun()
                except (ValueError,TypeError) as exc:
                    st.error(str(exc))
        else:
            st.caption("No active orders are available to amend.")
    # Existing paper-ticket records are visible in the unified order view but not silently rewritten.
    existing = st.session_state.get("ulil_oms_orders", [])
    legacy = st.session_state.get("ulil_paper_blotter", [])
    if not existing and legacy:
        st.info(f"{len(legacy)} legacy paper-ticket record(s) are available in Paper Trading Blotter.")
    if not existing:
        st.info("Belum ada order lifecycle untuk dikelola.")
        return
    st.divider()
    st.subheader("Order control")
    labels = [f"{o.get('Order ID')} · {o.get('Symbol')} · {o.get('Status')}" for o in existing]
    selected = st.selectbox("Select order", range(len(existing)), format_func=lambda i: labels[i])
    order = existing[selected]
    st.json(order)
    st.subheader("OMS to EMS execution planning")
    st.caption("Builds simulated child-order slices from the parent order remaining quantity. This creates a plan only; it does not send orders to any broker.")
    if order.get("Status") in ACTIVE:
        ems_file = st.file_uploader("Upload market bars CSV (Date, Close, Volume; optional Symbol)", type=["csv"], key=f"oms_ems_bars_{order.get('Order ID')}")
        ems_a, ems_b, ems_c = st.columns(3)
        ems_algorithm = ems_a.selectbox("Execution algorithm", ["TWAP", "VWAP", "POV"], key=f"oms_ems_algo_{order.get('Order ID')}")
        ems_participation = ems_b.number_input("POV / participation cap (%)", min_value=0.1, max_value=100.0, value=10.0, step=0.5, key=f"oms_ems_part_{order.get('Order ID')}")
        ems_spread = ems_c.number_input("Half-spread assumption (bps)", min_value=0.0, max_value=500.0, value=2.0, step=0.5, key=f"oms_ems_spread_{order.get('Order ID')}")
        ems_impact = st.number_input("Impact coefficient (bps)", min_value=0.0, max_value=1000.0, value=5.0, step=0.5, key=f"oms_ems_impact_{order.get('Order ID')}")
        st.markdown("**Pre-trade risk gate (optional input; required for an APPROVED result)**")
        ems_holdings_file = st.file_uploader("Upload current holdings CSV (Symbol, Quantity, Market Price)", type=["csv"], key=f"oms_ems_holdings_{order.get('Order ID')}")
        risk_a, risk_b, risk_c = st.columns(3)
        risk_cash = risk_a.number_input("Available cash", min_value=0.0, value=100000000.0, key=f"oms_ems_cash_{order.get('Order ID')}")
        risk_order_limit = risk_b.number_input("Max child notional", min_value=0.0, value=25000000.0, key=f"oms_ems_order_limit_{order.get('Order ID')}")
        risk_gross_limit = risk_c.number_input("Max gross exposure", min_value=0.0, value=500000000.0, key=f"oms_ems_gross_limit_{order.get('Order ID')}")
        risk_d, risk_e = st.columns(2)
        risk_concentration = risk_d.slider("Max symbol concentration (%)", min_value=1, max_value=100, value=25, key=f"oms_ems_concentration_{order.get('Order ID')}")
        risk_adv = risk_e.slider("Max ADV participation (%)", min_value=1, max_value=100, value=10, key=f"oms_ems_adv_{order.get('Order ID')}")
        if ems_file is not None and st.button("BUILD PAPER EXECUTION PLAN", type="primary", key=f"oms_ems_build_{order.get('Order ID')}"):
            try:
                market_bars = pd.read_csv(ems_file)
                schedule, ems_summary = build_ems_plan(order, market_bars, algorithm=ems_algorithm, participation=float(ems_participation) / 100.0, half_spread_bps=float(ems_spread), impact_bps=float(ems_impact))
                if ems_holdings_file is not None:
                    holdings = pd.read_csv(ems_holdings_file)
                    schedule, risk_report = apply_pretrade_gate(
                        schedule, holdings, cash_available=float(risk_cash),
                        max_order_notional=float(risk_order_limit), max_gross_exposure=float(risk_gross_limit),
                        max_symbol_concentration_pct=float(risk_concentration),
                        max_adv_participation_pct=float(risk_adv),
                    )
                    ems_summary["Pre-Trade Risk"] = risk_report
                else:
                    ems_summary["Pre-Trade Risk"] = {"Gate Status": "NOT RUN", "Reason": "Upload holdings to evaluate child orders."}
                plan_records = schedule.to_dict("records")
                plan_key = hashlib.sha256(
                    pd.DataFrame(plan_records).to_json(orient="records", date_format="iso").encode("utf-8")
                ).hexdigest()
                plan_payload = {
                    "parent_order_id": order.get("Order ID"), "plan_key": plan_key,
                    "schedule": plan_records, "summary": ems_summary,
                }
                save_ems_artifact(order.get("Order ID"), "PLAN", plan_key, plan_payload)
                st.session_state["ulil_oms_ems_plan"] = plan_payload
                st.success(f"Created {len(schedule)} simulated child-order slices. Saved to OMS database. Broker routing: DISABLED.")
            except (ValueError, TypeError, KeyError) as exc:
                st.error(f"EMS plan rejected: {exc}")
    else:
        st.caption("EMS planning is available only for active paper parent orders.")
    saved_plan = st.session_state.get("ulil_oms_ems_plan")
    if not saved_plan or saved_plan.get("parent_order_id") != order.get("Order ID"):
        stored_plan = load_latest_ems_artifact(order.get("Order ID"), "PLAN")
        saved_plan = stored_plan.get("payload") if stored_plan else None
        if saved_plan:
            st.session_state["ulil_oms_ems_plan"] = saved_plan
    if saved_plan and saved_plan.get("parent_order_id") == order.get("Order ID"):
        st.markdown("**Latest simulated execution plan**")
        summary = saved_plan.get("summary", {})
        metrics = st.columns(4)
        metrics[0].metric("Requested", f"{summary.get('Requested Qty', 0):,.4g}")
        metrics[1].metric("Planned", f"{summary.get('Filled Qty', 0):,.4g}")
        metrics[2].metric("Unfilled", f"{summary.get('Unfilled Qty', 0):,.4g}")
        metrics[3].metric("Estimated shortfall", f"{summary.get('Implementation Shortfall (bps)', 0):,.2f} bps")
        risk_report = summary.get("Pre-Trade Risk", {"Gate Status": "NOT RUN"})
        gate_status = risk_report.get("Gate Status", "NOT RUN")
        st.metric("Pre-trade risk gate", gate_status)
        if gate_status == "BLOCKED":
            st.error(f"Risk gate rejected {risk_report.get('Rejected', 0)} child orders. Do not treat this plan as approved.")
        elif gate_status == "PASS":
            st.success(f"Risk gate approved {risk_report.get('Approved', 0)} child orders under the uploaded holdings and configured limits.")
        else:
            st.warning("Pre-trade risk was not run. This schedule is not approved.")
        plan_frame = pd.DataFrame(saved_plan.get("schedule", []))
        st.dataframe(plan_frame, use_container_width=True, hide_index=True)
        st.download_button("EXPORT EMS CHILD-ORDER PLAN CSV", plan_frame.to_csv(index=False).encode("utf-8"), f"{order.get('Order ID')}_ems_child_plan.csv", "text/csv")
        st.markdown("**EMS execution report reconciliation**")
        st.caption("Import broker/execution reports to compare actual fills with planned child orders. This does not amend OMS status or post fills to the portfolio ledger.")
        execution_report_file = st.file_uploader(
            "Upload incremental execution fills CSV (Child Order ID, Fill Qty, Fill Price, Execution ID)",
            type=["csv"], key=f"oms_ems_fills_{order.get('Order ID')}",
        )
        if execution_report_file is not None and st.button(
            "RECONCILE CHILD EXECUTIONS", key=f"oms_ems_reconcile_{order.get('Order ID')}"
        ):
            try:
                execution_fills = pd.read_csv(execution_report_file)
                recon, recon_summary = reconcile_ems_fills(plan_frame, execution_fills)
                recon_payload = {
                    "parent_order_id": order.get("Order ID"),
                    "plan_key": saved_plan.get("plan_key"),
                    "rows": recon.to_dict("records"), "summary": recon_summary,
                }
                recon_key = hashlib.sha256(
                    pd.DataFrame(recon.to_dict("records")).to_json(orient="records", date_format="iso").encode("utf-8")
                ).hexdigest()
                save_ems_artifact(order.get("Order ID"), "RECONCILIATION", recon_key, recon_payload)
                st.session_state["ulil_oms_ems_recon"] = recon_payload
            except (ValueError, TypeError, KeyError) as exc:
                st.error(f"Execution reconciliation rejected: {exc}")
        saved_recon = st.session_state.get("ulil_oms_ems_recon")
        if not saved_recon or saved_recon.get("parent_order_id") != order.get("Order ID"):
            stored_recon = load_latest_ems_artifact(order.get("Order ID"), "RECONCILIATION")
            saved_recon = stored_recon.get("payload") if stored_recon else None
            if saved_recon:
                st.session_state["ulil_oms_ems_recon"] = saved_recon
        if (saved_recon and saved_recon.get("parent_order_id") == order.get("Order ID")
                and saved_recon.get("plan_key") == saved_plan.get("plan_key")):
            recon_summary = saved_recon.get("summary", {})
            st.metric("Execution reconciliation", recon_summary.get("Gate Status", "NOT RUN"))
            rc = st.columns(4)
            rc[0].metric("Matched", recon_summary.get("Matched Filled", 0))
            rc[1].metric("Partial", recon_summary.get("Partial", 0))
            rc[2].metric("Overfilled", recon_summary.get("Overfilled", 0))
            rc[3].metric("Unknown child", recon_summary.get("Unknown Child IDs", 0))
            recon_frame = pd.DataFrame(saved_recon.get("rows", []))
            st.dataframe(recon_frame, use_container_width=True, hide_index=True)
            st.download_button(
                "EXPORT CHILD EXECUTION RECON CSV",
                recon_frame.to_csv(index=False).encode("utf-8"),
                f"{order.get('Order ID')}_ems_execution_reconciliation.csv",
                "text/csv",
            )
            try:
                parent_fill = summarize_parent_fill(recon_frame, order)
                risk_status = summary.get("Pre-Trade Risk", {}).get("Gate Status", "NOT RUN")
                if risk_status != "PASS":
                    st.warning("Portfolio posting is disabled because the pre-trade risk gate did not PASS.")
                else:
                    st.markdown("**Controlled paper portfolio posting**")
                    st.caption("Posting requires a new/incremental-only execution report with a unique Execution ID on every fill. Do not upload cumulative broker snapshots here: previously posted executions could be counted again. Re-uploading the exact same report is blocked by its reconciliation fingerprint.")
                    st.write({
                        "Fill Quantity": parent_fill["Fill Quantity"],
                        "Weighted Average Price": parent_fill["Fill Price"],
                        "Remaining After Fill": parent_fill["Remaining After Fill"],
                    })
                    if st.button(
                        "POST RECONCILED FILLS TO PAPER LEDGER",
                        type="primary",
                        key=f"oms_ems_post_{order.get('Order ID')}_{parent_fill['Reconciliation Key']}",
                    ):
                        action_name = "FILL" if parent_fill["Remaining After Fill"] <= 1e-9 else "PARTIAL_FILL"
                        updated_order, fill_event = transition_order(
                            order, action_name, parent_fill["Fill Quantity"], parent_fill["Fill Price"]
                        )
                        fill_event["Source"] = "EMS_EXECUTION_RECONCILIATION"
                        fill_event["EMS Reconciliation Key"] = parent_fill["Reconciliation Key"]
                        fill_event["EMS Execution IDs"] = "|".join(parent_fill["Execution IDs"])
                        fill_event["EMS Child Order IDs"] = ",".join(
                            recon_frame.loc[recon_frame["Actual Filled Qty"].gt(0), "Child Order ID"].astype(str).tolist()
                        )
                        posting = post_fill(
                            order.get("Account ID", "PAPER-DEFAULT"), updated_order, fill_event,
                            idempotency_key=f"EMS:{order.get('Order ID')}:{parent_fill['Reconciliation Key']}",
                            execution_ids=parent_fill["Execution IDs"],
                        )
                        if posting.get("status") == "duplicate":
                            st.warning("This exact EMS reconciliation was already posted. OMS lifecycle was not advanced again.")
                        else:
                            save_order_event(updated_order, fill_event)
                            existing[selected] = updated_order
                            st.session_state["ulil_oms_orders"] = existing
                            st.session_state.setdefault("ulil_oms_events", []).append(fill_event)
                            st.success(f"Paper ledger posting: {posting.get('status')} · OMS: {updated_order['Status']}")
                            st.rerun()
            except (ValueError, TypeError, KeyError) as exc:
                st.warning(f"Paper ledger posting is unavailable: {exc}")
    status = order.get("Status")
    if status not in TERMINAL:
        action_options = ["CANCEL", "REJECT"]
        if order.get("Order Type") in {"STOP", "STOP_LIMIT"} and status == "PAPER NEW":
            action_options.append("TRIGGER")
        action_options.extend(["PARTIAL_FILL", "FILL"])
        action = st.selectbox("Lifecycle action", action_options)
        x, y = st.columns(2)
        fill_qty = x.number_input("Fill quantity", min_value=0.0,
                                  max_value=float(order.get("Remaining Quantity", 0)),
                                  value=float(order.get("Remaining Quantity", 0)), key="oms_fill_qty")
        fill_price = y.number_input("Fill price", min_value=0.0,
                                     value=float(order.get("Reference Price", 1)), key="oms_fill_price")
        if st.button("APPLY ORDER ACTION", type="primary"):
            try:
                updated, event = transition_order(order, action, float(fill_qty), float(fill_price))
                if event.get("Action") in {"FILL", "PARTIAL_FILL"}:
                    post_fill(order.get("Account ID", "PAPER-DEFAULT"), updated, event)
                save_order_event(updated, event)
                existing[selected] = updated
                st.session_state["ulil_oms_orders"] = existing
                st.session_state.setdefault("ulil_oms_events", []).append(event)
                st.success(f"{updated['Order ID']} → {updated['Status']}")
                st.rerun()
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
    st.divider()
    st.subheader("Order blotter")
    frame = pd.DataFrame(st.session_state.get("ulil_oms_orders", []))
    st.dataframe(frame, use_container_width=True, hide_index=True)

    st.subheader("Broker acknowledgement import · read-only")
    st.caption("Import broker ACK/NACK status reports and validate them against the OMS blotter. This does not route orders or change OMS status.")
    ack_file = st.file_uploader(
        "Upload current broker acknowledgement CSV (Client Order ID, Broker Order ID, Status)",
        type=["csv"], key="oms_broker_ack_file",
    )
    previous_ack_file = st.file_uploader(
        "Optional: upload previous validation snapshot CSV to check status progression",
        type=["csv"], key="oms_broker_ack_previous_file",
    )
    if ack_file is not None and st.button("VALIDATE BROKER ACKNOWLEDGEMENTS", key="oms_broker_ack_validate"):
        try:
            previous_ack = pd.read_csv(previous_ack_file) if previous_ack_file is not None else None
            ack_frame, ack_summary = normalize_broker_acknowledgements(
                pd.read_csv(ack_file), frame, previous_acknowledgements=previous_ack
            )
            st.session_state["ulil_broker_ack_report"] = {
                "rows": ack_frame.to_dict("records"), "summary": ack_summary,
            }
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Broker acknowledgement validation rejected: {exc}")
    ack_saved = st.session_state.get("ulil_broker_ack_report")
    if ack_saved:
        ack_summary = ack_saved.get("summary", {})
        st.metric("Validated broker acknowledgements", ack_summary.get("Validated", 0))
        st.dataframe(pd.DataFrame(ack_saved.get("rows", [])), use_container_width=True, hide_index=True)
        st.download_button(
            "EXPORT BROKER ACK VALIDATION CSV",
            pd.DataFrame(ack_saved.get("rows", [])).to_csv(index=False).encode("utf-8"),
            "ulil_broker_ack_validation.csv", "text/csv",
        )
    events = pd.DataFrame(st.session_state.get("ulil_oms_events", []))
    st.subheader("Persistent order event audit ledger")
    if not events.empty:
        st.dataframe(events, use_container_width=True, hide_index=True)
        st.download_button("EXPORT ORDER AUDIT CSV", events.to_csv(index=False).encode(), "ulil_order_audit.csv", "text/csv")
    st.subheader("OMS lifecycle integrity reconciliation")
    try:
        integrity = audit_order_history(
            st.session_state.get("ulil_oms_orders", []),
            st.session_state.get("ulil_oms_events", []),
        )
        if not integrity.empty:
            passed = int(integrity["Integrity"].eq("PASS").sum())
            flagged = int(integrity["Integrity"].eq("CHECK").sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Orders audited", len(integrity))
            m2.metric("Integrity PASS", passed)
            m3.metric("Needs review", flagged)
            st.dataframe(integrity, use_container_width=True, hide_index=True)
            st.download_button(
                "EXPORT OMS INTEGRITY REPORT",
                integrity.to_csv(index=False).encode(),
                "ulil_oms_integrity_report.csv",
                "text/csv",
            )
        else:
            st.caption("No OMS order records are available for integrity reconciliation.")
    except (TypeError, ValueError) as exc:
        st.error(f"OMS integrity audit could not run: {exc}")
    st.download_button("EXPORT ORDER BLOTTER CSV", frame.to_csv(index=False).encode(), "ulil_order_management.csv", "text/csv")
    st.caption(f"OMS database: {database_path()} · SQLite persistence with append-only event records. On Streamlit Cloud, durable storage requires a persistent mounted volume and ULIL_OMS_DB path.")
    st.caption("Paper lifecycle only: fills are manually simulated at entered prices and posted to the selected paper account. No exchange acknowledgement, broker routing, queue position or real-money execution.")
