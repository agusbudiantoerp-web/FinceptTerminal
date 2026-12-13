from __future__ import annotations

import math
import streamlit as st

try:
    from .portfolio_ledger import _db, _now, initialize_ledger, account_snapshot, list_accounts
except ImportError:
    from portfolio_ledger import _db, _now, initialize_ledger, account_snapshot, list_accounts

def apply_share_ratio(account_id: str, symbol: str, reference_key: str,
                      action_type: str, new_shares_per_old_share: float,
                      path=None) -> dict:
    """Apply a split/bonus ratio to a current paper position, with immutable audit and idempotency."""
    account_id=str(account_id or "").strip().upper()
    symbol=str(symbol or "").strip().upper()
    reference_key=str(reference_key or "").strip()
    action_type=str(action_type or "").strip().upper()
    ratio=float(new_shares_per_old_share)
    if not account_id or not symbol or not reference_key:
        raise ValueError("Account, symbol, dan reference wajib diisi.")
    if len(reference_key)>160:
        raise ValueError("Reference terlalu panjang.")
    if action_type not in {"STOCK_SPLIT","BONUS_ISSUE"}:
        raise ValueError("Action type tidak didukung.")
    if not math.isfinite(ratio) or ratio<=0 or ratio==1:
        raise ValueError("Rasio saham harus positif, finite, dan bukan 1.")
    initialize_ledger(path)
    fill_key=f"CA:{action_type}:{reference_key}"
    with _db(path) as conn:
        account=conn.execute("SELECT * FROM portfolio_accounts WHERE account_id=?",(account_id,)).fetchone()
        if not account:
            raise ValueError(f"Akun {account_id} tidak ditemukan.")
        existing=conn.execute("SELECT * FROM portfolio_transactions WHERE fill_key=?",(fill_key,)).fetchone()
        if existing:
            payload=__import__("json").loads(existing["payload_json"])
            if payload.get("account_id")!=account_id or payload.get("symbol")!=symbol or abs(float(payload.get("ratio",0))-ratio)>1e-12:
                raise ValueError("Reference corporate action sudah digunakan untuk event berbeda.")
            return {"status":"duplicate","fill_key":fill_key}
        pos=conn.execute("SELECT * FROM portfolio_positions WHERE account_id=? AND symbol=?",(account_id,symbol)).fetchone()
        if not pos or float(pos["quantity"])<=0:
            raise ValueError(f"Tidak ada posisi terbuka {symbol} pada akun {account_id}.")
        old_qty=float(pos["quantity"]); old_cost=float(pos["average_cost"])
        new_qty=round(old_qty*ratio, 10)
        new_cost=round(old_cost/ratio, 10)
        delta=new_qty-old_qty
        if not math.isfinite(new_qty) or not math.isfinite(new_cost) or new_qty<=0:
            raise ValueError("Hasil penyesuaian posisi tidak valid.")
        conn.execute("UPDATE portfolio_positions SET quantity=?,average_cost=?,updated_utc=? WHERE account_id=? AND symbol=?",
                     (new_qty,new_cost,_now(),account_id,symbol))
        payload={"type":action_type,"reference_key":reference_key,"account_id":account_id,
                 "symbol":symbol,"ratio":ratio,"old_quantity":old_qty,"new_quantity":new_qty,
                 "old_average_cost":old_cost,"new_average_cost":new_cost}
        conn.execute("""INSERT INTO portfolio_transactions
            (fill_key,account_id,order_id,timestamp_utc,symbol,side,quantity,price,fees,cash_delta,realized_pnl,payload_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (fill_key,account_id,reference_key,_now(),symbol,action_type,delta,0.0,0.0,0.0,0.0,
             __import__("json").dumps(payload,allow_nan=False)))
    return {"status":"posted","fill_key":fill_key,"old_quantity":old_qty,
            "new_quantity":new_qty,"old_average_cost":old_cost,"new_average_cost":new_cost}

def corporate_action_processor_page() -> None:
    st.title("CORPORATE ACTION PROCESSOR")
    st.caption("Controlled share-ratio adjustments for current paper positions. Every event is audited and idempotent.")
    accounts=list_accounts()
    if not accounts:
        st.warning("Buat portfolio account terlebih dahulu.")
        return
    labels={a["account_id"]:f'{a["account_id"]} · {a["account_name"]} · {a["currency"]}' for a in accounts}
    account_id=st.selectbox("Portfolio account",list(labels),format_func=lambda x:labels[x],key="ca_processor_account")
    snap=account_snapshot(account_id)
    positions=snap["positions"]
    if not positions:
        st.info("Akun ini belum memiliki posisi terbuka.")
        return
    symbols=[p["symbol"] for p in positions]
    selected=st.selectbox("Instrument",symbols,key="ca_processor_symbol")
    position=next(p for p in positions if p["symbol"]==selected)
    a,b=st.columns(2); a.metric("Current quantity",f'{position["quantity"]:,.6f}'); b.metric("Average cost",f'{position["average_cost"]:,.6f}')
    with st.form("ulil_corporate_action_apply"):
        action=st.selectbox("Corporate action",["STOCK_SPLIT","BONUS_ISSUE"])
        ratio=st.number_input("New shares per old share",min_value=0.000001,value=2.0,step=0.1,format="%.6f")
        reference=st.text_input("Unique event reference",placeholder="BBCA-SPLIT-2026-01")
        st.caption("Contoh rasio 2.0: setiap 1 saham lama menjadi 2 saham baru. Rasio 1.1: bonus 10%.")
        confirmed=st.checkbox("Saya sudah memverifikasi rasio dan event pada sumber resmi.")
        submitted=st.form_submit_button("APPLY CORPORATE ACTION")
    if submitted:
        if not confirmed:
            st.error("Konfirmasi verifikasi event wajib dilakukan.")
        else:
            try:
                result=apply_share_ratio(account_id,selected,reference,action,ratio)
                if result["status"]=="duplicate":
                    st.info("Event ini sudah pernah diproses; posisi tidak diubah kembali.")
                else:
                    st.success(f'Posisi diperbarui: {result["old_quantity"]:,.6f} → {result["new_quantity"]:,.6f}; average cost {result["old_average_cost"]:,.6f} → {result["new_average_cost"]:,.6f}.')
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.subheader("Corporate action audit")
    tx=[x for x in snap["transactions"] if x["side"] in {"STOCK_SPLIT","BONUS_ISSUE"}]
    if tx: st.dataframe(tx,use_container_width=True,hide_index=True)
    else: st.info("Belum ada share-ratio corporate action untuk akun ini.")
    st.caption("Scope: current position only. No historical record-date entitlement, rights subscription, merger/spin-off conversion, tax, fractional-share cash-in-lieu or external custodian confirmation.")
