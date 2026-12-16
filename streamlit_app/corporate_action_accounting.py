from __future__ import annotations

from datetime import date
import math
import numpy as np
import pandas as pd
import streamlit as st

HOLDING_COLUMNS=["Symbol","Quantity","Total Cost Base","Currency"]
EVENT_COLUMNS=["Event ID","Effective Date","Action Type","Old Symbol","New Symbol","Ratio","Subscription Quantity","Subscription Price","Basis Allocation %","Cash-in-Lieu Price","FX to Base"]

def _finite(value, label, minimum=None, allow_zero=True):
    try: number=float(value)
    except (TypeError,ValueError): raise ValueError(f"{label} must be numeric.")
    if not math.isfinite(number): raise ValueError(f"{label} must be finite.")
    if minimum is not None and (number<minimum if allow_zero else number<=minimum):
        op="at least" if allow_zero else "greater than"
        raise ValueError(f"{label} must be {op} {minimum}.")
    return number

def validate_holdings(frame):
    missing=[c for c in HOLDING_COLUMNS if c not in frame.columns]
    if missing: raise ValueError("Missing holding columns: "+", ".join(missing))
    x=frame[HOLDING_COLUMNS].copy()
    if x.empty: raise ValueError("At least one opening holding is required.")
    for c in ["Symbol","Currency"]:
        x[c]=x[c].fillna("").astype(str).str.strip().str.upper()
    for c in ["Quantity","Total Cost Base"]:
        x[c]=pd.to_numeric(x[c],errors="coerce")
        if x[c].isna().any() or not np.isfinite(x[c].to_numpy(dtype=float)).all(): raise ValueError(f"{c} must contain finite numbers.")
    if x["Symbol"].eq("").any() or x["Currency"].eq("").any(): raise ValueError("Holding symbol and currency are required.")
    if x["Symbol"].duplicated().any(): raise ValueError("Opening holdings must contain one row per symbol.")
    if (x["Quantity"]<=0).any() or (x["Total Cost Base"]<0).any(): raise ValueError("Holding quantity must be positive and cost base cannot be negative.")
    return x.reset_index(drop=True)

def validate_events(frame):
    missing=[c for c in EVENT_COLUMNS if c not in frame.columns]
    if missing: raise ValueError("Missing corporate-action columns: "+", ".join(missing))
    x=frame[EVENT_COLUMNS].copy()
    for c in ["Event ID","Action Type","Old Symbol","New Symbol","Currency"]:
        if c in x.columns: pass
    for c in ["Event ID","Action Type","Old Symbol","New Symbol"]:
        x[c]=x[c].fillna("").astype(str).str.strip().str.upper()
    x["Effective Date"]=pd.to_datetime(x["Effective Date"],errors="coerce").dt.date
    if x.empty: raise ValueError("At least one corporate action event is required.")
    if x["Event ID"].eq("").any() or x["Event ID"].duplicated().any(): raise ValueError("Event IDs must be unique and non-empty.")
    if x["Old Symbol"].eq("").any(): raise ValueError("Old Symbol is required.")
    if x["Effective Date"].isna().any(): raise ValueError("Effective Date must be valid.")
    allowed={"STOCK_SPLIT","BONUS_ISSUE","RIGHTS_ISSUE","MERGER","SPIN_OFF"}
    if not x["Action Type"].isin(allowed).all(): raise ValueError("Unsupported corporate action type.")
    for c in ["Ratio","Subscription Quantity","Subscription Price","Basis Allocation %","Cash-in-Lieu Price","FX to Base"]:
        x[c]=pd.to_numeric(x[c],errors="coerce")
        if x[c].isna().any() or not np.isfinite(x[c].to_numpy(dtype=float)).all(): raise ValueError(f"{c} must contain finite numbers; use 0 when not applicable.")
    if (x["Ratio"]<=0).any() or (x["FX to Base"]<=0).any(): raise ValueError("Ratio and FX to Base must be positive.")
    if (x["Subscription Quantity"]<0).any() or (x["Subscription Price"]<0).any() or (x["Cash-in-Lieu Price"]<0).any(): raise ValueError("Subscription and cash-in-lieu values cannot be negative.")
    if ((x["Basis Allocation %"]<0)|(x["Basis Allocation %"]>100)).any(): raise ValueError("Basis Allocation % must be between 0 and 100.")
    if (x.loc[x["Action Type"]=="RIGHTS_ISSUE","Subscription Price"]<=0).any(): raise ValueError("Rights issue requires a positive subscription price.")
    if (x.loc[x["Action Type"].isin(["MERGER","SPIN_OFF"]),"New Symbol"].eq("")).any(): raise ValueError("Merger and spin-off require New Symbol.")
    if (x.loc[x["Action Type"]=="SPIN_OFF","Basis Allocation %"]<=0).any(): raise ValueError("Spin-off requires a positive basis allocation percentage.")
    return x.sort_values(["Effective Date","Event ID"],kind="stable").reset_index(drop=True)

def process_corporate_actions(holdings, events, as_of=None, fractional_precision=0):
    as_of=pd.Timestamp(as_of or date.today()).date()
    h=validate_holdings(holdings)
    e=validate_events(events)
    if not isinstance(fractional_precision,int) or fractional_precision<0 or fractional_precision>10: raise ValueError("Fractional precision must be an integer from 0 to 10.")
    positions={r["Symbol"]:{"Symbol":r["Symbol"],"Quantity":float(r["Quantity"]),"Total Cost Base":float(r["Total Cost Base"]),"Currency":r["Currency"]} for _,r in h.iterrows()}
    audit=[]; journals=[]; seen=set()
    for _,ev in e.iterrows():
        if ev["Effective Date"]>as_of: continue
        event_id=ev["Event ID"]
        if event_id in seen: raise ValueError(f"Duplicate event application: {event_id}.")
        seen.add(event_id)
        old=ev["Old Symbol"]; typ=ev["Action Type"]; new=ev["New Symbol"]
        if old not in positions or positions[old]["Quantity"]<=0: raise ValueError(f"{event_id}: no available position for {old}.")
        p=positions[old]; old_qty=p["Quantity"]; old_cost=p["Total Cost Base"]; currency=p["Currency"]
        ratio=float(ev["Ratio"]); fx=float(ev["FX to Base"]); new_qty=old_qty; cash=0.0; realized=0.0; note=""
        if typ in {"STOCK_SPLIT","BONUS_ISSUE"}:
            raw=old_qty*ratio; whole=math.floor(raw*(10**fractional_precision)+1e-10)/(10**fractional_precision)
            fractional=max(0.0,raw-whole)
            if fractional>10**(-fractional_precision) and float(ev["Cash-in-Lieu Price"])<=0:
                raise ValueError(f"{event_id}: fractional entitlement requires a positive Cash-in-Lieu Price.")
            fractional_cost=old_cost*(fractional/raw) if raw>0 else 0.0
            cash=fractional*float(ev["Cash-in-Lieu Price"])*fx
            realized=cash-fractional_cost
            p["Quantity"]=whole
            p["Total Cost Base"]=old_cost-fractional_cost
            new_qty=whole
            note="Share ratio applied; fractional entitlement settled as cash-in-lieu." if fractional>0 else "Share ratio applied; aggregate cost basis preserved."
            if fractional>0:
                journals.append({"Event ID":event_id,"Effective Date":ev["Effective Date"],"Account":"Cash / Receivable","Debit Base":cash,"Credit Base":0.0,"Currency":currency})
                journals.append({"Event ID":event_id,"Effective Date":ev["Effective Date"],"Account":"Investment Cost","Debit Base":0.0,"Credit Base":fractional_cost,"Currency":currency})
                if realized>0:
                    journals.append({"Event ID":event_id,"Effective Date":ev["Effective Date"],"Account":"Realized Gain","Debit Base":0.0,"Credit Base":realized,"Currency":currency})
                elif realized<0:
                    journals.append({"Event ID":event_id,"Effective Date":ev["Effective Date"],"Account":"Realized Loss","Debit Base":-realized,"Credit Base":0.0,"Currency":currency})
        elif typ=="RIGHTS_ISSUE":
            entitlement=old_qty*ratio; subscribe=float(ev["Subscription Quantity"])
            if subscribe>entitlement+1e-9: raise ValueError(f"{event_id}: subscription quantity exceeds rights entitlement ({entitlement:.8f}).")
            added_cost=subscribe*float(ev["Subscription Price"])*fx
            p["Quantity"]=old_qty+subscribe; p["Total Cost Base"]=old_cost+added_cost
            cash=-added_cost; new_qty=p["Quantity"]
            note=f"Entitlement {entitlement:.8f}; subscribed {subscribe:.8f}; unsubscribed rights are not assumed sold or lapsed."
            if added_cost>0:
                journals.extend([
                    {"Event ID":event_id,"Effective Date":ev["Effective Date"],"Account":"Investment Cost","Debit Base":added_cost,"Credit Base":0.0,"Currency":currency},
                    {"Event ID":event_id,"Effective Date":ev["Effective Date"],"Account":"Cash / Payable","Debit Base":0.0,"Credit Base":added_cost,"Currency":currency},
                ])
        elif typ=="MERGER":
            if new==old: raise ValueError(f"{event_id}: merger target must differ from source symbol.")
            target=positions.get(new)
            if target and target["Currency"]!=currency: raise ValueError(f"{event_id}: merger target currency mismatch.")
            converted=old_qty*ratio
            if target:
                target["Quantity"]+=converted; target["Total Cost Base"]+=old_cost
            else:
                positions[new]={"Symbol":new,"Quantity":converted,"Total Cost Base":old_cost,"Currency":currency}
            del positions[old]; new_qty=converted
            note="Old position exchanged; aggregate cost basis transferred to successor security. Cash consideration is not modeled."
        elif typ=="SPIN_OFF":
            if new==old: raise ValueError(f"{event_id}: spin-off child must differ from parent symbol.")
            target=positions.get(new)
            if target and target["Currency"]!=currency: raise ValueError(f"{event_id}: spin-off child currency mismatch.")
            child_qty=old_qty*ratio; allocated=old_cost*float(ev["Basis Allocation %"])/100.0
            p["Total Cost Base"]=old_cost-allocated
            if target:
                target["Quantity"]+=child_qty; target["Total Cost Base"]+=allocated
            else:
                positions[new]={"Symbol":new,"Quantity":child_qty,"Total Cost Base":allocated,"Currency":currency}
            new_qty=p["Quantity"]
            note=f"Child {new} created; {float(ev['Basis Allocation %']):.4f}% of parent basis allocated. Total basis preserved."
        audit.append({"Event ID":event_id,"Effective Date":ev["Effective Date"],"Action Type":typ,"Old Symbol":old,"New Symbol":new,"Old Quantity":old_qty,"Resulting Old Quantity":positions.get(old,{}).get("Quantity",0.0),"Resulting New Quantity":positions.get(new,{}).get("Quantity",0.0) if new else new_qty,"Cash Flow Base":cash,"Realized P&L Base":realized,"Control Note":note})
    pos=pd.DataFrame([v for v in positions.values() if v["Quantity"]>1e-12],columns=HOLDING_COLUMNS)
    journal=pd.DataFrame(journals,columns=["Event ID","Effective Date","Account","Debit Base","Credit Base","Currency"])
    if not journal.empty:
        totals=journal.groupby("Event ID")[["Debit Base","Credit Base"]].sum()
        if not np.allclose(totals["Debit Base"],totals["Credit Base"],atol=0.01,rtol=0): raise ValueError("Generated corporate-action journals are not balanced.")
    return {"positions":pos.sort_values("Symbol").reset_index(drop=True),"audit":pd.DataFrame(audit),"journals":journal,"cash_flow_base":round(float(sum(r["Cash Flow Base"] for r in audit)), 2),"realized_pnl_base":float(sum(r["Realized P&L Base"] for r in audit)),"total_cost_base":float(pos["Total Cost Base"].sum()) if not pos.empty else 0.0}

def corporate_action_accounting_page():
    st.title("INSTITUTIONAL CORPORATE ACTION ACCOUNTING & RECONCILIATION")
    st.caption("Rights entitlement and subscription · splits/bonus · merger conversion · spin-off basis allocation · fractional cash-in-lieu · position/NAV bridge.")
    st.warning("Gunakan holdings pada tanggal sebelum event dan event terms yang diverifikasi dari issuer/bursa/custodian. Mesin ini tidak mengambil keputusan entitlement atau mengeksekusi instruksi corporate action.")
    st.download_button("Holdings CSV template",pd.DataFrame(columns=HOLDING_COLUMNS).to_csv(index=False),"corporate_action_holdings_template.csv","text/csv")
    st.download_button("Corporate action CSV template",pd.DataFrame(columns=EVENT_COLUMNS).to_csv(index=False),"corporate_action_events_template.csv","text/csv")
    hf=st.file_uploader("Upload opening holdings CSV",type=["csv"],key="ca_accounting_holdings")
    ef=st.file_uploader("Upload corporate action event register CSV",type=["csv"],key="ca_accounting_events")
    as_of=st.date_input("Reconciliation as-of date",value=date.today(),key="ca_accounting_asof")
    if hf is None or ef is None:
        st.info("Upload kedua file untuk menjalankan entitlement, position roll-forward, dan audit.")
        return
    try: result=process_corporate_actions(pd.read_csv(hf),pd.read_csv(ef),as_of)
    except (ValueError,KeyError,pd.errors.ParserError) as exc:
        st.error(str(exc)); return
    a,b,c=st.columns(3)
    a.metric("Closing positions",len(result["positions"])); b.metric("Net cash flow (base)",f'{result["cash_flow_base"]:,.2f}'); c.metric("Realized P&L (base)",f'{result["realized_pnl_base"]:,.2f}')
    st.subheader("Post-event positions"); st.dataframe(result["positions"],use_container_width=True,hide_index=True)
    st.subheader("Entitlement & event audit"); st.dataframe(result["audit"],use_container_width=True,hide_index=True)
    st.subheader("Balanced journal preview"); st.dataframe(result["journals"],use_container_width=True,hide_index=True)
    st.download_button("Export post-event positions",result["positions"].to_csv(index=False),"corporate_action_positions.csv","text/csv")
    st.download_button("Export event audit",result["audit"].to_csv(index=False),"corporate_action_audit.csv","text/csv")
    st.download_button("Export journal preview",result["journals"].to_csv(index=False),"corporate_action_journals.csv","text/csv")
    st.caption(f'Position cost basis after events: {result["total_cost_base"]:,.2f} base. Cash flow and realized P&L use supplied FX to base. Rights not subscribed are not classified as sold/lapsed; merger cash consideration, tax, market-price NAV revaluation and custodian confirmation remain outside this calculation.')
