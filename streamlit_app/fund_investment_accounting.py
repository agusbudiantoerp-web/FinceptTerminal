from __future__ import annotations

from collections import defaultdict, deque
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

TRADE_COLUMNS=["Trade ID","Trade Date","Symbol","Side","Quantity","Price","Fees","Currency","FX to Base"]
MARK_COLUMNS=["Symbol","Mark Price","Currency","FX to Base","Valuation Date"]

def _numeric(frame, cols):
    for c in cols:
        frame[c]=pd.to_numeric(frame[c],errors="coerce")
        if frame[c].isna().any() or not np.isfinite(frame[c].to_numpy(dtype=float)).all():
            raise ValueError(f"{c} must contain finite numeric values.")
    return frame

def validate_trades(frame):
    missing=[c for c in TRADE_COLUMNS if c not in frame.columns]
    if missing: raise ValueError("Missing trade columns: "+", ".join(missing))
    x=frame[TRADE_COLUMNS].copy()
    for c in ["Trade ID","Symbol","Side","Currency"]:
        x[c]=x[c].fillna("").astype(str).str.strip().str.upper()
    x["Trade Date"]=pd.to_datetime(x["Trade Date"],errors="coerce").dt.date
    _numeric(x,["Quantity","Price","Fees","FX to Base"])
    if x.empty: raise ValueError("At least one trade is required.")
    if x["Trade ID"].eq("").any() or x["Trade ID"].duplicated().any(): raise ValueError("Trade IDs must be unique and non-empty.")
    if x["Symbol"].eq("").any() or x["Currency"].eq("").any(): raise ValueError("Symbol and currency are required.")
    if not x["Side"].isin(["BUY","SELL"]).all(): raise ValueError("Side must be BUY or SELL.")
    if x["Trade Date"].isna().any(): raise ValueError("Trade dates must be valid.")
    if (x[["Quantity","Price","FX to Base"]]<=0).any().any() or (x["Fees"]<0).any(): raise ValueError("Quantity, price and FX must be positive; fees cannot be negative.")
    return x.sort_values(["Trade Date","Trade ID"],kind="stable").reset_index(drop=True)

def validate_marks(frame, as_of):
    missing=[c for c in MARK_COLUMNS if c not in frame.columns]
    if missing: raise ValueError("Missing mark columns: "+", ".join(missing))
    x=frame[MARK_COLUMNS].copy()
    for c in ["Symbol","Currency"]: x[c]=x[c].fillna("").astype(str).str.strip().str.upper()
    x["Valuation Date"]=pd.to_datetime(x["Valuation Date"],errors="coerce").dt.date
    _numeric(x,["Mark Price","FX to Base"])
    if x["Symbol"].eq("").any() or x["Currency"].eq("").any() or x["Symbol"].duplicated().any(): raise ValueError("Marks require unique symbols and currencies.")
    if (x[["Mark Price","FX to Base"]]<=0).any().any(): raise ValueError("Mark price and FX must be positive.")
    if x["Valuation Date"].isna().any() or (x["Valuation Date"]>as_of).any(): raise ValueError("Mark dates must be valid and cannot be after valuation date.")
    return x

def build_investment_accounting(trades, marks, base_currency, opening_cash, other_receivables=0.0, other_liabilities=0.0, gl_net_assets=None, as_of=None, max_mark_age=3):
    as_of=as_of or date.today()
    t=validate_trades(trades)
    m=validate_marks(marks,as_of)
    for name,value in [("opening_cash",opening_cash),("other_receivables",other_receivables),("other_liabilities",other_liabilities)]:
        if not np.isfinite(float(value)): raise ValueError(f"{name} must be finite.")
    if not str(base_currency).strip(): raise ValueError("Base currency is required.")
    if opening_cash<0 or other_receivables<0 or other_liabilities<0: raise ValueError("Opening cash, receivables and liabilities cannot be negative.")
    if gl_net_assets is not None and not np.isfinite(float(gl_net_assets)): raise ValueError("GL net assets control must be finite.")
    if max_mark_age<0: raise ValueError("Maximum mark age cannot be negative.")
    mark_map=m.set_index("Symbol").to_dict("index")
    lots=defaultdict(deque); cash=float(opening_cash); realized=0.0; realized_rows=[]
    for _,r in t.iterrows():
        if r["Trade Date"]>as_of: continue
        symbol=r["Symbol"]; side=r["Side"]; qty=float(r["Quantity"])
        gross=qty*float(r["Price"])*float(r["FX to Base"]); fee=float(r["Fees"])*float(r["FX to Base"])
        if side=="BUY":
            cash-=gross+fee
            lots[symbol].append({"qty":qty,"unit_cost":(gross+fee)/qty,"currency":r["Currency"]})
        else:
            available=sum(z["qty"] for z in lots[symbol])
            if qty>available+1e-9: raise ValueError(f"SELL {r['Trade ID']} exceeds available FIFO quantity for {symbol}.")
            remaining=qty; cost=0.0
            while remaining>1e-9:
                lot=lots[symbol][0]; take=min(remaining,lot["qty"])
                cost+=take*lot["unit_cost"]; lot["qty"]-=take; remaining-=take
                if lot["qty"]<=1e-9: lots[symbol].popleft()
            proceeds=gross-fee; pnl=proceeds-cost; realized+=pnl; cash+=proceeds
            realized_rows.append({"Trade ID":r["Trade ID"],"Trade Date":r["Trade Date"],"Symbol":symbol,"Quantity":qty,"Proceeds Base":proceeds,"FIFO Cost Base":cost,"Realized P&L Base":pnl})
    rows=[]; missing=[]
    for symbol,queue in lots.items():
        qty=sum(z["qty"] for z in queue)
        if qty<=1e-9: continue
        if symbol not in mark_map: missing.append(symbol); continue
        mark=mark_map[symbol]; age=(as_of-mark["Valuation Date"]).days
        lot_currencies={z["currency"] for z in queue}
        if len(lot_currencies)!=1 or mark["Currency"] not in lot_currencies: raise ValueError(f"Currency mismatch between open lots and mark for {symbol}.")
        cost=sum(z["qty"]*z["unit_cost"] for z in queue)
        market=qty*float(mark["Mark Price"])*float(mark["FX to Base"])
        rows.append({"Symbol":symbol,"Quantity":qty,"FIFO Cost Base":cost,"Mark Price":float(mark["Mark Price"]),"Currency":mark["Currency"],"FX to Base":float(mark["FX to Base"]),"Valuation Date":mark["Valuation Date"],"Mark Age (Days)":age,"Market Value Base":market,"Unrealized P&L Base":market-cost,"Mark Status":"STALE" if age>max_mark_age else "CURRENT"})
    if missing: raise ValueError("Missing marks for open positions: "+", ".join(sorted(missing)))
    pos=pd.DataFrame(rows,columns=["Symbol","Quantity","FIFO Cost Base","Mark Price","Currency","FX to Base","Valuation Date","Mark Age (Days)","Market Value Base","Unrealized P&L Base","Mark Status"])
    market_value=float(pos["Market Value Base"].sum()) if not pos.empty else 0.0
    unrealized=float(pos["Unrealized P&L Base"].sum()) if not pos.empty else 0.0
    nav=cash+market_value+float(other_receivables)-float(other_liabilities)
    gl_diff=None if gl_net_assets is None else nav-float(gl_net_assets)
    return {"base_currency":base_currency.upper(),"as_of":as_of.isoformat(),"cash":cash,"market_value":market_value,"receivables":float(other_receivables),"liabilities":float(other_liabilities),"nav":nav,"realized_pnl":realized,"unrealized_pnl":unrealized,"stale_marks":int((pos["Mark Status"]=="STALE").sum()) if not pos.empty else 0,"gl_net_assets":gl_net_assets,"gl_difference":gl_diff,"positions":pos,"realized_trades":pd.DataFrame(realized_rows)}

def investment_accounting_page():
    st.title("FUND INVESTMENT ACCOUNTING & NAV BRIDGE")
    st.caption("Trade-date accounting · FIFO cost lots · realized/unrealized investment P&L · multi-currency valuation · GL net-asset reconciliation")
    st.warning("Upload verified trade and closing-mark files. This is a calculation and journal-control workspace; it does not post to a broker, custodian or GL.")
    base=st.text_input("Fund base currency",value="USD",max_chars=3).strip().upper()
    as_of=st.date_input("NAV valuation date",value=date.today(),key="fia_asof")
    c1,c2,c3=st.columns(3)
    opening=c1.number_input("Opening cash (base)",min_value=0.0,value=100000.0)
    receivables=c2.number_input("Other receivables (base)",min_value=0.0,value=0.0)
    liabilities=c3.number_input("Other liabilities (base)",min_value=0.0,value=0.0)
    gl=st.number_input("GL net assets control (optional; 0 disables)",value=0.0)
    age=st.number_input("Maximum mark age (days)",min_value=0,max_value=365,value=3)
    st.download_button("Trade CSV template",pd.DataFrame(columns=TRADE_COLUMNS).to_csv(index=False),"fund_investment_trades_template.csv","text/csv")
    st.download_button("Closing mark CSV template",pd.DataFrame(columns=MARK_COLUMNS).to_csv(index=False),"fund_investment_marks_template.csv","text/csv")
    tf=st.file_uploader("Upload trade register CSV",type=["csv"],key="fia_trades")
    mf=st.file_uploader("Upload closing marks CSV",type=["csv"],key="fia_marks")
    if tf is None or mf is None:
        st.info("Upload both trade register and closing marks to calculate the fund investment NAV.")
        return
    try:
        result=build_investment_accounting(pd.read_csv(tf),pd.read_csv(mf),base,opening,receivables,liabilities,gl if gl!=0 else None,as_of,int(age))
    except (ValueError,KeyError,pd.errors.ParserError) as exc:
        st.error(str(exc)); return
    cards=st.columns(5)
    for col,(label,value) in zip(cards,[("NAV",result["nav"]),("Cash",result["cash"]),("Market Value",result["market_value"]),("Realized P&L",result["realized_pnl"]),("Unrealized P&L",result["unrealized_pnl"])]):
        col.metric(label,f'{base} {value:,.2f}')
    if result["gl_difference"] is not None:
        st.metric("NAV less GL net assets",f'{result["gl_difference"]:,.2f}')
        if abs(result["gl_difference"])<=0.01: st.success("NAV and GL net assets reconcile within 0.01.")
        else: st.error("NAV and GL net assets do not reconcile.")
    if result["stale_marks"]: st.warning(f'{result["stale_marks"]} position marks are older than {int(age)} days.')
    st.subheader("Open investment positions"); st.dataframe(result["positions"],use_container_width=True,hide_index=True)
    st.subheader("Realized FIFO disposals"); st.dataframe(result["realized_trades"],use_container_width=True,hide_index=True)
    st.download_button("Export position valuation",result["positions"].to_csv(index=False),"fund_investment_positions.csv","text/csv")
    st.download_button("Export realized P&L",result["realized_trades"].to_csv(index=False),"fund_realized_fifo_pnl.csv","text/csv")
    st.caption("Assumptions: trade-date cash movement, FIFO lot relief, fees capitalized on buys and deducted from sale proceeds, supplied FX rates are base-currency units per foreign-currency unit. Corporate actions, accrued coupon/dividend receivables, tax and unsettled trade payables are not automatically inferred.")
