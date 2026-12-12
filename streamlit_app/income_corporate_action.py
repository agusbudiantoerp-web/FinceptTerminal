from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

EVENT_COLUMNS=["Event ID","Event Type","Symbol","Entitlement Date","Pay Date","Currency","Eligible Quantity","Gross per Unit","Withholding Rate (%)","Recognition FX to Base","Settlement FX to Base","Receivable Account","Income Account","Cash Account","Withholding Account","FX Gain Account","FX Loss Account"]
JOURNAL_COLUMNS=["Journal ID","Line No","Date","Account Code","Description","Debit","Credit","Base Currency","Source Currency","Source Amount","FX Rate"]

def validate_income_events(frame, account_codes):
    missing=[c for c in EVENT_COLUMNS if c not in frame.columns]
    if missing: raise ValueError("Missing event columns: "+", ".join(missing))
    x=frame[EVENT_COLUMNS].copy()
    for c in ["Event ID","Event Type","Symbol","Currency","Receivable Account","Income Account","Cash Account","Withholding Account"]:
        x[c]=x[c].fillna("").astype(str).str.strip().str.upper()
    x["Entitlement Date"]=pd.to_datetime(x["Entitlement Date"],errors="coerce").dt.date
    x["Pay Date"]=pd.to_datetime(x["Pay Date"],errors="coerce").dt.date
    numeric=["Eligible Quantity","Gross per Unit","Withholding Rate (%)","Recognition FX to Base","Settlement FX to Base"]
    for c in numeric:
        x[c]=pd.to_numeric(x[c],errors="coerce")
        if x[c].isna().any() or not np.isfinite(x[c].to_numpy(dtype=float)).all(): raise ValueError(f"{c} must contain finite numbers.")
    if x.empty: raise ValueError("At least one income event is required.")
    if x["Event ID"].eq("").any() or x["Event ID"].duplicated().any(): raise ValueError("Event IDs must be unique and non-empty.")
    if not x["Event Type"].isin(["DIVIDEND","COUPON"]).all(): raise ValueError("Event Type must be DIVIDEND or COUPON.")
    if x["Symbol"].eq("").any() or x["Currency"].eq("").any(): raise ValueError("Symbol and currency are required.")
    if x["Entitlement Date"].isna().any() or x["Pay Date"].isna().any() or (x["Pay Date"]<x["Entitlement Date"]).any(): raise ValueError("Dates must be valid and pay date cannot precede entitlement date.")
    if (x[["Eligible Quantity","Gross per Unit","Recognition FX to Base","Settlement FX to Base"]]<=0).any().any(): raise ValueError("Quantity, per-unit amount and FX rates must be positive.")
    if ((x["Withholding Rate (%)"]<0)|(x["Withholding Rate (%)"]>100)).any(): raise ValueError("Withholding rate must be between 0 and 100.")
    accounts=set()
    for c in ["Receivable Account","Income Account","Cash Account","Withholding Account","FX Gain Account","FX Loss Account"]: accounts.update(x[c])
    if "" in accounts: raise ValueError("All journal account mappings are required.")
    unknown=accounts-set(account_codes)
    if unknown: raise ValueError("Unknown chart-of-account codes: "+", ".join(sorted(unknown)))
    return x.sort_values(["Entitlement Date","Event ID"],kind="stable").reset_index(drop=True)

def build_income_journals(events, base_currency):
    accrual=[]; settlement=[]
    for _,r in events.iterrows():
        gross=round(float(r["Eligible Quantity"])*float(r["Gross per Unit"]),8)
        tax=round(gross*float(r["Withholding Rate (%)"])/100,8)
        net=round(gross-tax,8)
        gross_base=round(gross*float(r["Recognition FX to Base"]),2)
        tax_base=round(tax*float(r["Recognition FX to Base"]),2)
        net_base=round(gross_base-tax_base,2)
        aid=f"INCOME-ACCR-{r['Event ID']}"
        common={"Base Currency":base_currency.upper(),"Source Currency":r["Currency"],"Source Amount":gross,"FX Rate":float(r["Recognition FX to Base"])}
        accrual.extend([
          {"Journal ID":aid,"Line No":1,"Date":r["Entitlement Date"],"Account Code":r["Receivable Account"],"Description":f"{r['Event Type']} receivable recognition {r['Symbol']}","Debit":gross_base,"Credit":0.0,**common},
          {"Journal ID":aid,"Line No":2,"Date":r["Entitlement Date"],"Account Code":r["Income Account"],"Description":f"{r['Event Type']} income recognition {r['Symbol']}","Debit":0.0,"Credit":gross_base,**common}
        ])
        paid_gross=round(gross*float(r["Settlement FX to Base"]),2)
        paid_tax=round(tax*float(r["Settlement FX to Base"]),2)
        paid_net=round(paid_gross-paid_tax,2)
        delta=round(paid_gross-gross_base,2)
        sid=f"INCOME-SETTLE-{r['Event ID']}"
        sc={"Base Currency":base_currency.upper(),"Source Currency":r["Currency"],"Source Amount":gross,"FX Rate":float(r["Settlement FX to Base"])}
        lines=[{"Journal ID":sid,"Line No":1,"Date":r["Pay Date"],"Account Code":r["Cash Account"],"Description":f"Net {r['Event Type'].lower()} cash received {r['Symbol']}","Debit":paid_net,"Credit":0.0,**sc},
               {"Journal ID":sid,"Line No":2,"Date":r["Pay Date"],"Account Code":r["Withholding Account"],"Description":"Withholding tax receivable / expense","Debit":paid_tax,"Credit":0.0,**sc}]
        if delta>0:
            lines.append({"Journal ID":sid,"Line No":3,"Date":r["Pay Date"],"Account Code":r["Receivable Account"],"Description":"Clear income receivable at recognition value","Debit":0.0,"Credit":gross_base,**sc})
            lines.append({"Journal ID":sid,"Line No":4,"Date":r["Pay Date"],"Account Code":r["FX Gain Account"],"Description":"Realized FX gain on income settlement","Debit":0.0,"Credit":delta,**sc})
        elif delta<0:
            lines.append({"Journal ID":sid,"Line No":3,"Date":r["Pay Date"],"Account Code":r["Receivable Account"],"Description":"Clear income receivable at recognition value","Debit":0.0,"Credit":gross_base,**sc})
            lines.append({"Journal ID":sid,"Line No":4,"Date":r["Income Account"],"Account Code":r["FX Loss Account"],"Description":"Realized FX loss on income settlement","Debit":-delta,"Credit":0.0,**sc})
        else:
            lines.append({"Journal ID":sid,"Line No":3,"Date":r["Pay Date"],"Account Code":r["Receivable Account"],"Description":"Clear income receivable","Debit":0.0,"Credit":gross_base,**sc})
        settlement.extend(lines)
    return pd.DataFrame(accrual,columns=JOURNAL_COLUMNS),pd.DataFrame(settlement,columns=JOURNAL_COLUMNS)

def validate_journals(journal, account_codes, tolerance=0.01):
    if journal.empty: return []
    errors=[]
    unknown=set(journal["Account Code"])-set(account_codes)
    if unknown: errors.append("Unknown journal accounts: "+", ".join(sorted(unknown)))
    totals=journal.groupby("Journal ID")[["Debit","Credit"]].sum()
    unbalanced=totals[(totals["Debit"]-totals["Credit"]).abs()>tolerance]
    if not unbalanced.empty: errors.append("Unbalanced journal IDs: "+", ".join(unbalanced.index))
    if (journal[["Debit","Credit"]]<-tolerance).any().any(): errors.append("Negative journal values are not allowed.")
    return errors

def income_corporate_action_page():
    st.title("FUND INCOME ACCRUAL & CORPORATE ACTION JOURNAL ENGINE")
    st.caption("Dividend/coupon entitlement · gross income accrual · withholding · cash settlement · realized FX bridge")
    st.warning("Eligible quantity, per-unit entitlement, tax rate, FX and COA mapping must come from verified source records. This module prepares journals; it does not infer entitlement or post automatically.")
    base=st.text_input("Fund base currency",value="USD",max_chars=3).strip().upper()
    coa_file=st.file_uploader("Chart of accounts CSV",type=["csv"],key="fia_income_coa")
    if coa_file is None:
        st.info("Upload a chart of accounts with an Account Code column.")
        return
    coa=pd.read_csv(coa_file)
    if "Account Code" not in coa.columns:
        st.error("Chart of accounts must contain Account Code."); return
    codes=set(coa["Account Code"].dropna().astype(str).str.strip().str.upper())
    st.download_button("Download income event template",pd.DataFrame(columns=EVENT_COLUMNS).to_csv(index=False),"fund_income_event_template.csv","text/csv")
    upload=st.file_uploader("Dividend/coupon entitlement CSV",type=["csv"],key="fia_income_events")
    if upload is None:
        st.info("Upload confirmed dividend or coupon entitlement events.")
        return
    try:
        events=validate_income_events(pd.read_csv(upload),codes)
        accrual,settlement=build_income_journals(events,base)
        combined=pd.concat([accrual,settlement],ignore_index=True)
        errors=validate_journals(combined,codes)
    except (ValueError,KeyError,pd.errors.ParserError) as exc:
        st.error(str(exc)); return
    c1,c2,c3=st.columns(3)
    gross=(events["Eligible Quantity"]*events["Gross per Unit"]).sum()
    c1.metric("Income events",f"{len(events):,}")
    c2.metric("Gross income",f"{gross:,.2f} {events.iloc[0]['Currency']}" if events["Currency"].nunique()==1 else f"{gross:,.2f} mixed")
    c3.metric("Journal lines",f"{len(combined):,}")
    st.subheader("Entitlement and withholding"); summary=events[["Event ID","Event Type","Symbol","Entitlement Date","Pay Date","Currency","Eligible Quantity","Gross per Unit","Withholding Rate (%)"]].copy()
    summary["Gross Amount"]=events["Eligible Quantity"]*events["Gross per Unit"]
    summary["Net Amount"]=summary["Gross Amount"]*(1-events["Withholding Rate (%)"]/100)
    st.dataframe(summary,use_container_width=True,hide_index=True)
    st.subheader("Accrual journal"); st.dataframe(accrual,use_container_width=True,hide_index=True)
    st.subheader("Settlement journal"); st.dataframe(settlement,use_container_width=True,hide_index=True)
    for error in errors: st.error(error)
    if not errors:
        st.download_button("Export all income journals",combined.to_csv(index=False),"fund_income_corporate_action_journals.csv","text/csv")
        st.download_button("Export accrual journals",accrual.to_csv(index=False),"fund_income_accrual_journals.csv","text/csv")
        st.download_button("Export settlement journals",settlement.to_csv(index=False),"fund_income_settlement_journals.csv","text/csv")
    st.caption("Withholding account mapping represents tax receivable or withholding expense according to fund policy. FX settlement differences are routed to the separately mapped realized FX gain/loss accounts.")
