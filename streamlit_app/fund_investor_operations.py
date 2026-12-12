from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def process_transfer_agency(investors: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    ic=["Investor ID","Investor Name","Fund","Currency","Opening Units"]
    tc=["Transaction ID","Investor ID","Trade Date","Type","Amount","NAV per Unit","Status"]
    if not set(ic).issubset(investors.columns) or not set(tc).issubset(transactions.columns):
        raise ValueError("Investor/transaction file is missing required columns.")
    inv=investors[ic].copy(); tx=transactions[tc].copy()
    for d,c in [(inv,"Investor ID"),(tx,"Investor ID")]: d[c]=d[c].astype(str).str.strip().str.upper()
    if inv["Investor ID"].eq("").any() or inv["Investor ID"].duplicated().any(): raise ValueError("Investor IDs must be nonblank and unique.")
    if tx["Transaction ID"].astype(str).str.strip().eq("").any() or tx["Transaction ID"].duplicated().any(): raise ValueError("Transaction IDs must be nonblank and unique.")
    if not set(tx["Investor ID"]).issubset(set(inv["Investor ID"])): raise ValueError("Transactions contain unknown investor IDs.")
    tx["Amount"]=pd.to_numeric(tx["Amount"],errors="coerce"); tx["NAV per Unit"]=pd.to_numeric(tx["NAV per Unit"],errors="coerce")
    tx["Trade Date"]=pd.to_datetime(tx["Trade Date"],errors="coerce")
    if tx[["Amount","NAV per Unit","Trade Date"]].isna().any().any() or not np.isfinite(tx[["Amount","NAV per Unit"]].to_numpy(dtype=float)).all(): raise ValueError("Invalid transaction amount, NAV or date.")
    if (tx[["Amount","NAV per Unit"]]<0).any().any() or (tx["NAV per Unit"]==0).any(): raise ValueError("Amount must be non-negative and NAV positive.")
    tx["Type"]=tx["Type"].astype(str).str.upper().str.strip(); tx["Status"]=tx["Status"].astype(str).str.upper().str.strip()
    if not tx["Type"].isin(["SUBSCRIPTION","REDEMPTION"]).all() or not tx["Status"].isin(["ACCEPTED","PENDING","REJECTED"]).all(): raise ValueError("Invalid transaction type/status.")
    tx=tx[tx["Status"].eq("ACCEPTED")].copy()
    tx["Units"]=tx["Amount"]/tx["NAV per Unit"]*np.where(tx["Type"].eq("SUBSCRIPTION"),1,-1)
    summary=tx.groupby("Investor ID",as_index=False)["Units"].sum().rename(columns={"Units":"Net Transaction Units"})
    out=inv.merge(summary,on="Investor ID",how="left"); out["Net Transaction Units"]=out["Net Transaction Units"].fillna(0)
    out["Opening Units"]=pd.to_numeric(out["Opening Units"],errors="coerce")
    if out["Opening Units"].isna().any() or (out["Opening Units"]<0).any(): raise ValueError("Opening units must be valid and non-negative.")
    out["Closing Units"]=out["Opening Units"]+out["Net Transaction Units"]
    if (out["Closing Units"]< -1e-8).any(): raise ValueError("Redemptions exceed available investor units.")
    return out


def calculate_fund_dealing(orders: pd.DataFrame, dealing_nav: float, cut_off: str="16:00") -> pd.DataFrame:
    cols=["Order ID","Investor ID","Side","Amount","Received At","Status"]
    if not set(cols).issubset(orders.columns) or not np.isfinite(float(dealing_nav)) or dealing_nav<=0: raise ValueError("Orders or dealing NAV invalid.")
    d=orders[cols].copy()
    for c in ["Order ID","Investor ID","Side","Status"]: d[c]=d[c].astype(str).str.strip().str.upper()
    if d["Order ID"].eq("").any() or d["Order ID"].duplicated().any(): raise ValueError("Order IDs must be unique and nonblank.")
    d["Amount"]=pd.to_numeric(d["Amount"],errors="coerce"); d["Received At"]=pd.to_datetime(d["Received At"],errors="coerce")
    if d[["Amount","Received At"]].isna().any().any() or not np.isfinite(d["Amount"].to_numpy(dtype=float)).all() or (d["Amount"]<=0).any(): raise ValueError("Invalid dealing amount or timestamp.")
    if not d["Side"].isin(["SUBSCRIPTION","REDEMPTION"]).all() or not d["Status"].isin(["RECEIVED","ACCEPTED","REJECTED"]).all(): raise ValueError("Invalid dealing side/status.")
    cutoff=pd.to_datetime(cut_off).time()
    d["Cut-off Status"]=np.where(d["Received At"].dt.time<=cutoff,"IN_CUT_OFF","LATE")
    d["Indicative Units"]=d["Amount"]/float(dealing_nav)*np.where(d["Side"].eq("SUBSCRIPTION"),1,-1)
    d.loc[d["Status"].eq("REJECTED"),"Indicative Units"]=0.0
    d["Dealing NAV"]=float(dealing_nav)
    return d


def build_unit_registry(holdings: pd.DataFrame, nav_per_unit: float) -> pd.DataFrame:
    cols=["Investor ID","Investor Name","Fund","Currency","Units"]
    if not set(cols).issubset(holdings.columns) or not np.isfinite(float(nav_per_unit)) or nav_per_unit<=0: raise ValueError("Unit registry fields/NAV invalid.")
    d=holdings[cols].copy()
    d["Units"]=pd.to_numeric(d["Units"],errors="coerce")
    if d["Units"].isna().any() or not np.isfinite(d["Units"].to_numpy(dtype=float)).all() or (d["Units"]<0).any(): raise ValueError("Investor units must be finite and non-negative.")
    if d["Investor ID"].astype(str).str.strip().eq("").any(): raise ValueError("Investor ID cannot be blank.")
    totals=d.groupby("Fund")["Units"].transform("sum")
    if (totals<=0).any(): raise ValueError("Each fund must have positive total registered units.")
    d["Ownership %"]=d["Units"]/totals*100
    d["Holding Value"]=d["Units"]*float(nav_per_unit)
    return d


def calculate_fee_equalization(investors: pd.DataFrame, annual_fee_rate: float, days: int, day_count: int=365) -> pd.DataFrame:
    cols=["Investor ID","Units","Entry NAV","Current NAV"]
    if not set(cols).issubset(investors.columns) or not 0<=annual_fee_rate<=1 or days<0 or day_count<=0: raise ValueError("Fee equalization inputs invalid.")
    d=investors[cols].copy()
    for c in ["Units","Entry NAV","Current NAV"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    if d[cols[1:]].isna().any().any() or not np.isfinite(d[cols[1:]].to_numpy(dtype=float)).all() or (d[["Units","Entry NAV","Current NAV"]]<0).any().any(): raise ValueError("Fee inputs must be finite and non-negative.")
    d["Gross Holding Value"]=d["Units"]*d["Current NAV"]
    d["Accrued Management Fee"]=d["Gross Holding Value"]*annual_fee_rate*days/day_count
    d["Entry Cost Basis"]=d["Units"]*d["Entry NAV"]
    d["Unrealized Gain Before Fee"]=d["Gross Holding Value"]-d["Entry Cost Basis"]
    d["Equalization Credit/Debit"]=np.maximum(d["Unrealized Gain Before Fee"],0)*annual_fee_rate
    d["Net Indicative Value"]=d["Gross Holding Value"]-d["Accrued Management Fee"]-d["Equalization Credit/Debit"]
    return d


def create_investor_statement(holdings: pd.DataFrame, transactions: pd.DataFrame, nav_per_unit: float) -> pd.DataFrame:
    hcols=["Investor ID","Investor Name","Fund","Currency","Units"]
    tcols=["Investor ID","Date","Type","Amount","Units","Reference"]
    if not set(hcols).issubset(holdings.columns) or not set(tcols).issubset(transactions.columns): raise ValueError("Statement source data missing required columns.")
    h=holdings[hcols].copy(); t=transactions[tcols].copy()
    h["Units"]=pd.to_numeric(h["Units"],errors="coerce"); t["Units"]=pd.to_numeric(t["Units"],errors="coerce"); t["Amount"]=pd.to_numeric(t["Amount"],errors="coerce")
    t["Date"]=pd.to_datetime(t["Date"],errors="coerce")
    if not set(t["Investor ID"].astype(str)).issubset(set(h["Investor ID"].astype(str))): raise ValueError("Transactions contain investor IDs absent from the register.")
    if h["Units"].isna().any() or t[["Units","Amount","Date"]].isna().any().any() or not np.isfinite(h["Units"].to_numpy(dtype=float)).all() or not np.isfinite(t[["Units","Amount"]].to_numpy(dtype=float)).all(): raise ValueError("Invalid statement data.")
    if nav_per_unit<0: raise ValueError("NAV per unit cannot be negative.")
    h["Statement NAV"]=float(nav_per_unit); h["Closing Value"]=h["Units"]*float(nav_per_unit)
    return t.merge(h,on="Investor ID",how="left",suffixes=("_Transaction",""))


def fund_investor_operations_page() -> None:
    st.title("Institutional Fund Investor & Transfer Agency Operations")
    st.caption("Transfer agency, dealing, unit registry, indicative equalization and investor statements. Calculations are operational estimates, not registrar instructions or legal/tax advice.")
    tabs=st.tabs(["Transfer Agency","NAV Dealing","Unit Registry","Fee Equalization","Investor Statements"])
    with tabs[0]:
        st.subheader("Investor register and subscription/redemption ledger")
        inv=pd.DataFrame([{"Investor ID":"INV-001","Investor Name":"Sample Investor","Fund":"ULIL-FUND-A","Currency":"USD","Opening Units":1000}])
        tx=pd.DataFrame([{"Transaction ID":"TX-001","Investor ID":"INV-001","Trade Date":"2026-12-12","Type":"SUBSCRIPTION","Amount":10000,"NAV per Unit":10,"Status":"ACCEPTED"}])
        i=st.data_editor(inv,num_rows="dynamic",key="fund_ta_inv",use_container_width=True); t=st.data_editor(tx,num_rows="dynamic",key="fund_ta_tx",use_container_width=True)
        if st.button("RECONCILE TRANSFER AGENCY",key="fund_ta_run"):
            try:
                x=process_transfer_agency(i,t); st.dataframe(x,use_container_width=True); st.download_button("Export investor register",x.to_csv(index=False).encode(),"ulil_transfer_agency_register.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[1]:
        st.subheader("Forward-priced subscription and redemption dealing")
        d=pd.DataFrame([{"Order ID":"ORD-001","Investor ID":"INV-001","Side":"SUBSCRIPTION","Amount":25000,"Received At":"2026-12-12 14:00","Status":"RECEIVED"}])
        x=st.data_editor(d,num_rows="dynamic",key="fund_dealing_orders",use_container_width=True); nav=st.number_input("Dealing NAV per unit",min_value=0.000001,value=10.0,key="fund_dealing_nav")
        if st.button("CALCULATE DEALING",key="fund_dealing_run"):
            try:
                r=calculate_fund_dealing(x,nav); st.dataframe(r,use_container_width=True); st.download_button("Export dealing results",r.to_csv(index=False).encode(),"ulil_fund_dealing.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[2]:
        st.subheader("Unit registry and beneficial ownership")
        d=pd.DataFrame([{"Investor ID":"INV-001","Investor Name":"Sample Investor","Fund":"ULIL-FUND-A","Currency":"USD","Units":1000}])
        x=st.data_editor(d,num_rows="dynamic",key="fund_unit_registry",use_container_width=True); nav=st.number_input("Registry NAV per unit",min_value=0.000001,value=10.0,key="fund_registry_nav")
        if st.button("BUILD UNIT REGISTRY",key="fund_registry_run"):
            try:
                r=build_unit_registry(x,nav); st.dataframe(r,use_container_width=True); st.download_button("Export unit registry",r.to_csv(index=False).encode(),"ulil_unit_registry.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[3]:
        st.subheader("Indicative investor-level fee equalization")
        d=pd.DataFrame([{"Investor ID":"INV-001","Units":1000,"Entry NAV":9.5,"Current NAV":10.0}])
        x=st.data_editor(d,num_rows="dynamic",key="fund_equalization",use_container_width=True); rate=st.number_input("Annual fee rate",min_value=0.0,max_value=1.0,value=0.02,step=0.0025); days=st.number_input("Accrual days",min_value=0,value=30,step=1)
        if st.button("CALCULATE FEE EQUALIZATION",key="fund_equalization_run"):
            try:
                r=calculate_fee_equalization(x,rate,int(days)); st.dataframe(r,use_container_width=True); st.download_button("Export fee equalization",r.to_csv(index=False).encode(),"ulil_fee_equalization.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[4]:
        st.subheader("Investor statement generator")
        h=pd.DataFrame([{"Investor ID":"INV-001","Investor Name":"Sample Investor","Fund":"ULIL-FUND-A","Currency":"USD","Units":1000}])
        t=pd.DataFrame([{"Investor ID":"INV-001","Date":"2026-12-12","Type":"SUBSCRIPTION","Amount":10000,"Units":1000,"Reference":"TX-001"}])
        hi=st.data_editor(h,num_rows="dynamic",key="fund_statement_h",use_container_width=True); ti=st.data_editor(t,num_rows="dynamic",key="fund_statement_t",use_container_width=True); nav=st.number_input("Statement NAV per unit",min_value=0.0,value=10.0,key="fund_statement_nav")
        if st.button("GENERATE INVESTOR STATEMENT",key="fund_statement_run"):
            try:
                r=create_investor_statement(hi,ti,nav); st.dataframe(r,use_container_width=True); st.download_button("Export investor statement",r.to_csv(index=False).encode(),"ulil_investor_statement.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
