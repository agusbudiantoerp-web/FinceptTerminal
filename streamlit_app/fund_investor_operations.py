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


def process_fund_distributions(holdings: pd.DataFrame, distribution_per_unit: float, withholding_rate: float=0.0) -> pd.DataFrame:
    cols=["Investor ID","Investor Name","Fund","Currency","Units"]
    if not set(cols).issubset(holdings.columns) or not 0<=withholding_rate<=1 or distribution_per_unit<0: raise ValueError("Distribution inputs invalid.")
    d=holdings[cols].copy(); d["Units"]=pd.to_numeric(d["Units"],errors="coerce")
    if d["Units"].isna().any() or not np.isfinite(d["Units"].to_numpy(dtype=float)).all() or (d["Units"]<0).any(): raise ValueError("Units must be finite and non-negative.")
    d["Gross Distribution"]=d["Units"]*float(distribution_per_unit)
    d["Withholding Tax"]=d["Gross Distribution"]*withholding_rate
    d["Net Distribution"]=d["Gross Distribution"]-d["Withholding Tax"]
    return d


def allocate_share_class_nav(classes: pd.DataFrame, fund_net_assets: float, class_expenses: pd.DataFrame|None=None) -> pd.DataFrame:
    cols=["Share Class","Currency","Units Outstanding","Allocation Weight %","Class Fee Rate"]
    if not set(cols).issubset(classes.columns) or not np.isfinite(float(fund_net_assets)) or fund_net_assets<0: raise ValueError("Share class inputs invalid.")
    d=classes[cols].copy()
    for c in ["Units Outstanding","Allocation Weight %","Class Fee Rate"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    n=["Units Outstanding","Allocation Weight %","Class Fee Rate"]
    if d[n].isna().any().any() or not np.isfinite(d[n].to_numpy(dtype=float)).all() or (d[n]<0).any().any() or (d["Units Outstanding"]<=0).any(): raise ValueError("Class units and weights/fees must be finite and valid.")
    if not np.isclose(d["Allocation Weight %"].sum(),100,atol=1e-6): raise ValueError("Share-class allocation weights must sum to 100%.")
    d["Allocated Net Assets"]=float(fund_net_assets)*d["Allocation Weight %"]/100
    if class_expenses is not None and not class_expenses.empty:
        ec=["Share Class","Class Expenses"]
        if not set(ec).issubset(class_expenses.columns): raise ValueError("Class expense file missing required columns.")
        e=class_expenses[ec].copy(); e["Class Expenses"]=pd.to_numeric(e["Class Expenses"],errors="coerce")
        if e["Class Expenses"].isna().any() or not np.isfinite(e["Class Expenses"].to_numpy(dtype=float)).all() or (e["Class Expenses"]<0).any() or e["Share Class"].duplicated().any(): raise ValueError("Class expenses must be unique and non-negative.")
        d=d.merge(e,on="Share Class",how="left"); d["Class Expenses"]=d["Class Expenses"].fillna(0)
    else: d["Class Expenses"]=0.0
    d["Class Net Assets"]=d["Allocated Net Assets"]-d["Class Expenses"]
    if (d["Class Net Assets"]<0).any(): raise ValueError("Class expenses exceed allocated net assets.")
    d["NAV per Unit"]=d["Class Net Assets"]/d["Units Outstanding"]
    return d


def apply_swing_pricing(nav_per_unit: float, net_flow_pct: float, threshold_pct: float, swing_factor_bps: float, direction: str="AUTO") -> dict:
    vals=[nav_per_unit,net_flow_pct,threshold_pct,swing_factor_bps]
    if not np.isfinite(vals).all() or nav_per_unit<=0 or threshold_pct<0 or swing_factor_bps<0: raise ValueError("Swing pricing inputs invalid.")
    if direction not in ["AUTO","SUBSCRIPTION","REDEMPTION"]: raise ValueError("Invalid swing direction.")
    active=abs(net_flow_pct)>=threshold_pct and swing_factor_bps>0
    side=("SUBSCRIPTION" if net_flow_pct>0 else "REDEMPTION") if direction=="AUTO" else direction
    adjustment=nav_per_unit*swing_factor_bps/10000*(1 if side=="SUBSCRIPTION" else -1) if active else 0.0
    return {"base_nav":float(nav_per_unit),"swing_active":bool(active),"direction":side,"swing_adjustment":adjustment,"dealing_nav":float(nav_per_unit+adjustment),"net_flow_pct":float(net_flow_pct),"threshold_pct":float(threshold_pct),"swing_factor_bps":float(swing_factor_bps)}


def calculate_performance_fee(positions: pd.DataFrame, fee_rate: float, hurdle_rate: float=0.0) -> pd.DataFrame:
    cols=["Investor ID","Units","High Water Mark per Unit","Current NAV per Unit"]
    if not set(cols).issubset(positions.columns) or not 0<=fee_rate<=1 or hurdle_rate<0: raise ValueError("Performance fee inputs invalid.")
    d=positions[cols].copy()
    for c in cols[1:]: d[c]=pd.to_numeric(d[c],errors="coerce")
    if d[cols[1:]].isna().any().any() or not np.isfinite(d[cols[1:]].to_numpy(dtype=float)).all() or (d[cols[1:]]<0).any().any(): raise ValueError("Performance fee inputs must be finite and non-negative.")
    d["Hurdle NAV"]=d["High Water Mark per Unit"]*(1+hurdle_rate)
    d["Fee Eligible Gain per Unit"]=(d["Current NAV per Unit"]-d["Hurdle NAV"]).clip(lower=0)
    d["Gross Eligible Gain"]=d["Fee Eligible Gain per Unit"]*d["Units"]
    d["Performance Fee"]=d["Gross Eligible Gain"]*fee_rate
    d["Net Value After Fee"]=d["Current NAV per Unit"]*d["Units"]-d["Performance Fee"]
    d["Indicative New High Water Mark"]=np.maximum(d["High Water Mark per Unit"],d["Current NAV per Unit"])
    return d


def run_fund_compliance_checks(portfolio: pd.DataFrame, limits: pd.DataFrame) -> pd.DataFrame:
    pcols=["Fund","Issuer","Asset Class","Market Value","Country","Rating"]
    lcols=["Fund","Rule","Limit Type","Limit %"]
    if not set(pcols).issubset(portfolio.columns) or not set(lcols).issubset(limits.columns): raise ValueError("Compliance source files missing columns.")
    p=portfolio[pcols].copy(); l=limits[lcols].copy()
    p["Market Value"]=pd.to_numeric(p["Market Value"],errors="coerce"); l["Limit %"]=pd.to_numeric(l["Limit %"],errors="coerce")
    if p["Market Value"].isna().any() or l["Limit %"].isna().any() or not np.isfinite(p["Market Value"].to_numpy(dtype=float)).all() or not np.isfinite(l["Limit %"].to_numpy(dtype=float)).all() or (p["Market Value"]<0).any() or ((l["Limit %"]<0)|(l["Limit %"]>100)).any(): raise ValueError("Invalid compliance values.")
    rows=[]
    for _,r in l.iterrows():
        subset=p[p["Fund"].astype(str)==str(r["Fund"])]
        if r["Limit Type"]=="ISSUER": subset=subset[subset["Issuer"].astype(str)==str(r["Rule"])]
        elif r["Limit Type"]=="ASSET_CLASS": subset=subset[subset["Asset Class"].astype(str)==str(r["Rule"])]
        elif r["Limit Type"]=="COUNTRY": subset=subset[subset["Country"].astype(str)==str(r["Rule"])]
        elif r["Limit Type"]=="BELOW_RATING":
            rating_order={"AAA":0,"AA+":1,"AA":2,"AA-":3,"A+":4,"A":5,"A-":6,"BBB+":7,"BBB":8,"BBB-":9,"BB+":10,"BB":11,"BB-":12,"B+":13,"B":14,"B-":15,"CCC":16,"CC":17,"C":18,"D":19}
            threshold=str(r["Rule"]).upper().strip()
            if threshold not in rating_order or not subset["Rating"].astype(str).str.upper().isin(rating_order).all(): raise ValueError("BELOW_RATING requires supported ratings from AAA through D.")
            subset=subset[subset["Rating"].astype(str).str.upper().map(rating_order)>rating_order[threshold]]
        else: raise ValueError("Limit Type must be ISSUER, ASSET_CLASS, COUNTRY or BELOW_RATING.")
        total=float(p[p["Fund"].astype(str)==str(r["Fund"])]["Market Value"].sum()); exposure=float(subset["Market Value"].sum()); pct=exposure/total*100 if total else 0
        rows.append({"Fund":r["Fund"],"Rule":r["Rule"],"Limit Type":r["Limit Type"],"Exposure":exposure,"Exposure %":pct,"Limit %":float(r["Limit %"]),"Headroom %":float(r["Limit %"])-pct,"Status":"BREACH" if pct>float(r["Limit %"])+1e-9 else "PASS"})
    return pd.DataFrame(rows)


def assess_investor_onboarding(onboarding: pd.DataFrame) -> pd.DataFrame:
    cols=["Investor ID","Identity Verified","Address Verified","Tax Form Received","Sanctions Screening","PEP Review","Risk Rating","Reviewer","Review Date"]
    if not set(cols).issubset(onboarding.columns): raise ValueError("Onboarding checklist missing required columns.")
    d=onboarding[cols].copy()
    flags=["Identity Verified","Address Verified","Tax Form Received","Sanctions Screening","PEP Review"]
    for c in flags: d[c]=d[c].astype(str).str.strip().str.upper()
    if not d[flags].isin(["YES","NO","PENDING","NOT_REQUIRED"]).all().all(): raise ValueError("Checklist flags must be YES, NO, PENDING or NOT_REQUIRED.")
    d["Review Date"]=pd.to_datetime(d["Review Date"],errors="coerce")
    if d["Investor ID"].astype(str).str.strip().eq("").any() or d["Investor ID"].duplicated().any(): raise ValueError("Investor IDs must be unique and nonblank.")
    d["Outstanding Checks"]=d[flags].apply(lambda row:sum(v=="NO" or v=="PENDING" for v in row),axis=1)
    d["Onboarding Status"]=np.where(d[flags].isin(["NO","PENDING"]).any(axis=1),"REVIEW_REQUIRED","CHECKLIST_COMPLETE")
    d.loc[d["Review Date"].isna(),"Onboarding Status"]="REVIEW_REQUIRED"
    d["Control Note"]="Checklist tracking only; not a sanctions-screening or identity-verification service."
    return d


def fund_institutional_services_page() -> None:
    st.title("Institutional Fund Distribution, Share Class & Compliance")
    st.caption("Operational control calculations using user-provided records; validate fund documents, local regulations and administrator methodology before production use.")
    tabs=st.tabs(["Distribution","Share Classes","Swing Pricing","Performance Fee","Compliance","Investor Onboarding"])
    with tabs[0]:
        h=pd.DataFrame([{"Investor ID":"INV-001","Investor Name":"Sample Investor","Fund":"FUND-A","Currency":"USD","Units":1000}])
        d=st.data_editor(h,num_rows="dynamic",key="fund_dist_h")
        rate=st.number_input("Distribution per unit",min_value=0.0,value=0.25,key="fund_dist_rate"); tax=st.number_input("Withholding rate",min_value=0.0,max_value=1.0,value=0.0,key="fund_dist_tax")
        if st.button("CALCULATE DISTRIBUTIONS",key="fund_dist_run"):
            try:
                x=process_fund_distributions(d,rate,tax); st.dataframe(x,use_container_width=True); st.download_button("Export distribution register",x.to_csv(index=False).encode(),"ulil_fund_distribution.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[1]:
        d=pd.DataFrame([{"Share Class":"A-USD","Currency":"USD","Units Outstanding":100000,"Allocation Weight %":60,"Class Fee Rate":0.01},{"Share Class":"I-USD","Currency":"USD","Units Outstanding":50000,"Allocation Weight %":40,"Class Fee Rate":0.0075}])
        x=st.data_editor(d,num_rows="dynamic",key="fund_share_classes"); assets=st.number_input("Fund net assets",min_value=0.0,value=1000000.0,key="fund_share_assets")
        if st.button("CALCULATE MULTI-CLASS NAV",key="fund_share_run"):
            try:
                r=allocate_share_class_nav(x,assets); st.dataframe(r,use_container_width=True); st.download_button("Export class NAV",r.to_csv(index=False).encode(),"ulil_share_class_nav.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[2]:
        nav=st.number_input("Base NAV per unit",min_value=0.000001,value=10.0,key="swing_nav"); flow=st.number_input("Net flow % (positive subscription)",value=7.5,key="swing_flow"); threshold=st.number_input("Swing threshold %",min_value=0.0,value=5.0,key="swing_threshold"); factor=st.number_input("Swing factor (bps)",min_value=0.0,value=35.0,key="swing_factor")
        if st.button("APPLY SWING PRICING",key="swing_run"):
            try: st.json(apply_swing_pricing(nav,flow,threshold,factor))
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[3]:
        d=pd.DataFrame([{"Investor ID":"INV-001","Units":1000,"High Water Mark per Unit":9.5,"Current NAV per Unit":10.5}])
        x=st.data_editor(d,num_rows="dynamic",key="fund_perf_fee"); fee=st.number_input("Performance fee rate",min_value=0.0,max_value=1.0,value=0.2,key="fund_perf_rate"); hurdle=st.number_input("Hurdle rate",min_value=0.0,value=0.0,key="fund_perf_hurdle")
        if st.button("CALCULATE PERFORMANCE FEES",key="fund_perf_run"):
            try:
                r=calculate_performance_fee(x,fee,hurdle); st.dataframe(r,use_container_width=True); st.download_button("Export performance fee",r.to_csv(index=False).encode(),"ulil_performance_fee.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[4]:
        p=pd.DataFrame([{"Fund":"FUND-A","Issuer":"ISSUER-A","Asset Class":"EQUITY","Market Value":400000,"Country":"ID","Rating":"BBB"}])
        l=pd.DataFrame([{"Fund":"FUND-A","Rule":"ISSUER-A","Limit Type":"ISSUER","Limit %":35.0}])
        pi=st.data_editor(p,num_rows="dynamic",key="fund_comp_port"); li=st.data_editor(l,num_rows="dynamic",key="fund_comp_limits")
        if st.button("RUN FUND COMPLIANCE CHECKS",key="fund_comp_run"):
            try:
                r=run_fund_compliance_checks(pi,li); st.dataframe(r,use_container_width=True); st.download_button("Export compliance report",r.to_csv(index=False).encode(),"ulil_fund_compliance.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
    with tabs[5]:
        d=pd.DataFrame([{"Investor ID":"INV-001","Identity Verified":"YES","Address Verified":"YES","Tax Form Received":"PENDING","Sanctions Screening":"YES","PEP Review":"PENDING","Risk Rating":"MEDIUM","Reviewer":"OPS-01","Review Date":"2026-12-12"}])
        x=st.data_editor(d,num_rows="dynamic",key="fund_onboarding")
        if st.button("ASSESS ONBOARDING CHECKLIST",key="fund_onboarding_run"):
            try:
                r=assess_investor_onboarding(x); st.dataframe(r,use_container_width=True); st.download_button("Export onboarding checklist",r.to_csv(index=False).encode(),"ulil_investor_onboarding.csv","text/csv")
            except (ValueError,TypeError) as e: st.error(str(e))
