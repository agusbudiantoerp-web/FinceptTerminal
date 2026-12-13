from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def _validate_frame(frame: pd.DataFrame, required: list[str], label: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{label} must be a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise ValueError(f"{label} contains duplicate column names.")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def _finite_numeric(frame: pd.DataFrame, columns: list[str], label: str, *, non_negative: bool = False) -> None:
    for column in columns:
        raw = frame[column]
        if raw.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{label} field {column} cannot contain boolean values.")
        values = pd.to_numeric(raw, errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{label} field {column} must contain finite numeric values.")
        if non_negative and (values < 0).any():
            raise ValueError(f"{label} field {column} must be non-negative.")
        frame[column] = values


def _finite_outputs(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{label} calculation overflowed or produced non-finite values.")


def process_transfer_agency(investors: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    ic=["Investor ID","Investor Name","Fund","Currency","Opening Units"]
    tc=["Transaction ID","Investor ID","Trade Date","Type","Amount","NAV per Unit","Status"]
    _validate_frame(investors, ic, "Investor register")
    _validate_frame(transactions, tc, "Transfer transactions")
    inv=investors[ic].copy(); tx=transactions[tc].copy()
    for d,c in [(inv,"Investor ID"),(tx,"Investor ID")]: d[c]=d[c].astype(str).str.strip().str.upper()
    if inv["Investor ID"].eq("").any() or inv["Investor ID"].duplicated().any(): raise ValueError("Investor IDs must be nonblank and unique.")
    if tx["Transaction ID"].astype(str).str.strip().eq("").any() or tx["Transaction ID"].duplicated().any(): raise ValueError("Transaction IDs must be nonblank and unique.")
    if not set(tx["Investor ID"]).issubset(set(inv["Investor ID"])): raise ValueError("Transactions contain unknown investor IDs.")
    _finite_numeric(tx, ["Amount", "NAV per Unit"], "Transfer transactions", non_negative=True)
    tx["Trade Date"]=pd.to_datetime(tx["Trade Date"],errors="coerce")
    if tx[["Amount","NAV per Unit","Trade Date"]].isna().any().any() or not np.isfinite(tx[["Amount","NAV per Unit"]].to_numpy(dtype=float)).all(): raise ValueError("Invalid transaction amount, NAV or date.")
    if (tx[["Amount","NAV per Unit"]]<0).any().any() or (tx["NAV per Unit"]==0).any(): raise ValueError("Amount must be non-negative and NAV positive.")
    tx["Type"]=tx["Type"].astype(str).str.upper().str.strip(); tx["Status"]=tx["Status"].astype(str).str.upper().str.strip()
    if not tx["Type"].isin(["SUBSCRIPTION","REDEMPTION"]).all() or not tx["Status"].isin(["ACCEPTED","PENDING","REJECTED"]).all(): raise ValueError("Invalid transaction type/status.")
    tx=tx[tx["Status"].eq("ACCEPTED")].copy()
    tx["Units"]=tx["Amount"]/tx["NAV per Unit"]*np.where(tx["Type"].eq("SUBSCRIPTION"),1,-1)
    summary=tx.groupby("Investor ID",as_index=False)["Units"].sum().rename(columns={"Units":"Net Transaction Units"})
    out=inv.merge(summary,on="Investor ID",how="left"); out["Net Transaction Units"]=out["Net Transaction Units"].fillna(0)
    _finite_numeric(out, ["Opening Units"], "Opening units", non_negative=True)
    _finite_outputs(out, ["Net Transaction Units"], "Transfer aggregation")
    out["Closing Units"]=out["Opening Units"]+out["Net Transaction Units"]
    _finite_outputs(out, ["Closing Units"], "Closing units")
    if (out["Closing Units"]< -1e-8).any(): raise ValueError("Redemptions exceed available investor units.")
    return out


def calculate_fund_dealing(orders: pd.DataFrame, dealing_nav: float, cut_off: str="16:00") -> pd.DataFrame:
    cols=["Order ID","Investor ID","Side","Amount","Received At","Status"]
    _validate_frame(orders, cols, "Dealing orders")
    if isinstance(dealing_nav, (bool, np.bool_)) or not np.isfinite(float(dealing_nav)) or dealing_nav<=0: raise ValueError("Orders or dealing NAV invalid.")
    d=orders[cols].copy()
    for c in ["Order ID","Investor ID","Side","Status"]: d[c]=d[c].astype(str).str.strip().str.upper()
    if d["Order ID"].eq("").any() or d["Order ID"].duplicated().any(): raise ValueError("Order IDs must be unique and nonblank.")
    _finite_numeric(d, ["Amount"], "Dealing orders", non_negative=True); d["Received At"]=pd.to_datetime(d["Received At"],errors="coerce")
    if d[["Amount","Received At"]].isna().any().any() or not np.isfinite(d["Amount"].to_numpy(dtype=float)).all() or (d["Amount"]<=0).any(): raise ValueError("Invalid dealing amount or timestamp.")
    if not d["Side"].isin(["SUBSCRIPTION","REDEMPTION"]).all() or not d["Status"].isin(["RECEIVED","ACCEPTED","REJECTED"]).all(): raise ValueError("Invalid dealing side/status.")
    cutoff=pd.to_datetime(cut_off).time()
    d["Cut-off Status"]=np.where(d["Received At"].dt.time<=cutoff,"IN_CUT_OFF","LATE")
    d["Indicative Units"]=d["Amount"]/float(dealing_nav)*np.where(d["Side"].eq("SUBSCRIPTION"),1,-1)
    _finite_outputs(d, ["Indicative Units"], "Indicative dealing units")
    d.loc[d["Status"].eq("REJECTED"),"Indicative Units"]=0.0
    d["Dealing NAV"]=float(dealing_nav)
    return d


def build_unit_registry(holdings: pd.DataFrame, nav_per_unit: float) -> pd.DataFrame:
    cols=["Investor ID","Investor Name","Fund","Currency","Units"]
    _validate_frame(holdings, cols, "Unit registry")
    if isinstance(nav_per_unit, (bool, np.bool_)) or not np.isfinite(float(nav_per_unit)) or nav_per_unit<=0: raise ValueError("Unit registry fields/NAV invalid.")
    d=holdings[cols].copy()
    _finite_numeric(d, ["Units"], "Unit registry", non_negative=True)
    if d["Investor ID"].astype(str).str.strip().eq("").any(): raise ValueError("Investor ID cannot be blank.")
    totals=d.groupby("Fund")["Units"].transform("sum")
    if (totals<=0).any(): raise ValueError("Each fund must have positive total registered units.")
    d["Ownership %"]=d["Units"]/totals*100
    d["Holding Value"]=d["Units"]*float(nav_per_unit)
    _finite_outputs(d, ["Ownership %", "Holding Value"], "Unit registry")
    return d


def calculate_fee_equalization(investors: pd.DataFrame, annual_fee_rate: float, days: int, day_count: int=365) -> pd.DataFrame:
    cols=["Investor ID","Units","Entry NAV","Current NAV"]
    _validate_frame(investors, cols, "Fee equalization")
    if any(isinstance(v, (bool, np.bool_)) for v in [annual_fee_rate, days, day_count]) or not np.isfinite([annual_fee_rate, days, day_count]).all() or not 0<=annual_fee_rate<=1 or int(days)!=days or days<0 or int(day_count)!=day_count or day_count<=0: raise ValueError("Fee equalization inputs invalid.")
    d=investors[cols].copy()
    _finite_numeric(d, ["Units", "Entry NAV", "Current NAV"], "Fee equalization", non_negative=True)
    d["Gross Holding Value"]=d["Units"]*d["Current NAV"]
    d["Accrued Management Fee"]=d["Gross Holding Value"]*annual_fee_rate*days/day_count
    d["Entry Cost Basis"]=d["Units"]*d["Entry NAV"]
    d["Unrealized Gain Before Fee"]=d["Gross Holding Value"]-d["Entry Cost Basis"]
    d["Equalization Credit/Debit"]=np.maximum(d["Unrealized Gain Before Fee"],0)*annual_fee_rate
    d["Net Indicative Value"]=d["Gross Holding Value"]-d["Accrued Management Fee"]-d["Equalization Credit/Debit"]
    _finite_outputs(d, ["Gross Holding Value", "Accrued Management Fee", "Entry Cost Basis", "Unrealized Gain Before Fee", "Equalization Credit/Debit", "Net Indicative Value"], "Fee equalization")
    return d


def create_investor_statement(holdings: pd.DataFrame, transactions: pd.DataFrame, nav_per_unit: float) -> pd.DataFrame:
    hcols=["Investor ID","Investor Name","Fund","Currency","Units"]
    tcols=["Investor ID","Date","Type","Amount","Units","Reference"]
    _validate_frame(holdings, hcols, "Statement holdings")
    _validate_frame(transactions, tcols, "Statement transactions")
    h=holdings[hcols].copy(); t=transactions[tcols].copy()
    _finite_numeric(h, ["Units"], "Statement holdings", non_negative=True); _finite_numeric(t, ["Units", "Amount"], "Statement transactions", non_negative=True)
    t["Date"]=pd.to_datetime(t["Date"],errors="coerce")
    if not set(t["Investor ID"].astype(str)).issubset(set(h["Investor ID"].astype(str))): raise ValueError("Transactions contain investor IDs absent from the register.")
    if t["Date"].isna().any(): raise ValueError("Statement transaction dates must be valid.")
    if isinstance(nav_per_unit, (bool, np.bool_)) or not np.isfinite(float(nav_per_unit)) or nav_per_unit<0: raise ValueError("NAV per unit must be finite and non-negative.")
    h["Statement NAV"]=float(nav_per_unit); h["Closing Value"]=h["Units"]*float(nav_per_unit)
    _finite_outputs(h, ["Closing Value"], "Investor statement")
    result=t.merge(h,on="Investor ID",how="left",suffixes=("_Transaction",""))
    if result["Investor Name"].isna().any(): raise ValueError("Statement contains unmatched investor IDs.")
    return result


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
    _validate_frame(holdings, cols, "Distribution holdings")
    if any(isinstance(v, (bool, np.bool_)) for v in [withholding_rate, distribution_per_unit]) or not np.isfinite([withholding_rate, distribution_per_unit]).all() or not 0<=withholding_rate<=1 or distribution_per_unit<0: raise ValueError("Distribution inputs invalid.")
    d=holdings[cols].copy(); _finite_numeric(d, ["Units"], "Distribution holdings", non_negative=True)
    d["Gross Distribution"]=d["Units"]*float(distribution_per_unit)
    d["Withholding Tax"]=d["Gross Distribution"]*withholding_rate
    d["Net Distribution"]=d["Gross Distribution"]-d["Withholding Tax"]
    _finite_outputs(d, ["Gross Distribution", "Withholding Tax", "Net Distribution"], "Investor distributions")
    return d


def allocate_share_class_nav(classes: pd.DataFrame, fund_net_assets: float, class_expenses: pd.DataFrame|None=None) -> pd.DataFrame:
    cols=["Share Class","Currency","Units Outstanding","Allocation Weight %","Class Fee Rate"]
    _validate_frame(classes, cols, "Share classes")
    if isinstance(fund_net_assets, (bool, np.bool_)) or not np.isfinite(float(fund_net_assets)) or fund_net_assets<0: raise ValueError("Share class inputs invalid.")
    d=classes[cols].copy()
    n=["Units Outstanding","Allocation Weight %","Class Fee Rate"]
    _finite_numeric(d, n, "Share classes", non_negative=True)
    if d["Units Outstanding"].le(0).any(): raise ValueError("Class units must be positive.")
    if d["Share Class"].astype(str).str.strip().eq("").any() or d["Share Class"].duplicated().any(): raise ValueError("Share class names must be unique and nonblank.")
    if not np.isclose(d["Allocation Weight %"].sum(),100,atol=1e-6): raise ValueError("Share-class allocation weights must sum to 100%.")
    d["Allocated Net Assets"]=float(fund_net_assets)*d["Allocation Weight %"]/100
    if class_expenses is not None and not class_expenses.empty:
        ec=["Share Class","Class Expenses"]
        _validate_frame(class_expenses, ec, "Share class expenses")
        e=class_expenses[ec].copy(); _finite_numeric(e, ["Class Expenses"], "Share class expenses", non_negative=True)
        if e["Share Class"].duplicated().any(): raise ValueError("Class expenses must be unique and non-negative.")
        d=d.merge(e,on="Share Class",how="left"); d["Class Expenses"]=d["Class Expenses"].fillna(0)
    else: d["Class Expenses"]=0.0
    d["Class Net Assets"]=d["Allocated Net Assets"]-d["Class Expenses"]
    if (d["Class Net Assets"]<0).any(): raise ValueError("Class expenses exceed allocated net assets.")
    d["NAV per Unit"]=d["Class Net Assets"]/d["Units Outstanding"]
    _finite_outputs(d, ["Allocated Net Assets", "Class Expenses", "Class Net Assets", "NAV per Unit"], "Share class NAV")
    return d


def apply_swing_pricing(nav_per_unit: float, net_flow_pct: float, threshold_pct: float, swing_factor_bps: float, direction: str="AUTO") -> dict:
    vals=[nav_per_unit,net_flow_pct,threshold_pct,swing_factor_bps]
    if any(isinstance(v, (bool, np.bool_)) for v in vals) or not np.isfinite(vals).all() or nav_per_unit<=0 or threshold_pct<0 or swing_factor_bps<0: raise ValueError("Swing pricing inputs invalid.")
    if direction not in ["AUTO","SUBSCRIPTION","REDEMPTION"]: raise ValueError("Invalid swing direction.")
    active=abs(net_flow_pct)>=threshold_pct and swing_factor_bps>0
    side=("SUBSCRIPTION" if net_flow_pct>0 else "REDEMPTION") if direction=="AUTO" else direction
    adjustment=nav_per_unit*swing_factor_bps/10000*(1 if side=="SUBSCRIPTION" else -1) if active else 0.0
    result={"base_nav":float(nav_per_unit),"swing_active":bool(active),"direction":side,"swing_adjustment":adjustment,"dealing_nav":float(nav_per_unit+adjustment),"net_flow_pct":float(net_flow_pct),"threshold_pct":float(threshold_pct),"swing_factor_bps":float(swing_factor_bps)}
    if not np.isfinite([result["swing_adjustment"], result["dealing_nav"]]).all(): raise ValueError("Swing pricing calculation overflowed.")
    return result


def calculate_performance_fee(positions: pd.DataFrame, fee_rate: float, hurdle_rate: float=0.0) -> pd.DataFrame:
    cols=["Investor ID","Units","High Water Mark per Unit","Current NAV per Unit"]
    _validate_frame(positions, cols, "Performance fee positions")
    if any(isinstance(v, (bool, np.bool_)) for v in [fee_rate, hurdle_rate]) or not np.isfinite([fee_rate, hurdle_rate]).all() or not 0<=fee_rate<=1 or hurdle_rate<0: raise ValueError("Performance fee inputs invalid.")
    d=positions[cols].copy()
    _finite_numeric(d, cols[1:], "Performance fee positions", non_negative=True)
    d["Hurdle NAV"]=d["High Water Mark per Unit"]*(1+hurdle_rate)
    d["Fee Eligible Gain per Unit"]=(d["Current NAV per Unit"]-d["Hurdle NAV"]).clip(lower=0)
    d["Gross Eligible Gain"]=d["Fee Eligible Gain per Unit"]*d["Units"]
    d["Performance Fee"]=d["Gross Eligible Gain"]*fee_rate
    d["Net Value After Fee"]=d["Current NAV per Unit"]*d["Units"]-d["Performance Fee"]
    d["Indicative New High Water Mark"]=np.maximum(d["High Water Mark per Unit"],d["Current NAV per Unit"])
    _finite_outputs(d, ["Hurdle NAV", "Fee Eligible Gain per Unit", "Gross Eligible Gain", "Performance Fee", "Net Value After Fee", "Indicative New High Water Mark"], "Performance fee")
    return d


def run_fund_compliance_checks(portfolio: pd.DataFrame, limits: pd.DataFrame) -> pd.DataFrame:
    pcols=["Fund","Issuer","Asset Class","Market Value","Country","Rating"]
    lcols=["Fund","Rule","Limit Type","Limit %"]
    _validate_frame(portfolio, pcols, "Compliance portfolio")
    _validate_frame(limits, lcols, "Compliance limits")
    p=portfolio[pcols].copy(); l=limits[lcols].copy()
    _finite_numeric(p, ["Market Value"], "Compliance portfolio", non_negative=True)
    _finite_numeric(l, ["Limit %"], "Compliance limits", non_negative=True)
    if (l["Limit %"]>100).any(): raise ValueError("Compliance limits must be between 0 and 100.")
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
        total=float(p[p["Fund"].astype(str)==str(r["Fund"])]["Market Value"].sum()); exposure=float(subset["Market Value"].sum())
        if not np.isfinite([total, exposure]).all(): raise ValueError("Compliance exposure aggregation overflowed.")
        pct=exposure/total*100 if total else 0
        if not np.isfinite(pct): raise ValueError("Compliance exposure percentage is non-finite.")
        rows.append({"Fund":r["Fund"],"Rule":r["Rule"],"Limit Type":r["Limit Type"],"Exposure":exposure,"Exposure %":pct,"Limit %":float(r["Limit %"]),"Headroom %":float(r["Limit %"])-pct,"Status":"BREACH" if pct>float(r["Limit %"])+1e-9 else "PASS"})
    return pd.DataFrame(rows)


def assess_investor_onboarding(onboarding: pd.DataFrame) -> pd.DataFrame:
    cols=["Investor ID","Identity Verified","Address Verified","Tax Form Received","Sanctions Screening","PEP Review","Risk Rating","Reviewer","Review Date"]
    _validate_frame(onboarding, cols, "Investor onboarding")
    d=onboarding[cols].copy()
    flags=["Identity Verified","Address Verified","Tax Form Received","Sanctions Screening","PEP Review"]
    for c in flags: d[c]=d[c].astype(str).str.strip().str.upper()
    if not d[flags].isin(["YES","NO","PENDING","NOT_REQUIRED"]).all().all(): raise ValueError("Checklist flags must be YES, NO, PENDING or NOT_REQUIRED.")
    d["Review Date"]=pd.to_datetime(d["Review Date"],errors="coerce")
    if d["Investor ID"].astype(str).str.strip().eq("").any() or d["Investor ID"].duplicated().any(): raise ValueError("Investor IDs must be unique and nonblank.")
    if d["Review Date"].isna().any(): raise ValueError("Every onboarding record requires a valid review date.")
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
