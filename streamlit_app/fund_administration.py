from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

INVESTOR_FIELDS = ["Investor ID", "Investor Name", "Share Class", "Base Currency", "Status"]
CAPITAL_FIELDS = ["Transaction Ref", "Date", "Investor ID", "Transaction Type", "Currency", "Amount", "Dealing NAV per Unit", "Units"]
FEE_FIELDS = ["Period Start NAV", "Period End NAV", "Net External Flows", "Days", "Annual Management Fee Rate", "Hurdle Rate", "Performance Fee Rate", "High Water Mark"]


def validate_investor_register(investors: pd.DataFrame) -> pd.DataFrame:
    if investors is None or not set(INVESTOR_FIELDS).issubset(investors.columns):
        raise ValueError("Investor register wajib memiliki: " + ", ".join(INVESTOR_FIELDS))
    data=investors[INVESTOR_FIELDS].copy()
    for col in INVESTOR_FIELDS:
        data[col]=data[col].astype(str).str.strip()
    if data.empty or data.isna().any().any() or data.eq("").any().any():
        raise ValueError("Investor register kosong atau memiliki field kosong.")
    data["Investor ID"]=data["Investor ID"].str.upper()
    data["Base Currency"]=data["Base Currency"].str.upper()
    data["Share Class"]=data["Share Class"].str.upper()
    data["Status"]=data["Status"].str.upper()
    if data["Investor ID"].duplicated().any():
        raise ValueError("Investor ID harus unik.")
    if not data["Status"].isin(["ACTIVE","SUSPENDED","CLOSED"]).all():
        raise ValueError("Status investor hanya ACTIVE, SUSPENDED, CLOSED.")
    return data


def audit_capital_activities(investors: pd.DataFrame, activities: pd.DataFrame) -> pd.DataFrame:
    register=validate_investor_register(investors)
    if activities is None or not set(CAPITAL_FIELDS).issubset(activities.columns):
        raise ValueError("Capital activity wajib memiliki: " + ", ".join(CAPITAL_FIELDS))
    data=activities[CAPITAL_FIELDS].copy()
    for col in ["Transaction Ref","Investor ID","Transaction Type","Currency"]:
        data[col]=data[col].astype(str).str.strip().str.upper()
    data["Date"]=pd.to_datetime(data["Date"],errors="coerce").dt.normalize()
    for col in ["Amount","Dealing NAV per Unit","Units"]:
        data[col]=pd.to_numeric(data[col],errors="coerce")
    if data.isna().any().any() or not np.isfinite(data[["Amount","Dealing NAV per Unit","Units"]].to_numpy(dtype=float)).all():
        raise ValueError("Capital activity memiliki tanggal atau angka tidak valid.")
    if data["Transaction Ref"].duplicated().any():
        raise ValueError("Transaction Ref harus unik.")
    if (data[["Amount","Dealing NAV per Unit","Units"]] < 0).any().any():
        raise ValueError("Amount, NAV per Unit dan Units tidak boleh negatif.")
    if (data[["Amount","Dealing NAV per Unit","Units"]] == 0).any().any():
        raise ValueError("Amount, NAV per Unit dan Units harus lebih besar dari nol.")
    if not data["Transaction Type"].isin(["SUBSCRIPTION","REDEMPTION"]).all():
        raise ValueError("Transaction Type hanya SUBSCRIPTION atau REDEMPTION.")
    merged=data.merge(register[["Investor ID","Base Currency","Status"]],on="Investor ID",how="left",indicator=True)
    output=[]
    for _,r in merged.iterrows():
        issues=[]
        if r["_merge"]=="left_only": issues.append("UNKNOWN_INVESTOR")
        else:
            if r["Currency"]!=r["Base Currency"]: issues.append("CURRENCY_MISMATCH")
            if r["Status"]!="ACTIVE": issues.append("INVESTOR_NOT_ACTIVE")
        expected=r["Amount"]/r["Dealing NAV per Unit"]
        if not np.isclose(expected,r["Units"],rtol=1e-5,atol=1e-8): issues.append("UNIT_CALCULATION_BREAK")
        output.append({"Transaction Ref":r["Transaction Ref"],"Investor ID":r["Investor ID"],"Date":r["Date"],
                       "Transaction Type":r["Transaction Type"],"Amount":r["Amount"],"Units":r["Units"],
                       "Expected Units":expected,"Exception":"; ".join(issues) if issues else "PASS",
                       "Control Status":"EXCEPTION" if issues else "PASS"})
    return pd.DataFrame(output)


def calculate_fee_accrual(period_start_nav: float, period_end_nav: float, net_external_flows: float,
                          days: int, annual_management_fee_rate: float, hurdle_rate: float,
                          performance_fee_rate: float, high_water_mark: float) -> dict:
    vals=np.asarray([period_start_nav,period_end_nav,net_external_flows,annual_management_fee_rate,
                     hurdle_rate,performance_fee_rate,high_water_mark],dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Seluruh input fee harus finite.")
    if period_start_nav<=0 or period_end_nav<0 or high_water_mark<0 or int(days)<1 or int(days)>366:
        raise ValueError("NAV awal harus positif; NAV akhir/HWM tidak negatif; hari 1–366.")
    if not 0<=annual_management_fee_rate<=0.1 or not 0<=hurdle_rate<=1 or not 0<=performance_fee_rate<=1:
        raise ValueError("Management fee 0–10%; hurdle dan performance fee 0–100%.")
    management_fee=period_start_nav*annual_management_fee_rate*int(days)/365
    pre_fee_profit=period_end_nav-period_start_nav-net_external_flows
    hurdle_amount=period_start_nav*((1+hurdle_rate)**(int(days)/365)-1)
    hwm_excess=max(0.0,period_end_nav-period_start_nav-net_external_flows-hurdle_amount)
    # Performance fee is applied only to positive excess above both period hurdle and supplied HWM reference.
    hwm_excess=max(0.0,period_end_nav-net_external_flows-high_water_mark-hurdle_amount)
    performance_fee=hwm_excess*performance_fee_rate
    return {"Management Fee Accrual":management_fee,"Pre-fee Investment P&L":pre_fee_profit,
            "Hurdle Amount":hurdle_amount,"Performance Fee Accrual":performance_fee,
            "Total Fee Accrual":management_fee+performance_fee,
            "Estimated Post-fee NAV":period_end_nav-management_fee-performance_fee,
            "Method Note":"Illustrative period-end estimate; assumes opening NAV as management-fee base, simple net-flow adjustment and supplied HWM. Confirm fund documents, crystallization, equalization, share-class and tax rules."}


def fund_administration_page() -> None:
    st.title("Institutional Fund Administration Control Center")
    st.caption("Investor register controls · subscription/redemption audit · management and performance fee accrual estimates.")
    st.warning("This is an administrative control and estimation tool, not a transfer-agent, fund-accounting or regulated NAV certification system. No investor data is transmitted externally.")
    st.subheader("1 · Investor registry and capital activity")
    investors_template=pd.DataFrame([{"Investor ID":"INV-001","Investor Name":"Example Investor","Share Class":"CLASS-A","Base Currency":"IDR","Status":"ACTIVE"}])
    activities_template=pd.DataFrame([{"Transaction Ref":"CAP-001","Date":"2026-12-12","Investor ID":"INV-001","Transaction Type":"SUBSCRIPTION","Currency":"IDR","Amount":100000000,"Dealing NAV per Unit":10000,"Units":10000}])
    a,b=st.columns(2)
    with a:
        st.download_button("Investor register template",investors_template.to_csv(index=False).encode(),"ulil_investor_register_template.csv","text/csv")
        investor_file=st.file_uploader("Investor register CSV",type=["csv"],key="fund_investors")
    with b:
        st.download_button("Capital activity template",activities_template.to_csv(index=False).encode(),"ulil_capital_activity_template.csv","text/csv")
        activity_file=st.file_uploader("Subscription / redemption CSV",type=["csv"],key="fund_capital")
    if investor_file and activity_file:
        try:
            audit=audit_capital_activities(pd.read_csv(investor_file),pd.read_csv(activity_file))
            m=st.columns(3)
            m[0].metric("CAPITAL TRANSACTIONS",len(audit))
            m[1].metric("PASSED",int(audit["Control Status"].eq("PASS").sum()))
            m[2].metric("EXCEPTIONS",int(audit["Control Status"].eq("EXCEPTION").sum()))
            st.dataframe(audit,use_container_width=True,hide_index=True)
            st.download_button("Export investor capital audit",audit.to_csv(index=False).encode(),"ulil_fund_capital_activity_audit.csv","text/csv")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
    st.divider()
    st.subheader("2 · Fee accrual estimator")
    c1,c2,c3,c4=st.columns(4)
    with c1:
        start_nav=st.number_input("Period start NAV",min_value=1.0,value=1_000_000_000.0,step=10_000_000.0)
        end_nav=st.number_input("Period end NAV",min_value=0.0,value=1_100_000_000.0,step=10_000_000.0)
    with c2:
        net_flows=st.number_input("Net external flows",value=0.0,step=1_000_000.0)
        days=st.number_input("Accrual days",min_value=1,max_value=366,value=30)
    with c3:
        mgmt=st.number_input("Annual management fee (%)",min_value=0.0,max_value=10.0,value=1.5,step=0.1)/100
        hurdle=st.number_input("Annual hurdle (%)",min_value=0.0,max_value=100.0,value=5.0,step=0.5)/100
    with c4:
        perf=st.number_input("Performance fee (%)",min_value=0.0,max_value=100.0,value=20.0,step=1.0)/100
        hwm=st.number_input("High-water mark NAV",min_value=0.0,value=1_000_000_000.0,step=10_000_000.0)
    try:
        result=calculate_fee_accrual(start_nav,end_nav,net_flows,int(days),mgmt,hurdle,perf,hwm)
        st.dataframe(pd.DataFrame([result]),use_container_width=True,hide_index=True)
        st.download_button("Export fee accrual estimate",pd.DataFrame([result]).to_csv(index=False).encode(),"ulil_fund_fee_accrual_estimate.csv","text/csv")
    except ValueError as exc:
        st.error(str(exc))
    st.caption("Fee calculations are estimates only. They do not implement equalization credits, series accounting, hurdle catch-up, crystallization dates, class-specific expenses or legal/tax treatment.")
