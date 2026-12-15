from __future__ import annotations
import pandas as pd
import streamlit as st
from intercompany_debt_service import FIELDS, build_intercompany_debt_service

def intercompany_debt_service_page():
    st.title("Intercompany Debt Service & Amortization Forecast")
    st.caption("Forecasts contractual principal and interest installments from explicit facility-level inputs. This is a planning schedule, not a payment instruction.")
    sample=pd.DataFrame([["ICL-001","ENTITY-A","ENTITY-B","IDR","AGR-001","2026-12-01","2027-12-01","2027-01-01",12000000000,8.0,3,"EQUAL_PRINCIPAL","ACT/365","ACTIVE"]],columns=FIELDS)
    st.download_button("Download facility template",sample.to_csv(index=False).encode("utf-8"),"intercompany_debt_service_template.csv","text/csv")
    upload=st.file_uploader("Upload facility register",type=["csv"],key="ic_debt_service_upload")
    data=pd.read_csv(upload) if upload else sample
    try: result=build_intercompany_debt_service(data)
    except Exception as exc: st.error(str(exc)); return
    m=result["metrics"]; a,b,c,d=st.columns(4)
    a.metric("Active facilities",m["facilities"]); b.metric("Installments",m["installments"])
    c.metric("Principal due",f'{m["principal_due"]:,.2f}'); d.metric("Interest due",f'{m["interest_due"]:,.2f}')
    st.metric("Total forecast debt service",f'{m["debt_service"]:,.2f}')
    t1,t2=st.tabs(["Installment schedule","Entity / lender summary"])
    with t1: st.dataframe(result["detail"],use_container_width=True,hide_index=True)
    with t2: st.dataframe(result["summary"],use_container_width=True,hide_index=True)
    st.download_button("Export debt service schedule",result["detail"].to_csv(index=False).encode("utf-8"),"intercompany_debt_service_forecast.csv","text/csv")
    st.info("Forecast assumes no unrecorded prepayment, refinancing, default, rate reset or fee. Interest uses simple ACT/360 or ACT/365 on the supplied opening balance and rate. Verify contractual schedules before use.")
