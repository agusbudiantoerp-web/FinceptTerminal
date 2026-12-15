from __future__ import annotations
import pandas as pd
import streamlit as st
from covenant_remediation import CASE_FIELDS,ACTION_FIELDS,WAIVER_FIELDS,build_covenant_remediation_register

def covenant_remediation_page():
    st.title("Covenant Cure, Waiver & Remediation Control")
    st.caption("Tracks breach cases, contractual cure deadlines, approved waiver extensions, remediation actions and evidence. Only formally approved waivers change the modeled deadline.")
    ff=["Facility ID","Entity","Currency"]
    with st.expander("Download CSV templates"):
        for label,fields,name,key in [("Facility reference",ff,"covenant_facilities_template.csv","cure_ft"),("Breach cases",CASE_FIELDS,"covenant_cases_template.csv","cure_ct"),("Remediation actions",ACTION_FIELDS,"covenant_actions_template.csv","cure_at"),("Waiver requests",WAIVER_FIELDS,"covenant_waivers_template.csv","cure_wt")]:
            st.download_button(label,pd.DataFrame(columns=fields).to_csv(index=False),name,key=key)
    x,y=st.columns(2)
    facility=x.file_uploader("Facility reference",type="csv",key="cure_f")
    cases=y.file_uploader("Covenant breach cases",type="csv",key="cure_c")
    x,y=st.columns(2)
    actions=x.file_uploader("Remediation actions (optional)",type="csv",key="cure_a")
    waivers=y.file_uploader("Waiver requests (optional)",type="csv",key="cure_w")
    as_of=st.date_input("Control as-of date",value=pd.Timestamp.now().date(),key="cure_date")
    if not facility or not cases:
        st.info("Upload facility reference and covenant breach cases to start."); return
    try:
        r=build_covenant_remediation_register(pd.read_csv(cases),pd.read_csv(facility),pd.read_csv(actions) if actions else None,pd.read_csv(waivers) if waivers else None,as_of)
    except Exception as exc:
        st.error(f"Validation failed: {exc}"); return
    d=r["case_register"]
    a,b,c,e=st.columns(4)
    a.metric("Tracked cases",len(d)); b.metric("Overdue",int((d["Remediation Status"]=="OVERDUE").sum())); c.metric("Waiver pending",int(d["Pending Waiver"].sum())); e.metric("Verified cures",int(d["Verified Cure"].sum()))
    tabs=st.tabs(["Case register","Exceptions","Actions","Waivers","Summary & exports"])
    with tabs[0]: st.dataframe(r["case_register"],use_container_width=True,hide_index=True)
    with tabs[1]: st.dataframe(r["exceptions"],use_container_width=True,hide_index=True)
    with tabs[2]: st.dataframe(r["actions"],use_container_width=True,hide_index=True)
    with tabs[3]: st.dataframe(r["waivers"],use_container_width=True,hide_index=True)
    with tabs[4]:
        st.dataframe(r["summary"],use_container_width=True,hide_index=True)
        for key,frame in r.items(): st.download_button(f"Export {key}",frame.to_csv(index=False),f"covenant_remediation_{key}.csv",key=f"cure_export_{key}")
    st.warning("Workflow and evidence tracker only; not a legal interpretation or authenticated lender approval. Only explicitly verified actions close a case.")
