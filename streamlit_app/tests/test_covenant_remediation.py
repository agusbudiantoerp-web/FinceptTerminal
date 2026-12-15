import pandas as pd
import pytest
from covenant_remediation import build_covenant_remediation_register

def inputs():
    f=pd.DataFrame([{"Facility ID":"F1","Entity":"Entity A","Currency":"USD"}])
    c=pd.DataFrame([
    {"Case ID":"C1","Facility ID":"F1","Covenant ID":"LEV","Breach Date":"2026-12-01","Original Cure Deadline":"2026-12-20","Severity":"HIGH","Responsible Owner":"Treasury","Case Status":"OPEN"},
    {"Case ID":"C2","Facility ID":"F1","Covenant ID":"ICR","Breach Date":"2026-11-01","Original Cure Deadline":"2026-11-30","Severity":"CRITICAL","Responsible Owner":"Finance","Case Status":"OPEN"}])
    a=pd.DataFrame([{"Action ID":"A1","Case ID":"C2","Action Date":"2026-11-20","Action Type":"CURE","Description":"Capital injection","Cost":5000,"Status":"VERIFIED","Evidence Reference":"DOC-1"}])
    w=pd.DataFrame([{"Waiver ID":"W1","Case ID":"C1","Request Date":"2026-12-10","Requested Extension Days":15,"Decision Date":"2026-12-12","Decision":"APPROVED","Approved Extension Days":10,"Approver":"Agent Bank","Conditions":"Weekly reporting","Evidence Reference":"WAIVER-1"}])
    return f,c,a,w

def test_approved_waiver_and_verified_cure():
    f,c,a,w=inputs(); r=build_covenant_remediation_register(c,f,a,w,"2026-12-16"); d=r["case_register"].set_index("Case ID")
    assert d.loc["C1","Effective Cure Deadline"]==pd.Timestamp("2026-12-30")
    assert d.loc["C1","Remediation Status"]=="DUE WITHIN 7 DAYS"
    assert d.loc["C2","Remediation Status"]=="CURE VERIFIED"

def test_pending_waiver_does_not_extend_deadline():
    f,c,a,w=inputs(); w.loc[0,"Decision"]="PENDING"; w.loc[0,"Decision Date"]=""; w.loc[0,"Approved Extension Days"]=0; w.loc[0,"Approver"]=""
    r=build_covenant_remediation_register(c,f,a,w,"2026-12-25"); d=r["case_register"].set_index("Case ID").loc["C1"]
    assert d["Effective Cure Deadline"]==pd.Timestamp("2026-12-20")
    assert d["Remediation Status"]=="WAIVER PENDING"

def test_unknown_case_action_rejected():
    f,c,a,w=inputs(); a.loc[0,"Case ID"]="UNKNOWN"
    with pytest.raises(ValueError,match="unknown case"): build_covenant_remediation_register(c,f,a,w)

def test_duplicate_case_id_rejected():
    f,c,a,w=inputs(); c.loc[1,"Case ID"]="C1"
    with pytest.raises(ValueError,match="Case ID must be unique"): build_covenant_remediation_register(c,f,a,w)

def test_approved_waiver_requires_approver():
    f,c,a,w=inputs(); w.loc[0,"Approver"]=""
    with pytest.raises(ValueError,match="Decision Date and Approver"): build_covenant_remediation_register(c,f,a,w)
