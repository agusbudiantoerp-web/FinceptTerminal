from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from multi_period_brinson import multi_period_brinson_fachler

REQUIRED=["Date","Sector","Portfolio Weight","Portfolio Return","Benchmark Weight","Benchmark Return"]

def validate_brinson_input(frame: pd.DataFrame, weight_tolerance: float=0.005) -> pd.DataFrame:
    if frame is None or not set(REQUIRED).issubset(frame.columns):
        raise ValueError("CSV must contain: "+", ".join(REQUIRED))
    x=frame[REQUIRED].copy()
    x["Date"]=pd.to_datetime(x["Date"],errors="coerce",utc=True)
    x["Sector"]=x["Sector"].fillna("").astype(str).str.strip()
    for c in REQUIRED[2:]:
        x[c]=pd.to_numeric(x[c],errors="coerce")
    if x.empty or x["Date"].isna().any() or x["Sector"].eq("").any():
        raise ValueError("Dataset must have valid dates and non-empty sectors.")
    numeric=x[REQUIRED[2:]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Weights and returns must be finite numbers.")
    if x.duplicated(["Date","Sector"]).any():
        raise ValueError("Each date-sector combination must be unique.")
    for c in ["Portfolio Weight","Benchmark Weight"]:
        if ((x[c]<0)|(x[c]>1)).any():
            raise ValueError(f"{c} must be between 0 and 1.")
    for c in ["Portfolio Return","Benchmark Return"]:
        if (x[c]<=-1).any():
            raise ValueError(f"{c} must be greater than -100%.")
    sums=x.groupby("Date")[["Portfolio Weight","Benchmark Weight"]].sum()
    if not np.allclose(sums.to_numpy(),1.0,atol=weight_tolerance,rtol=0):
        raise ValueError(f"Portfolio and benchmark sector weights must each sum to 100% per date (tolerance {weight_tolerance*100:.2f}%).")
    return x.sort_values(["Date","Sector"],kind="stable").reset_index(drop=True)

def brinson_fachler_attribution(frame: pd.DataFrame, weight_tolerance: float=0.005) -> dict:
    x=validate_brinson_input(frame,weight_tolerance)
    rows=[]
    for dt,g in x.groupby("Date",sort=True):
        rp=float((g["Portfolio Weight"]*g["Portfolio Return"]).sum())
        rb=float((g["Benchmark Weight"]*g["Benchmark Return"]).sum())
        z=g.copy()
        z["Allocation Effect"]=(z["Portfolio Weight"]-z["Benchmark Weight"])*(z["Benchmark Return"]-rb)
        z["Selection Effect"]=z["Benchmark Weight"]*(z["Portfolio Return"]-z["Benchmark Return"])
        z["Interaction Effect"]=(z["Portfolio Weight"]-z["Benchmark Weight"])*(z["Portfolio Return"]-z["Benchmark Return"])
        z["Active Contribution"]=z["Allocation Effect"]+z["Selection Effect"]+z["Interaction Effect"]
        z["Portfolio Sector Contribution"]=z["Portfolio Weight"]*z["Portfolio Return"]
        z["Benchmark Sector Contribution"]=z["Benchmark Weight"]*z["Benchmark Return"]
        z["Portfolio Period Return"]=rp
        z["Benchmark Period Return"]=rb
        z["Active Period Return"]=rp-rb
        if not np.isclose(z["Active Contribution"].sum(),rp-rb,atol=1e-10,rtol=1e-8):
            raise ValueError(f"Brinson attribution failed to reconcile on {dt.date()}.")
        rows.extend(z.to_dict("records"))
    detail=pd.DataFrame(rows)
    period=detail.groupby("Date",as_index=False).agg(
        Portfolio_Return=("Portfolio Period Return","first"),
        Benchmark_Return=("Benchmark Period Return","first"),
        Active_Return=("Active Period Return","first"),
        Allocation_Effect=("Allocation Effect","sum"),
        Selection_Effect=("Selection Effect","sum"),
        Interaction_Effect=("Interaction Effect","sum"),
        Attributed_Active=("Active Contribution","sum"))
    period["Reconciliation Difference"]=period["Active_Return"]-period["Attributed_Active"]
    period["Portfolio Wealth"]=(1+period["Portfolio_Return"]).cumprod()
    period["Benchmark Wealth"]=(1+period["Benchmark_Return"]).cumprod()
    period["Portfolio Drawdown"]=period["Portfolio Wealth"]/period["Portfolio Wealth"].cummax()-1
    period["Benchmark Drawdown"]=period["Benchmark Wealth"]/period["Benchmark Wealth"].cummax()-1
    sector=detail.groupby("Sector",as_index=False).agg(
        Average_Portfolio_Weight=("Portfolio Weight","mean"),
        Average_Benchmark_Weight=("Benchmark Weight","mean"),
        Allocation_Effect=("Allocation Effect","sum"),
        Selection_Effect=("Selection Effect","sum"),
        Interaction_Effect=("Interaction Effect","sum"),
        Total_Active_Contribution=("Active Contribution","sum"))
    sector=sector.sort_values("Total_Active_Contribution",ascending=False).reset_index(drop=True)
    portfolio_cumulative=float(period["Portfolio_Wealth"].iloc[-1]-1)
    benchmark_cumulative=float(period["Benchmark_Wealth"].iloc[-1]-1)
    active_cumulative=float((1+portfolio_cumulative)/(1+benchmark_cumulative)-1) if benchmark_cumulative>-1 else np.nan
    arithmetic_effects={k:float(period[k].sum()) for k in ["Allocation_Effect","Selection_Effect","Interaction_Effect"]}
    arithmetic_total=sum(arithmetic_effects.values())
    summary={
        "Observations":int(len(period)),
        "Portfolio Cumulative Return":portfolio_cumulative,
        "Benchmark Cumulative Return":benchmark_cumulative,
        "Geometric Active Return":active_cumulative,
        "Arithmetic Sum of Period Active Returns":float(period["Active_Return"].sum()),
        "Arithmetic Allocation Effect":arithmetic_effects["Allocation_Effect"],
        "Arithmetic Selection Effect":arithmetic_effects["Selection_Effect"],
        "Arithmetic Interaction Effect":arithmetic_effects["Interaction_Effect"],
        "Arithmetic Attribution Total":arithmetic_total,
        "Geometric vs Arithmetic Linking Residual":active_cumulative-arithmetic_total,
        "Max Portfolio Drawdown":float(period["Portfolio_Drawdown"].min()),
        "Max Benchmark Drawdown":float(period["Benchmark_Drawdown"].min()),
        "Max Period Reconciliation Error":float(period["Reconciliation Difference"].abs().max()),
    }
    return {"detail":detail,"period":period,"sector":sector,"summary":summary}

def _multi_period_brinson_panel():
    with st.expander("MULTI-PERIOD CARINO-LINKED ATTRIBUTION", expanded=True):
        st.caption("Geometrically link allocation, selection and interaction effects across periods. Required columns: Period, Sector, Portfolio Weight, Portfolio Return, Benchmark Weight, Benchmark Return. Weights and returns are decimals.")
        template = pd.DataFrame(columns=[
            "Period", "Sector", "Portfolio Weight", "Portfolio Return",
            "Benchmark Weight", "Benchmark Return",
        ])
        st.download_button(
            "DOWNLOAD MULTI-PERIOD TEMPLATE",
            template.to_csv(index=False).encode(),
            "ulil_multi_period_brinson_template.csv",
            "text/csv",
            key="ulil_multi_period_brinson_template",
        )
        upload = st.file_uploader(
            "Upload multi-period sector attribution CSV",
            type=["csv"],
            key="ulil_multi_period_brinson_upload",
        )
        if upload is None:
            return
        try:
            result = multi_period_brinson_fachler(pd.read_csv(upload))
        except (ValueError, KeyError, pd.errors.ParserError, RuntimeError) as exc:
            st.error(f"Multi-period attribution validation failed: {exc}")
            return
        summary = result["summary"]
        cols = st.columns(4)
        cols[0].metric("PORTFOLIO CUMULATIVE", f'{summary["Portfolio Cumulative Return"]:.2%}')
        cols[1].metric("BENCHMARK CUMULATIVE", f'{summary["Benchmark Cumulative Return"]:.2%}')
        cols[2].metric("GEOMETRIC ACTIVE", f'{summary["Cumulative Active Return"]:.2%}')
        cols[3].metric("LINKED ATTRIBUTION", f'{summary["Linked Total Attribution"]:.2%}')
        st.dataframe(pd.DataFrame([summary]), use_container_width=True, hide_index=True)
        st.subheader("Carino-linked attribution by period")
        st.dataframe(result["periods"], use_container_width=True, hide_index=True)
        st.subheader("Carino-linked attribution by sector and period")
        st.dataframe(result["sector_effects"], use_container_width=True, hide_index=True)
        st.download_button(
            "EXPORT LINKED PERIOD ATTRIBUTION",
            result["periods"].to_csv(index=False).encode(),
            "ulil_multi_period_brinson_periods.csv",
            "text/csv",
            key="ulil_multi_period_brinson_period_export",
        )
        st.download_button(
            "EXPORT LINKED SECTOR AUDIT",
            result["sector_effects"].to_csv(index=False).encode(),
            "ulil_multi_period_brinson_sector_audit.csv",
            "text/csv",
            key="ulil_multi_period_brinson_sector_export",
        )
        st.caption("Carino linking reconciles linked allocation, selection and interaction effects to compounded geometric active return. It does not infer sector classifications or missing portfolio/benchmark inputs.")


def brinson_attribution_page():
    st.title("INSTITUTIONAL BRINSON-FACHLER BENCHMARK ATTRIBUTION")
    st.caption("Sector allocation · security/sector selection · interaction · period reconciliation · portfolio/benchmark wealth and drawdown.")
    _multi_period_brinson_panel()
    st.info("Upload period-level portfolio and benchmark sector weights and returns. Returns must be decimals (0.02 = 2%). This engine does not infer benchmark constituents or sector classifications.")
    template=pd.DataFrame(columns=REQUIRED)
    st.download_button("DOWNLOAD BRINSON CSV TEMPLATE",template.to_csv(index=False).encode(),"ulil_brinson_fachler_template.csv","text/csv")
    up=st.file_uploader("Upload portfolio/benchmark sector attribution CSV",type=["csv"],key="ulil_brinson_upload")
    tol=st.number_input("Weight reconciliation tolerance (percentage points)",min_value=0.0,max_value=2.0,value=0.5,step=0.1)/100
    if up is None:
        st.caption("Required: Date, Sector, Portfolio Weight, Portfolio Return, Benchmark Weight, Benchmark Return.")
        return
    try:
        result=brinson_fachler_attribution(pd.read_csv(up),tol)
    except (ValueError,KeyError,pd.errors.ParserError) as exc:
        st.error(str(exc)); return
    m=result["summary"]
    a,b,c,d=st.columns(4)
    a.metric("PORTFOLIO RETURN",f'{m["Portfolio Cumulative Return"]:.2%}')
    b.metric("BENCHMARK RETURN",f'{m["Benchmark Cumulative Return"]:.2%}')
    c.metric("GEOMETRIC ACTIVE RETURN",f'{m["Geometric Active Return"]:.2%}')
    d.metric("ATTRIBUTION PERIODS",str(m["Observations"]))
    st.subheader("Attribution control summary")
    st.dataframe(pd.DataFrame([m]),use_container_width=True,hide_index=True)
    st.subheader("Sector allocation, selection & interaction")
    st.dataframe(result["sector"],use_container_width=True,hide_index=True)
    st.subheader("Period-by-period reconciliation")
    st.dataframe(result["period"],use_container_width=True,hide_index=True)
    st.subheader("Portfolio vs benchmark wealth")
    st.line_chart(result["period"].set_index("Date")[["Portfolio Wealth","Benchmark Wealth"]])
    st.subheader("Sector active contribution")
    st.bar_chart(result["sector"].set_index("Sector")["Total_Active_Contribution"])
    st.subheader("Detailed Brinson-Fachler calculations")
    st.dataframe(result["detail"],use_container_width=True,hide_index=True)
    st.download_button("EXPORT SECTOR ATTRIBUTION CSV",result["sector"].to_csv(index=False).encode(),"ulil_brinson_sector_attribution.csv","text/csv")
    st.download_button("EXPORT PERIOD ATTRIBUTION CSV",result["period"].to_csv(index=False).encode(),"ulil_brinson_period_attribution.csv","text/csv")
    st.download_button("EXPORT FULL ATTRIBUTION AUDIT CSV",result["detail"].to_csv(index=False).encode(),"ulil_brinson_full_audit.csv","text/csv")
    st.caption("Brinson-Fachler effects reconcile exactly to arithmetic active return within each period. Cross-period sums are arithmetic attribution, not geometrically linked attribution; the displayed linking residual makes the difference to compounded geometric active return explicit. Results depend on user-supplied sector mapping, weights, benchmark and returns.")
