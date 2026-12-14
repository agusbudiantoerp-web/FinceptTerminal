from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st



def _downside_risk_metrics(returns: pd.Series, daily_risk_free: float, annualization: int) -> dict:
    """Historical downside metrics from daily simple returns; losses shown as positive magnitudes."""
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Downside risk inputs must be finite.")
    excess = values - daily_risk_free
    downside = np.minimum(excess, 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(annualization))
    annualized_excess_return = float(np.mean(excess) * annualization)
    sortino = annualized_excess_return / downside_deviation if downside_deviation > 1e-12 else np.nan
    cutoff = float(np.quantile(values, 0.05))
    tail = values[values <= cutoff]
    var_95 = -cutoff * 100.0
    es_95 = -float(np.mean(tail)) * 100.0
    wealth = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(wealth)
    drawdown = wealth / peaks - 1.0
    ulcer = float(np.sqrt(np.mean(np.square(drawdown))) * 100.0)
    return {"Downside Deviation %": downside_deviation * 100.0,
            "Sortino Ratio": float(sortino), "Historical VaR 95% Loss %": var_95,
            "Historical ES 95% Loss %": es_95, "Ulcer Index %": ulcer}


def calculate_strategy_attribution(returns: pd.DataFrame, weights, benchmark: str | None = None,
                                  annualization: int = 252, risk_free_rate: float = 0.0) -> dict:
    """Performance and arithmetic contribution attribution for a fixed-weight strategy portfolio."""
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] < 1:
        raise ValueError("Provide a daily returns DataFrame with at least one strategy.")
    if returns.columns.has_duplicates or any(not str(column).strip() for column in returns.columns):
        raise ValueError("Strategy and benchmark columns must be unique and non-empty.")
    if returns.index.has_duplicates or returns.index.hasnans:
        raise ValueError("Return observations must have unique, non-missing dates or index values.")
    if returns.apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Strategy and benchmark returns cannot contain boolean values.")
    frame=returns.apply(pd.to_numeric,errors="coerce")
    if frame.isna().any().any():
        raise ValueError("Return history must be complete; correct missing or non-numeric observations.")
    if len(frame)<30:
        raise ValueError("At least 30 complete observations and unique strategy columns are required.")
    if (frame<=-1).any().any() or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("All daily simple returns must be finite and greater than -100%.")
    cols=list(frame.columns)
    if benchmark is not None and benchmark not in cols:
        raise ValueError("Selected benchmark is not present in the return dataset.")
    strategies=[c for c in cols if c!=benchmark]
    if not strategies:
        raise ValueError("At least one strategy column is required besides the benchmark.")
    raw_weights=np.asarray(weights,dtype=object)
    if any(isinstance(value, (bool, np.bool_)) for value in raw_weights.reshape(-1)):
        raise ValueError("Strategy weights must be numeric, not boolean.")
    try:
        w=np.asarray(weights,dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Strategy weights must be finite numeric values.") from exc
    weight_total = float(w.sum()) if w.ndim == 1 and np.isfinite(w).all() else np.nan
    if (w.shape!=(len(strategies),) or not np.isfinite(w).all() or (w<0).any()
            or not np.isfinite(weight_total) or weight_total<=0):
        raise ValueError("Strategy weights must be finite, nonnegative, match strategies and have a finite positive total.")
    w=w/weight_total
    if not isinstance(annualization, (int, np.integer)) or isinstance(annualization, (bool, np.bool_)) or annualization not in (250,252,365):
        raise ValueError("Annualization must be 250, 252, or 365.")
    if isinstance(risk_free_rate, (bool, np.bool_)) or not np.isscalar(risk_free_rate):
        raise ValueError("Annual risk-free rate must be a numeric scalar, not boolean.")
    try:
        risk_free_rate = float(risk_free_rate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Annual risk-free rate must be finite.") from exc
    if not np.isfinite(risk_free_rate) or not -0.5<=risk_free_rate<=1:
        raise ValueError("Annual risk-free rate must be between -50% and 100%.")
    strat=frame[strategies]
    port_daily=strat.to_numpy(dtype=float)@w
    if not np.isfinite(port_daily).all() or (port_daily <= -1).any():
        raise ValueError("Weighted portfolio daily returns are outside the supported numeric range.")
    port=pd.Series(port_daily,index=frame.index,name="Strategy Portfolio")
    benchmark_returns=frame[benchmark] if benchmark else None
    rows=[]
    rf_daily=(1+risk_free_rate)**(1/annualization)-1
    for ticker in strategies:
        r=strat[ticker]
        wealth=(1+r).cumprod()
        vol=float(r.std(ddof=1)*np.sqrt(annualization))
        sharpe=float((r.mean()-rf_daily)*annualization/vol) if vol>1e-12 else np.nan
        cagr=float(wealth.iloc[-1]**(annualization/len(r))-1) if wealth.iloc[-1]>0 else -1.0
        dd=wealth/wealth.cummax()-1
        row={"Strategy":ticker,"Weight %":w[strategies.index(ticker)]*100,
             "Total Return %":(wealth.iloc[-1]-1)*100,"CAGR %":cagr*100,
             "Annualized Volatility %":vol*100,"Sharpe":sharpe,
             "Max Drawdown %":float(dd.min())*100,"Hit Rate %":float((r>0).mean())*100,
             "Best Day %":float(r.max())*100,"Worst Day %":float(r.min())*100}
        if benchmark_returns is not None:
            active=r-benchmark_returns
            tracking=float(active.std(ddof=1)*np.sqrt(annualization))
            bvar=float(benchmark_returns.var(ddof=1))
            beta=float(r.cov(benchmark_returns)/bvar) if bvar>1e-15 else np.nan
            alpha=float((r.mean()-rf_daily-beta*(benchmark_returns.mean()-rf_daily))*annualization) if np.isfinite(beta) else np.nan
            row.update({"Active Return %":float(((1+r).prod()/(1+benchmark_returns).prod()-1)*100),
                        "Tracking Error %":tracking*100,
                        "Information Ratio":float(active.mean()*annualization/tracking) if tracking>1e-12 else np.nan,
                        "Beta":beta,"Annualized Alpha %":alpha*100 if np.isfinite(alpha) else np.nan})
        row.update(_downside_risk_metrics(r, rf_daily, annualization))
        row["Calmar Ratio"] = cagr / abs(float(dd.min())) if abs(float(dd.min())) > 1e-12 else np.nan
        rows.append(row)
    contribution_daily=strat.mul(w,axis=1)
    arithmetic_contrib=contribution_daily.sum()
    portfolio_wealth=(1+port).cumprod()
    portfolio_dd=portfolio_wealth/portfolio_wealth.cummax()-1
    portfolio_vol=float(port.std(ddof=1)*np.sqrt(annualization))
    portfolio_sharpe=float((port.mean()-rf_daily)*annualization/portfolio_vol) if portfolio_vol>1e-12 else np.nan
    portfolio_cagr=float(portfolio_wealth.iloc[-1]**(annualization/len(port))-1) if portfolio_wealth.iloc[-1]>0 else -1.0
    contribution=pd.DataFrame({"Strategy":strategies,"Weight %":w*100,
                               "Standalone Return %":[((1+strat[c]).prod()-1)*100 for c in strategies],
                               "Arithmetic Contribution %":arithmetic_contrib.to_numpy()*100})
    total_contrib=float(contribution["Arithmetic Contribution %"].sum())
    contribution["Contribution Share %"]=np.where(abs(total_contrib)>1e-12,
        contribution["Arithmetic Contribution %"]/total_contrib*100,np.nan)
    contribution["Contribution Reconciliation Difference pp"]=total_contrib-(port.sum()*100)
    portfolio={"Total Return %":float((portfolio_wealth.iloc[-1]-1)*100),
               "CAGR %":portfolio_cagr*100,"Annualized Volatility %":portfolio_vol*100,
               "Sharpe":portfolio_sharpe,"Max Drawdown %":float(portfolio_dd.min())*100,
               "Hit Rate %":float((port>0).mean()*100)}
    portfolio.update(_downside_risk_metrics(port, rf_daily, annualization))
    portfolio["Calmar Ratio"] = portfolio_cagr / abs(float(portfolio_dd.min())) if abs(float(portfolio_dd.min())) > 1e-12 else np.nan
    if benchmark_returns is not None:
        active=port-benchmark_returns
        tracking=float(active.std(ddof=1)*np.sqrt(annualization))
        bvar=float(benchmark_returns.var(ddof=1))
        beta=float(port.cov(benchmark_returns)/bvar) if bvar>1e-15 else np.nan
        portfolio.update({"Benchmark Total Return %":float(((1+benchmark_returns).prod()-1)*100),
                          "Active Return %":float(((1+port).prod()/(1+benchmark_returns).prod()-1)*100),
                          "Tracking Error %":tracking*100,
                          "Information Ratio":float(active.mean()*annualization/tracking) if tracking>1e-12 else np.nan,
                          "Beta":beta,
                          "Annualized Alpha %":float((port.mean()-rf_daily-beta*(benchmark_returns.mean()-rf_daily))*annualization*100) if np.isfinite(beta) else np.nan})
    numeric_outputs = [
        portfolio_wealth.to_numpy(dtype=float), portfolio_dd.to_numpy(dtype=float),
        np.asarray([portfolio_vol, portfolio_sharpe, portfolio_cagr], dtype=float),
        contribution.select_dtypes(include=[np.number]).to_numpy(dtype=float),
    ]
    if any(np.isinf(values).any() for values in numeric_outputs):
        raise ValueError("Strategy attribution calculations overflowed; review return history and weight scales.")
    for row in rows:
        row_values = [value for value in row.values() if isinstance(value, (int, float, np.integer, np.floating))]
        if row_values and np.isinf(np.asarray(row_values, dtype=float)).any():
            raise ValueError("Strategy-level performance metrics contain non-finite values.")
    daily=pd.DataFrame({"Portfolio Return":port,"Portfolio Equity":portfolio_wealth,"Drawdown":portfolio_dd})
    rolling = pd.DataFrame(index=frame.index)
    rolling["Rolling Volatility %"] = port.rolling(63, min_periods=20).std(ddof=1) * np.sqrt(annualization) * 100
    rolling["Rolling Sharpe"] = ((port - rf_daily).rolling(63, min_periods=20).mean() * annualization /
                                  (port.rolling(63, min_periods=20).std(ddof=1) * np.sqrt(annualization))).replace([np.inf,-np.inf],np.nan)
    if benchmark_returns is not None:
        rolling["Rolling Tracking Error %"] = (port-benchmark_returns).rolling(63, min_periods=20).std(ddof=1) * np.sqrt(annualization) * 100
    daily = daily.join(rolling)
    for ticker in strategies:
        daily[f"{ticker} Contribution"]=contribution_daily[ticker]
    return {"strategy_metrics":pd.DataFrame(rows),"contribution":contribution,
            "portfolio_metrics":portfolio,"daily":daily,"rolling_metrics":rolling.reset_index(names="Date"),"strategies":strategies,
            "benchmark":benchmark,"observations":len(frame),"annualization":annualization}


def strategy_attribution_page():
    st.title("STRATEGY PERFORMANCE ATTRIBUTION")
    st.caption("Institutional-style multi-strategy performance, benchmark-relative analytics and arithmetic contribution reconciliation.")
    upload=st.file_uploader("Daily strategy returns CSV (Date + strategy columns + optional benchmark)",type=["csv"],key="ulil_strategy_attr")
    if upload is None:
        st.info("Upload aligned daily decimal returns. Example columns: Date, Momentum, MeanReversion, Trend, SPY.")
        return
    try:
        raw=pd.read_csv(upload)
        if "Date" not in raw:
            raise ValueError("CSV must contain Date.")
        raw["Date"]=pd.to_datetime(raw["Date"],errors="coerce")
        if raw["Date"].isna().any() or raw["Date"].duplicated().any():
            raise ValueError("Dates must be valid and unique.")
        frame=raw.set_index("Date").sort_index()
        frame.columns=[str(c).strip().upper() for c in frame.columns]
        if frame.columns.has_duplicates:
            raise ValueError("Column names must be unique.")
        if st.checkbox("Returns are entered as percentages",key="ulil_attr_pct"):
            frame=frame/100
        benchmark_choice=st.selectbox("Benchmark column (optional)",["None"]+list(frame.columns),key="ulil_attr_benchmark")
        benchmark=None if benchmark_choice=="None" else benchmark_choice
        strategies=[c for c in frame.columns if c!=benchmark]
        if not strategies:
            raise ValueError("Add at least one strategy column.")
        st.subheader("Strategy allocation weights")
        defaults=np.repeat(100/len(strategies),len(strategies))
        weights=[]
        cols=st.columns(min(4,len(strategies)))
        for i,name in enumerate(strategies):
            with cols[i%len(cols)]:
                weights.append(st.number_input(f"{name} weight %",0.0,100.0,float(defaults[i]),1.0,key=f"ulil_attr_w_{name}")/100)
        c1,c2=st.columns(2)
        with c1: annualization=st.selectbox("Annualization", [252,250,365],index=0,key="ulil_attr_ann")
        with c2: rf=st.number_input("Annual risk-free rate %",-50.0,100.0,0.0,0.25,key="ulil_attr_rf")/100
        st.caption(f"Entered strategy weights total {sum(weights)*100:.2f}%; weights are normalized.")
        if st.button("CALCULATE STRATEGY ATTRIBUTION",type="primary",use_container_width=True):
            try:
                result=calculate_strategy_attribution(frame,weights,benchmark,annualization,rf)
                st.session_state["ulil_attr_result"]=result
                st.session_state["ulil_attr_columns"]=list(frame.columns)
            except (ValueError,TypeError) as exc:
                st.error(str(exc))
        result=st.session_state.get("ulil_attr_result")
        if result and st.session_state.get("ulil_attr_columns")==list(frame.columns):
            st.subheader("Portfolio-level performance")
            metrics=result["portfolio_metrics"]
            cols=st.columns(3)
            for i,(label,value) in enumerate(metrics.items()):
                if pd.notna(value):
                    suffix="%" if "%" in label else ""
                    cols[i%3].metric(label,f"{value:.2f}{suffix}")
            st.subheader("Strategy-level performance")
            st.dataframe(result["strategy_metrics"],use_container_width=True,hide_index=True)
            st.subheader("Arithmetic contribution attribution")
            st.dataframe(result["contribution"],use_container_width=True,hide_index=True)
            chart=result["contribution"][["Strategy","Arithmetic Contribution %"]]
            st.plotly_chart(px.bar(chart,x="Strategy",y="Arithmetic Contribution %",title="Strategy arithmetic contribution"),use_container_width=True)
            st.plotly_chart(px.line(result["daily"],y="Portfolio Equity",title="Multi-strategy portfolio equity curve"),use_container_width=True)
            st.plotly_chart(px.area(result["daily"],y="Drawdown",title="Portfolio drawdown"),use_container_width=True)
            st.subheader("Rolling 63-day risk diagnostics")
            rolling_cols = [c for c in ["Rolling Volatility %","Rolling Sharpe","Rolling Tracking Error %"] if c in result["rolling_metrics"]]
            st.plotly_chart(px.line(result["rolling_metrics"],x="Date",y=rolling_cols,title="Rolling 63-day risk and active-risk metrics"),use_container_width=True)
            st.download_button("EXPORT ROLLING RISK CSV",result["rolling_metrics"].to_csv(index=False).encode(),"ulil_strategy_rolling_risk.csv","text/csv")
            st.download_button("EXPORT STRATEGY METRICS CSV",result["strategy_metrics"].to_csv(index=False).encode(),"ulil_strategy_metrics.csv","text/csv")
            st.download_button("EXPORT CONTRIBUTION ATTRIBUTION CSV",result["contribution"].to_csv(index=False).encode(),"ulil_strategy_attribution.csv","text/csv")
            st.download_button("EXPORT DAILY PORTFOLIO CSV",result["daily"].to_csv(index=True).encode(),"ulil_strategy_daily_performance.csv","text/csv")
            st.caption("Contribution is arithmetic daily weighted-return attribution and reconciles to the sum of portfolio daily returns, not geometrically linked multi-period attribution. Fixed weights are applied daily without rebalancing costs. Alpha and beta are simple OLS-style estimates; no factor model, taxes, capacity, execution costs or live broker integration.")
    except (ValueError,TypeError,pd.errors.ParserError) as exc:
        st.error(str(exc))
