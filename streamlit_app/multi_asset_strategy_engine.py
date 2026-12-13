from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


STRATEGIES=["Momentum","Moving Average Crossover","RSI Mean Reversion","MACD Crossover","Bollinger Breakout","Donchian Breakout","Buy & Hold"]


def _rsi(close: pd.Series, period: int=14) -> pd.Series:
    delta=close.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/period,adjust=False,min_periods=period).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/period,adjust=False,min_periods=period).mean()
    rs=gain/loss.replace(0,np.nan)
    return (100-100/(1+rs)).fillna(50)


def build_asset_signal(prices: pd.Series, strategy: str, lookback: int=20,
                       short_window: int=10, long_window: int=50,
                       rsi_period: int=14, rsi_entry: float=30,
                       rsi_exit: float=55, allow_short: bool=False) -> pd.Series:
    close=pd.to_numeric(prices,errors="coerce").replace([np.inf,-np.inf],np.nan)
    if close.isna().any() or (close<=0).any() or len(close)<max(60,long_window+5):
        raise ValueError("Each asset needs at least 60 aligned positive daily prices.")
    if not 2<=lookback<=252 or not 2<=short_window<long_window<=252:
        raise ValueError("Invalid momentum or moving-average lookback.")
    if not 2<=rsi_period<=100 or not 1<=rsi_entry<rsi_exit<=99:
        raise ValueError("Invalid RSI parameters.")
    if strategy=="Momentum":
        raw=np.sign(close.pct_change(lookback))
        signal=raw if allow_short else (raw>0).astype(float)
    elif strategy=="Moving Average Crossover":
        fast=close.rolling(short_window,min_periods=short_window).mean()
        slow=close.rolling(long_window,min_periods=long_window).mean()
        raw=np.sign(fast-slow)
        signal=raw if allow_short else (raw>0).astype(float)
    elif strategy=="RSI Mean Reversion":
        rsi=_rsi(close,rsi_period)
        signal=pd.Series(np.nan,index=close.index,dtype=float)
        signal[rsi<=rsi_entry]=1.0
        signal[rsi>=rsi_exit]=0.0
        signal=signal.ffill().fillna(0.0)
        if allow_short:
            signal[rsi>=rsi_exit]=-1.0
    elif strategy=="MACD Crossover":
        if short_window >= long_window:
            raise ValueError("MACD fast window must be smaller than slow window.")
        fast=close.ewm(span=short_window,adjust=False,min_periods=short_window).mean()
        slow=close.ewm(span=long_window,adjust=False,min_periods=long_window).mean()
        macd=fast-slow
        signal_line=macd.ewm(span=lookback,adjust=False,min_periods=lookback).mean()
        raw=np.sign(macd-signal_line)
        signal=raw if allow_short else (raw>0).astype(float)
    elif strategy=="Bollinger Breakout":
        mid=close.rolling(long_window,min_periods=long_window).mean()
        std=close.rolling(long_window,min_periods=long_window).std(ddof=0)
        upper=mid+2.0*std
        lower=mid-2.0*std
        raw=pd.Series(0.0,index=close.index)
        raw[close>upper]=1.0
        raw[close<lower]=-1.0
        signal=raw if allow_short else (raw>0).astype(float)
    elif strategy=="Donchian Breakout":
        prior_high=close.shift(1).rolling(long_window,min_periods=long_window).max()
        prior_low=close.shift(1).rolling(long_window,min_periods=long_window).min()
        raw=pd.Series(0.0,index=close.index)
        raw[close>prior_high]=1.0
        raw[close<prior_low]=-1.0
        signal=raw if allow_short else (raw>0).astype(float)
    elif strategy=="Buy & Hold":
        signal=pd.Series(1.0,index=close.index)
    else:
        raise ValueError("Unsupported asset strategy.")
    return signal.astype(float)


def run_multi_asset_strategy(prices: pd.DataFrame, allocations: dict[str,float],
                             strategies: dict[str,str], benchmark: str|None=None,
                             rebalance: str="Monthly", allow_short: bool=False,
                             cost_bps: float=10, annualization: int=252,
                             initial_capital: float=100_000_000,
                             lookback: int=20, short_window: int=10,
                             long_window: int=50, rsi_period: int=14,
                             rsi_entry: float=30, rsi_exit: float=55) -> dict:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("Price input must be a non-empty DataFrame.")
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.hasnans:
        raise ValueError("Price index must contain valid timestamps.")
    if prices.index.has_duplicates:
        raise ValueError("Price timestamps must be unique.")
    if not isinstance(allocations, dict) or not isinstance(strategies, dict):
        raise ValueError("Allocations and strategies must be mappings.")
    if not isinstance(allow_short, (bool, np.bool_)):
        raise ValueError("Allow-short setting must be boolean.")
    if (not isinstance(annualization, (int, np.integer))
            or isinstance(annualization, (bool, np.bool_))
            or annualization not in (250, 252, 365)):
        raise ValueError("Annualization must be integer 250, 252, or 365.")
    if (not np.isfinite([cost_bps, initial_capital]).all()
            or not 0 <= cost_bps <= 500 or initial_capital <= 0):
        raise ValueError("Transaction costs must be 0–500 bps and capital must be finite and positive.")
    if rebalance not in ("Daily","Weekly","Monthly","Quarterly"):
        raise ValueError("Unsupported rebalance frequency.")
    frame=prices.copy().sort_index()
    frame=frame.apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    if frame.columns.has_duplicates or len(frame.columns)<2:
        raise ValueError("Provide at least two unique price columns.")
    if benchmark is not None and benchmark not in frame:
        raise ValueError("Benchmark column is missing.")
    assets=[c for c in frame.columns if c!=benchmark]
    if not assets or set(allocations)!=set(assets) or set(strategies)!=set(assets):
        raise ValueError("Every investable asset must have one allocation and one strategy.")
    frame=frame.dropna(subset=assets+([benchmark] if benchmark else [])).copy()
    required=max(60,long_window+5)
    if len(frame)<required or (frame[assets+([benchmark] if benchmark else [])]<=0).any().any():
        raise ValueError("At least 60 aligned observations of positive asset and benchmark prices are required.")
    weights=np.array([float(allocations[s]) for s in assets],dtype=float)
    weight_total=float(weights.sum())
    if (not np.isfinite(weights).all() or (weights<0).any()
            or not np.isfinite(weight_total) or weight_total<=0):
        raise ValueError("Allocation weights must be finite, nonnegative and have a finite positive total.")
    weights=weights/weight_total
    if not np.isfinite(weights).all():
        raise ValueError("Normalized allocation weights are not finite.")
    signals=pd.DataFrame({s:build_asset_signal(frame[s],strategies[s],lookback,short_window,long_window,
                         rsi_period,rsi_entry,rsi_exit,allow_short) for s in assets},index=frame.index)
    # Lag the signal by one observation: a close cannot trade on that same close.
    desired=signals.shift(1).fillna(0).mul(weights,axis=1)
    returns=frame[assets].pct_change(fill_method=None).fillna(0.0)
    if not np.isfinite(returns.to_numpy(dtype=float)).all() or (returns.to_numpy(dtype=float)<-1).any():
        raise ValueError("Asset returns must be finite and cannot be below -100%.")
    if rebalance=="Daily":
        rebalance_dates=set(frame.index)
    elif rebalance=="Weekly":
        rebalance_dates=set(frame.groupby(frame.index.to_period("W")).head(1).index)
    elif rebalance=="Monthly":
        rebalance_dates=set(frame.groupby(frame.index.to_period("M")).head(1).index)
    else:
        rebalance_dates=set(frame.groupby(frame.index.to_period("Q")).head(1).index)
    holdings=np.zeros(len(assets),dtype=float)
    rows=[]
    turnover_total=0.0
    for i,date in enumerate(frame.index):
        turnover=0.0
        if date in rebalance_dates:
            target=desired.iloc[i].to_numpy(dtype=float)
            turnover=float(np.abs(target-holdings).sum())
            holdings=target.copy()
        daily_asset_returns=returns.iloc[i].to_numpy(dtype=float)
        gross=float(np.dot(holdings,daily_asset_returns))
        transaction_cost=turnover*cost_bps/10000
        net=gross-transaction_cost
        turnover_total+=turnover
        rows.append({"Date":date,"Portfolio Return":net,"Gross Return":gross,
                     "Transaction Cost":transaction_cost,"Turnover":turnover,
                     "Gross Exposure":float(np.abs(holdings).sum()),
                     "Net Exposure":float(holdings.sum()),"Cash Weight":float(1-holdings.sum())})
        denominator=1+gross
        if not np.isfinite([gross,transaction_cost,net,denominator]).all():
            raise ValueError("Portfolio return or transaction-cost calculation overflowed.")
        if denominator>1e-12:
            holdings=holdings*(1+daily_asset_returns)/denominator
            if not np.isfinite(holdings).all():
                raise ValueError("Drifted portfolio holdings became non-finite.")
        else:
            holdings=np.zeros_like(holdings)
    daily=pd.DataFrame(rows).set_index("Date")
    daily["Equity"]=initial_capital*(1+daily["Portfolio Return"]).cumprod()
    if not np.isfinite(daily["Equity"].to_numpy(dtype=float)).all() or (daily["Equity"]<=0).any():
        raise ValueError("Portfolio equity overflowed or became non-positive.")
    daily["Drawdown"]=daily["Equity"]/daily["Equity"].cummax()-1
    r=daily["Portfolio Return"]
    years=len(r)/annualization
    cagr=float((daily["Equity"].iloc[-1]/initial_capital)**(1/years)-1) if years>0 else np.nan
    vol=float(r.std(ddof=1)*np.sqrt(annualization))
    downside=r[r<0]
    sharpe=float(r.mean()*annualization/(r.std(ddof=1)*np.sqrt(annualization))) if r.std(ddof=1)>1e-12 else np.nan
    sortino=float(r.mean()*annualization/(downside.std(ddof=1)*np.sqrt(annualization))) if len(downside)>1 and downside.std(ddof=1)>1e-12 else np.nan
    metrics={"Initial Capital":initial_capital,"Ending Equity":float(daily["Equity"].iloc[-1]),
             "Total Return %":float((daily["Equity"].iloc[-1]/initial_capital-1)*100),
             "CAGR %":cagr*100,"Annualized Volatility %":vol*100,"Sharpe":sharpe,
             "Sortino":sortino,"Max Drawdown %":float(daily["Drawdown"].min()*100),
             "Hit Rate %":float((r>0).mean()*100),"Total Turnover":turnover_total,
             "Total Estimated Costs":float(daily["Transaction Cost"].sum()*initial_capital)}
    if benchmark:
        br=frame[benchmark].pct_change(fill_method=None).fillna(0.0).reindex(r.index)
        if not np.isfinite(br.to_numpy(dtype=float)).all() or (br.to_numpy(dtype=float)<-1).any():
            raise ValueError("Benchmark returns must be finite and cannot be below -100%.")
        active=r-br
        tracking=float(active.std(ddof=1)*np.sqrt(annualization))
        bvar=float(br.var(ddof=1))
        beta=float(r.cov(br)/bvar) if bvar>1e-15 else np.nan
        metrics.update({"Benchmark Return %":float(((1+br).prod()-1)*100),
                        "Active Return %":float(((1+r).prod()/(1+br).prod()-1)*100),
                        "Tracking Error %":tracking*100,
                        "Information Ratio":float(active.mean()*annualization/tracking) if tracking>1e-12 else np.nan,
                        "Beta":beta})
        daily["Benchmark Equity"]=initial_capital*(1+br).cumprod()
    attribution=[]
    for j,symbol in enumerate(assets):
        contribution=(holdings[j] if len(holdings) else 0.0)
        asset_return=float((1+returns[symbol]).prod()-1)
        attribution.append({"Asset":symbol,"Strategy":strategies[symbol],"Target Allocation %":weights[j]*100,
                            "Standalone Buy & Hold Return %":asset_return*100,
                            "Final Drifted Weight %":contribution*100})
    return {"daily":daily,"metrics":metrics,"attribution":pd.DataFrame(attribution),
            "signals":signals,"assets":assets,"observations":len(frame),
            "rebalance":rebalance,"strategies":strategies,"allocations":dict(zip(assets,weights))}


def multi_asset_strategy_page():
    st.title("MULTI-ASSET STRATEGY ENGINE")
    st.caption("Cross-asset strategy portfolio, signal-driven allocation, periodic rebalancing, transaction costs, benchmark and performance attribution.")
    upload=st.file_uploader("Daily adjusted closing prices CSV (Date + one column per asset + optional benchmark)",type=["csv"],key="ulil_multi_asset_prices")
    if upload is None:
        st.info("Upload aligned daily adjusted prices. Example: Date, BBCA.JK, BBRI.JK, AAPL, BTC-USD, SPY.")
        return
    try:
        raw=pd.read_csv(upload)
        if "Date" not in raw:
            raise ValueError("CSV must contain Date.")
        raw["Date"]=pd.to_datetime(raw["Date"],errors="coerce")
        if raw["Date"].isna().any() or raw["Date"].duplicated().any():
            raise ValueError("Dates must be valid and unique.")
        prices=raw.set_index("Date").sort_index()
        prices.columns=[str(c).strip().upper() for c in prices.columns]
        if prices.columns.has_duplicates:
            raise ValueError("Price column names must be unique.")
        benchmark_choice=st.selectbox("Benchmark column (optional)",["None"]+list(prices.columns),key="ulil_multi_benchmark")
        benchmark=None if benchmark_choice=="None" else benchmark_choice
        assets=[c for c in prices.columns if c!=benchmark]
        if len(assets)<2:
            raise ValueError("At least two investable assets are required.")
        st.subheader("Asset strategy and capital allocation")
        edited=[]
        cols=st.columns(2)
        for i,symbol in enumerate(assets):
            with cols[i%2]:
                with st.container(border=True):
                    st.markdown(f"**{symbol}**")
                    strategy=st.selectbox("Signal model",STRATEGIES,index=0,key=f"ulil_ma_strategy_{symbol}")
                    allocation=st.number_input("Target capital allocation %",0.0,100.0,100.0/len(assets),0.5,key=f"ulil_ma_weight_{symbol}")
                    edited.append({"Asset":symbol,"Strategy":strategy,"Allocation %":allocation})
        alloc_total=sum(x["Allocation %"] for x in edited)
        st.caption(f"Target allocations total {alloc_total:.2f}%; the engine normalizes weights to 100%. Unallocated capital is not modeled as a separate yield-bearing cash instrument.")
        c1,c2,c3=st.columns(3)
        with c1: rebalance=st.selectbox("Rebalance frequency",["Daily","Weekly","Monthly","Quarterly"],index=2,key="ulil_ma_rebalance")
        with c2: costs=st.number_input("Transaction cost (bps)",0.0,500.0,10.0,1.0,key="ulil_ma_cost")
        with c3: capital=st.number_input("Initial capital",1000.0,1e15,100_000_000.0,1_000_000.0,key="ulil_ma_capital")
        c4,c5,c6=st.columns(3)
        with c4: lookback=st.number_input("Momentum lookback",2,252,20,key="ulil_ma_lookback")
        with c5: short=st.number_input("Short MA",2,100,10,key="ulil_ma_short")
        with c6: long=st.number_input("Long MA",3,252,50,key="ulil_ma_long")
        c7,c8,c9=st.columns(3)
        with c7: rsi_period=st.number_input("RSI period",2,100,14,key="ulil_ma_rsi")
        with c8: rsi_entry=st.number_input("RSI entry",1.0,98.0,30.0,key="ulil_ma_entry")
        with c9: rsi_exit=st.number_input("RSI exit",2.0,99.0,55.0,key="ulil_ma_exit")
        allow_short=st.checkbox("Allow short positions",False,key="ulil_ma_shorting")
        annualization=st.selectbox("Annualization", [252,250,365],index=0,key="ulil_ma_ann")
        if st.button("RUN MULTI-ASSET BACKTEST",type="primary",use_container_width=True):
            try:
                result=run_multi_asset_strategy(prices,{x["Asset"]:x["Allocation %"] for x in edited},
                    {x["Asset"]:x["Strategy"] for x in edited},benchmark,rebalance,allow_short,
                    float(costs),int(annualization),float(capital),int(lookback),int(short),int(long),
                    int(rsi_period),float(rsi_entry),float(rsi_exit))
                st.session_state["ulil_multi_asset_result"]=result
                st.session_state["ulil_multi_asset_columns"]=list(prices.columns)
            except (ValueError,TypeError) as exc:
                st.error(str(exc))
        result=st.session_state.get("ulil_multi_asset_result")
        if result and st.session_state.get("ulil_multi_asset_columns")==list(prices.columns):
            st.subheader("Portfolio performance")
            metrics=result["metrics"]
            cols=st.columns(3)
            for i,(label,value) in enumerate(metrics.items()):
                if pd.notna(value):
                    suffix="%" if "%" in label else ""
                    cols[i%3].metric(label,f"{value:,.2f}{suffix}")
            st.plotly_chart(px.line(result["daily"],y=["Equity"]+(["Benchmark Equity"] if "Benchmark Equity" in result["daily"] else []),title="Multi-asset portfolio equity"),use_container_width=True)
            st.plotly_chart(px.area(result["daily"],y="Drawdown",title="Portfolio drawdown"),use_container_width=True)
            st.subheader("Asset allocation and strategy attribution")
            st.dataframe(result["attribution"],use_container_width=True,hide_index=True)
            st.plotly_chart(px.bar(result["attribution"],x="Asset",y="Target Allocation %",color="Strategy",title="Target capital allocation"),use_container_width=True)
            st.subheader("Daily portfolio ledger")
            st.dataframe(result["daily"].tail(100),use_container_width=True)
            st.download_button("EXPORT DAILY PORTFOLIO CSV",result["daily"].to_csv(index=True).encode(),"ulil_multi_asset_daily.csv","text/csv")
            st.download_button("EXPORT ASSET ATTRIBUTION CSV",result["attribution"].to_csv(index=False).encode(),"ulil_multi_asset_attribution.csv","text/csv")
            st.caption(f"{result['observations']} aligned observations · {result['rebalance']} rebalancing · {result['metrics']['Total Turnover']:.2f} turnover. Signals are lagged one session and execution is modeled at daily close-to-close returns, not exchange fills. Cash earns zero. No FX translation, corporate-action verification, market impact, tax, lot size, leverage financing, borrow availability, live broker routing or guarantee of future performance.")
    except (ValueError,TypeError,pd.errors.ParserError) as exc:
        st.error(str(exc))
