from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta=close.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/period,adjust=False,min_periods=period).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/period,adjust=False,min_periods=period).mean()
    rs=gain/loss.replace(0,np.nan)
    return (100-100/(1+rs)).fillna(50)


def build_strategy_backtest(prices: pd.Series, strategy: str="Momentum",
                            lookback: int=20, short_window: int=10, long_window: int=50,
                            rsi_period: int=14, rsi_entry: float=30, rsi_exit: float=55,
                            allow_short: bool=False, cost_bps: float=10,
                            annualization: int=252) -> dict:
    if not isinstance(prices, pd.Series) or prices.empty or prices.index.has_duplicates:
        raise ValueError("Prices must be a non-empty Series with unique dates.")
    if prices.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Price observations must not be boolean.")
    close=pd.to_numeric(prices,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna().sort_index()
    if len(close)<max(60,long_window+5) or (close<=0).any() or not np.isfinite(close.to_numpy()).all():
        raise ValueError("At least 60 valid positive daily closing prices are required.")
    if any(isinstance(v, (bool, np.bool_)) for v in (lookback, short_window, long_window, rsi_period, annualization)):
        raise ValueError("Strategy windows and annualization must be whole-number inputs.")
    if not 2<=lookback<=252 or not 2<=short_window<long_window<=252:
        raise ValueError("Invalid momentum or moving-average windows.")
    if not 2<=rsi_period<=100 or not 1<=rsi_entry<rsi_exit<=99:
        raise ValueError("Invalid RSI period or thresholds.")
    if isinstance(cost_bps, (bool, np.bool_)) or not np.isfinite(cost_bps) or not 0<=cost_bps<=500:
        raise ValueError("Transaction costs must be between 0 and 500 bps.")
    if annualization not in (250,252,365):
        raise ValueError("Annualization must be 250, 252 or 365.")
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
            signal[rsi<=rsi_entry]=1.0
    else:
        raise ValueError("Unsupported strategy.")
    # All signals are lagged one session to prevent using the close to trade at that same close.
    position=signal.shift(1).fillna(0.0)
    asset_returns=close.pct_change().fillna(0.0)
    turnover=position.diff().abs().fillna(position.abs())
    costs=turnover*cost_bps/10000
    strategy_returns=position*asset_returns-costs
    if not np.isfinite(strategy_returns.to_numpy(dtype=float)).all() or (strategy_returns <= -1).any():
        raise ValueError("Strategy returns are non-finite or imply a total capital loss.")
    if not np.isfinite(asset_returns.to_numpy(dtype=float)).all() or (asset_returns <= -1).any():
        raise ValueError("Asset returns are non-finite or imply a total capital loss.")
    equity=(1+strategy_returns).cumprod()
    benchmark_equity=(1+asset_returns).cumprod()
    if not np.isfinite(equity.to_numpy(dtype=float)).all() or not np.isfinite(benchmark_equity.to_numpy(dtype=float)).all():
        raise ValueError("Backtest equity curve overflowed.")
    drawdown=equity/equity.cummax()-1
    vol=float(strategy_returns.std(ddof=1)*np.sqrt(annualization))
    sharpe=float(strategy_returns.mean()*annualization/vol) if vol>1e-12 else np.nan
    cagr=float(equity.iloc[-1]**(annualization/len(equity))-1) if equity.iloc[-1]>0 else -1.0
    trades=position.diff().fillna(position).ne(0)
    trade_log=pd.DataFrame({"Date":close.index[trades],"New Position":position[trades].to_numpy(),
                            "Price":close[trades].to_numpy(),"Turnover":turnover[trades].to_numpy(),
                            "Estimated Cost %":costs[trades].to_numpy()*100})
    daily=pd.DataFrame({"Close":close,"Asset Return":asset_returns,"Signal":signal,
                        "Position":position,"Turnover":turnover,"Estimated Cost":costs,
                        "Strategy Return":strategy_returns,"Strategy Equity":equity,
                        "Buy & Hold Equity":benchmark_equity,"Drawdown":drawdown})
    total_return=float(equity.iloc[-1]-1)
    if not np.isfinite([total_return, cagr, vol, float(drawdown.min()),
                        float((strategy_returns>0).mean()), float((position!=0).mean()),
                        float(turnover.sum()), float(costs.sum())]).all():
        raise ValueError("Backtest performance metrics overflowed.")
    return {"daily":daily,"trades":trade_log,"total_return":total_return,
            "cagr":cagr,"volatility":vol,"sharpe":sharpe,
            "max_drawdown":float(drawdown.min()),"hit_rate":float((strategy_returns>0).mean()),
            "exposure":float((position!=0).mean()),"turnover":float(turnover.sum()),
            "estimated_cost":float(costs.sum()),"strategy":strategy,
            "observations":len(close),"annualization":annualization}


def advanced_strategy_lab_page():
    st.title("ADVANCED QUANT STRATEGY LAB")
    st.caption("Configurable signal research, position sizing, execution-cost assumptions, benchmark comparison and trade diagnostics.")
    upload=st.file_uploader("Daily price CSV (Date + close price columns)",type=["csv"],key="ulil_strategy_lab_prices")
    if upload is None:
        st.info("Upload daily closing prices for one or more instruments.")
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
        if prices.columns.has_duplicates or not len(prices.columns):
            raise ValueError("Price columns must be unique and non-empty.")
        ticker=st.selectbox("Instrument",list(prices.columns),key="ulil_strategy_lab_ticker")
        strategy=st.selectbox("Strategy model",["Momentum","Moving Average Crossover","RSI Mean Reversion"],key="ulil_strategy_lab_type")
        c1,c2,c3=st.columns(3)
        with c1:
            lookback=st.number_input("Momentum lookback",2,252,20,key="ulil_strategy_lab_mom")
            short=st.number_input("Short MA",2,100,10,key="ulil_strategy_lab_short")
        with c2:
            long=st.number_input("Long MA",3,252,50,key="ulil_strategy_lab_long")
            rsi_period=st.number_input("RSI period",2,100,14,key="ulil_strategy_lab_rsi")
        with c3:
            rsi_entry=st.number_input("RSI entry threshold",1.0,98.0,30.0,key="ulil_strategy_lab_entry")
            rsi_exit=st.number_input("RSI exit threshold",2.0,99.0,55.0,key="ulil_strategy_lab_exit")
        c4,c5=st.columns(2)
        with c4: allow_short=st.checkbox("Allow short exposure",False,key="ulil_strategy_lab_shorting")
        with c5: costs=st.number_input("Transaction costs (bps)",0.0,500.0,10.0,1.0,key="ulil_strategy_lab_cost")
        annualization=st.selectbox("Annualization convention",[252,250,365],index=0,key="ulil_strategy_lab_ann")
        if st.button("RUN STRATEGY BACKTEST",type="primary",use_container_width=True):
            try:
                result=build_strategy_backtest(prices[ticker],strategy,int(lookback),int(short),int(long),
                                               int(rsi_period),float(rsi_entry),float(rsi_exit),
                                               allow_short,float(costs),int(annualization))
                st.session_state["ulil_strategy_lab_result"]=result
                st.session_state["ulil_strategy_lab_symbol"]=ticker
            except (ValueError,TypeError) as exc:
                st.error(str(exc))
        result=st.session_state.get("ulil_strategy_lab_result")
        if result and st.session_state.get("ulil_strategy_lab_symbol")==ticker:
            st.subheader("Strategy performance")
            metrics=[("Total return",f"{result['total_return']:.1%}"),("CAGR",f"{result['cagr']:.1%}"),
                     ("Sharpe",f"{result['sharpe']:.2f}"),("Max drawdown",f"{result['max_drawdown']:.1%}"),
                     ("Annualized volatility",f"{result['volatility']:.1%}"),("Market exposure",f"{result['exposure']:.1%}")]
            cols=st.columns(3)
            for i,(label,value) in enumerate(metrics): cols[i%3].metric(label,value)
            daily=result["daily"]
            st.plotly_chart(px.line(daily,y=["Strategy Equity","Buy & Hold Equity"],title="Strategy vs buy-and-hold equity"),use_container_width=True)
            st.plotly_chart(px.area(daily,y="Drawdown",title="Strategy drawdown"),use_container_width=True)
            st.subheader("Trade / position changes")
            st.dataframe(result["trades"],use_container_width=True,hide_index=True)
            st.download_button("EXPORT DAILY BACKTEST CSV",daily.to_csv(index=True).encode(),"ulil_quant_strategy_daily.csv","text/csv")
            st.download_button("EXPORT TRADE LOG CSV",result["trades"].to_csv(index=False).encode(),"ulil_quant_strategy_trades.csv","text/csv")
            st.caption(f"{result['observations']} observations · turnover {result['turnover']:.2f} · estimated cost {result['estimated_cost']:.3%}. Signal is lagged one session; execution is modeled at next close-to-close return, not an exchange fill. No slippage beyond user cost assumption, corporate-action adjustment verification, survivorship correction, walk-forward selection, portfolio-level capital allocation or live trading.")
    except (ValueError,TypeError,pd.errors.ParserError) as exc:
        st.error(str(exc))
