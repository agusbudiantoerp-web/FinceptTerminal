from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def _strategy_returns(prices: pd.Series, short_window: int, long_window: int, cost_bps: float) -> pd.Series:
    close = pd.to_numeric(prices, errors="coerce").astype(float)
    fast = close.rolling(short_window, min_periods=short_window).mean()
    slow = close.rolling(long_window, min_periods=long_window).mean()
    # Signal formed at close and applied to the following session.
    position = (fast > slow).astype(float).shift(1).fillna(0.0)
    asset_returns = close.pct_change().fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    return position * asset_returns - turnover * (cost_bps / 10_000.0)


def run_walk_forward(prices: pd.Series, short_windows=(5,10,20), long_windows=(30,50,100),
                     train_days: int = 252, test_days: int = 63, step_days: int = 63,
                     cost_bps: float = 10.0, benchmark_prices: pd.Series | None = None) -> dict:
    """Rolling walk-forward moving-average selection; each test fold uses frozen train-selected parameters."""
    if not isinstance(prices, pd.Series) or prices.empty or prices.index.has_duplicates:
        raise ValueError("Prices must be a non-empty Series with unique dates.")
    if prices.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Price observations must not be boolean.")
    converted = pd.to_numeric(prices, errors="coerce")
    if converted.isna().any() or not np.isfinite(converted.to_numpy(dtype=float)).all():
        raise ValueError("Price observations must all be valid and finite; rows are not silently dropped.")
    close = converted.sort_index()
    if len(close) < 120 or not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
        raise ValueError("Provide at least 120 valid, positive daily closing prices.")
    if any(isinstance(x, (bool, np.bool_)) or not float(x).is_integer() for x in list(short_windows) + list(long_windows)):
        raise ValueError("Moving-average candidates must be whole-number integers, not booleans.")
    shorts = sorted(set(int(x) for x in short_windows))
    longs = sorted(set(int(x) for x in long_windows))
    if not shorts or not longs or min(shorts) < 2 or min(longs) < 3:
        raise ValueError("Moving-average windows must be integers of at least 2.")
    candidates = [(s,l) for s,l in itertools.product(shorts,longs) if s < l]
    if not candidates:
        raise ValueError("At least one short window must be smaller than a long window.")
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in (train_days, test_days, step_days)):
        raise ValueError("Training, test and step horizons must be whole-number days.")
    if train_days < max(120, max(longs)+30) or test_days < 20 or step_days < 1:
        raise ValueError("Training window must exceed the longest moving average by 30 days; test window >=20 days.")
    if isinstance(cost_bps, (bool, np.bool_)) or not np.isfinite(cost_bps) or not 0 <= cost_bps <= 500:
        raise ValueError("Transaction cost must be between 0 and 500 bps.")
    benchmark = None
    if benchmark_prices is not None:
        if not isinstance(benchmark_prices, pd.Series) or benchmark_prices.empty or benchmark_prices.index.has_duplicates:
            raise ValueError("Benchmark must be a non-empty Series with unique dates.")
        if benchmark_prices.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError("Benchmark prices must not be boolean.")
        benchmark = pd.to_numeric(benchmark_prices, errors="coerce")
        if benchmark.isna().any() or not np.isfinite(benchmark.to_numpy(dtype=float)).all():
            raise ValueError("Benchmark observations must all be valid and finite.")
        benchmark = benchmark.sort_index().reindex(close.index).ffill()
        if benchmark.isna().any() or (benchmark <= 0).any() or not np.isfinite(benchmark.to_numpy()).all():
            raise ValueError("Benchmark must contain valid positive prices across the full test history.")
    folds=[]
    out_of_sample=[]
    start=train_days
    fold_no=1
    while start < len(close):
        train_start=max(0,start-train_days)
        train=close.iloc[train_start:start]
        test_end=min(start+test_days,len(close))
        test=close.iloc[start:test_end]
        if len(test)<20:
            break
        scores=[]
        for short,long in candidates:
            # Include enough pre-window history for moving averages; score only the training slice.
            history=close.iloc[max(0,train_start-long):start]
            strategy=_strategy_returns(history,short,long,cost_bps).iloc[-len(train):]
            vol=float(strategy.std(ddof=1)*np.sqrt(252)) if len(strategy)>1 else 0.0
            sharpe=float(strategy.mean()*252/vol) if vol>1e-12 else -np.inf
            if not np.isfinite(strategy.to_numpy(dtype=float)).all() or (strategy <= -1).any():
                raise ValueError("Training strategy returns are non-finite or imply a total capital loss.")
            equity=(1+strategy).cumprod()
            if not np.isfinite(equity.to_numpy(dtype=float)).all():
                raise ValueError("Training equity curve overflowed.")
            cagr=float(equity.iloc[-1]**(252/max(len(strategy),1))-1) if len(strategy)>0 and equity.iloc[-1]>0 else -1.0
            scores.append((sharpe,cagr,short,long))
        best=max(scores,key=lambda x:(x[0],x[1]))
        chosen_short,chosen_long=best[2],best[3]
        # Use train history for warm-up, but retain only the unseen test-period results.
        test_history=close.iloc[max(0,train_start-longest_window(long=chosen_long)):test_end]
        test_strategy=_strategy_returns(test_history,chosen_short,chosen_long,cost_bps).iloc[-len(test):]
        test_strategy.index=test.index
        out_of_sample.append(test_strategy)
        if not np.isfinite(test_strategy.to_numpy(dtype=float)).all() or (test_strategy <= -1).any():
            raise ValueError("Out-of-sample returns are non-finite or imply a total capital loss.")
        test_equity=(1+test_strategy).cumprod()
        if not np.isfinite(test_equity.to_numpy(dtype=float)).all():
            raise ValueError("Out-of-sample equity curve overflowed.")
        test_vol=float(test_strategy.std(ddof=1)*np.sqrt(252)) if len(test_strategy)>1 else 0.0
        folds.append({"Fold":fold_no,"Train Start":train.index[0],"Train End":train.index[-1],
                      "Test Start":test.index[0],"Test End":test.index[-1],
                      "Selected Short MA":chosen_short,"Selected Long MA":chosen_long,
                      "Training Sharpe":best[0],"Training CAGR %":best[1]*100,
                      "Test Return %":(float(test_equity.iloc[-1])-1)*100,
                      "Test Sharpe":float(test_strategy.mean()*252/test_vol) if test_vol>1e-12 else np.nan,
                      "Test Volatility %":test_vol*100})
        fold_no+=1
        start+=step_days
    if not out_of_sample:
        raise ValueError("Not enough data to form an out-of-sample test fold.")
    stitched=pd.concat(out_of_sample).sort_index()
    stitched=stitched[~stitched.index.duplicated(keep="first")]
    if not np.isfinite(stitched.to_numpy(dtype=float)).all() or (stitched <= -1).any():
        raise ValueError("Stitched out-of-sample returns are invalid.")
    equity=(1+stitched).cumprod()
    if not np.isfinite(equity.to_numpy(dtype=float)).all():
        raise ValueError("Stitched out-of-sample equity curve overflowed.")
    drawdown=equity/equity.cummax()-1
    total=float(equity.iloc[-1]-1)
    cagr=float(equity.iloc[-1]**(252/max(len(stitched),1))-1) if equity.iloc[-1]>0 else -1.0
    vol=float(stitched.std(ddof=1)*np.sqrt(252)) if len(stitched)>1 else 0.0
    sharpe=float(stitched.mean()*252/vol) if vol>1e-12 else np.nan
    daily = pd.DataFrame({"Strategy Return":stitched,"Equity Curve":equity,"Drawdown":drawdown})
    benchmark_metrics = {"benchmark_total_return":np.nan,"benchmark_cagr":np.nan,"active_return":np.nan,
                         "tracking_error":np.nan,"information_ratio":np.nan,"beta":np.nan,"alpha":np.nan}
    if benchmark is not None:
        benchmark_returns = benchmark.pct_change().reindex(stitched.index).fillna(0.0)
        benchmark_equity = (1 + benchmark_returns).cumprod()
        active = stitched - benchmark_returns
        benchmark_vol = float(benchmark_returns.std(ddof=1)*np.sqrt(252)) if len(benchmark_returns)>1 else 0.0
        tracking_error = float(active.std(ddof=1)*np.sqrt(252)) if len(active)>1 else 0.0
        covariance = float(np.cov(stitched.to_numpy(), benchmark_returns.to_numpy(), ddof=1)[0,1]) if len(stitched)>1 else 0.0
        benchmark_variance = float(benchmark_returns.var(ddof=1)) if len(benchmark_returns)>1 else 0.0
        beta = covariance / benchmark_variance if benchmark_variance>1e-15 else np.nan
        alpha = float((stitched.mean() - beta*benchmark_returns.mean())*252) if np.isfinite(beta) else np.nan
        benchmark_total = float(benchmark_equity.iloc[-1]-1)
        benchmark_cagr = float(benchmark_equity.iloc[-1]**(252/max(len(benchmark_returns),1))-1) if benchmark_equity.iloc[-1]>0 else -1.0
        daily["Benchmark Return"] = benchmark_returns
        daily["Benchmark Equity"] = benchmark_equity
        daily["Active Return"] = active
        benchmark_metrics = {"benchmark_total_return":benchmark_total,"benchmark_cagr":benchmark_cagr,
                             "active_return":float(total-benchmark_total),"tracking_error":tracking_error,
                             "information_ratio":float(active.mean()*252/tracking_error) if tracking_error>1e-12 else np.nan,
                             "beta":float(beta) if np.isfinite(beta) else np.nan,"alpha":alpha}
    return {"folds":pd.DataFrame(folds),"daily":daily,
            "total_return":total,"cagr":cagr,"volatility":vol,"sharpe":sharpe,
            "max_drawdown":float(drawdown.min()),"observations":len(close),"oos_days":len(stitched),**benchmark_metrics}


def longest_window(long: int) -> int:
    return int(long)


def walk_forward_lab_page():
    st.title("WALK-FORWARD STRATEGY OPTIMIZATION")
    st.caption("Rolling parameter selection on historical training windows, followed by strictly chronological unseen test folds.")
    upload=st.file_uploader("Daily prices CSV (Date + one or more ticker close columns)",type=["csv"],key="ulil_wf_prices")
    if upload is None:
        st.info("Upload daily closing prices. The optimizer selects moving-average parameters using only each training window.")
        return
    try:
        raw=pd.read_csv(upload)
        if "Date" not in raw:
            raise ValueError("CSV must include Date and ticker price columns.")
        raw["Date"]=pd.to_datetime(raw["Date"],errors="coerce")
        if raw["Date"].isna().any() or raw["Date"].duplicated().any():
            raise ValueError("Dates must be valid and unique.")
        prices=raw.set_index("Date").sort_index()
        prices.columns=[str(c).strip().upper() for c in prices.columns]
        if prices.columns.has_duplicates or not len(prices.columns):
            raise ValueError("Ticker columns must be unique and non-empty.")
        ticker=st.selectbox("Instrument",list(prices.columns),key="ulil_wf_ticker")
        benchmark_options=["None"]+[c for c in prices.columns if c!=ticker]
        benchmark_ticker=st.selectbox("Benchmark (optional)",benchmark_options,key="ulil_wf_benchmark")
        c1,c2,c3=st.columns(3)
        with c1: train=st.slider("Training window (days)",120,1000,252,21,key="ulil_wf_train")
        with c2: test=st.slider("Test window (days)",20,252,63,1,key="ulil_wf_test")
        with c3: step=st.slider("Step between folds",20,252,63,1,key="ulil_wf_step")
        c4,c5=st.columns(2)
        with c4: short_text=st.text_input("Short MA candidates", "5,10,20")
        with c5: long_text=st.text_input("Long MA candidates", "30,50,100")
        costs=st.number_input("Transaction cost (bps per position change)",0.0,500.0,10.0,1.0,key="ulil_wf_cost")
        if st.button("RUN WALK-FORWARD OPTIMIZATION",type="primary",use_container_width=True):
            try:
                shorts=[int(x.strip()) for x in short_text.split(",") if x.strip()]
                longs=[int(x.strip()) for x in long_text.split(",") if x.strip()]
                benchmark_series=None if benchmark_ticker=="None" else prices[benchmark_ticker]
                result=run_walk_forward(prices[ticker],shorts,longs,train,test,step,costs,benchmark_series)
                st.session_state["ulil_wf_result"]=result
                st.session_state["ulil_wf_ticker_result"]=ticker
            except (ValueError,TypeError) as exc:
                st.error(str(exc))
        result=st.session_state.get("ulil_wf_result")
        if result and st.session_state.get("ulil_wf_ticker_result")==ticker:
            st.subheader("Out-of-sample performance")
            metrics=[("OOS cumulative return",f"{result['total_return']:.1%}"),("OOS CAGR",f"{result['cagr']:.1%}"),
                     ("OOS Sharpe",f"{result['sharpe']:.2f}"),("OOS max drawdown",f"{result['max_drawdown']:.1%}"),
                     ("Annualized volatility",f"{result['volatility']:.1%}"),("OOS trading days",f"{result['oos_days']:,}")]
            cols=st.columns(3)
            for i,(label,value) in enumerate(metrics): cols[i%3].metric(label,value)
            st.plotly_chart(px.line(result["daily"],y="Equity Curve",title="Stitched out-of-sample equity curve"),use_container_width=True)
            st.plotly_chart(px.area(result["daily"],y="Drawdown",title="Out-of-sample drawdown"),use_container_width=True)
            if benchmark_ticker!="None":
                st.subheader("Benchmark-relative diagnostics")
                bcols=st.columns(4)
                bcols[0].metric("Benchmark CAGR",f"{result['benchmark_cagr']:.1%}")
                bcols[1].metric("Active return",f"{result['active_return']:.1%}")
                bcols[2].metric("Tracking error",f"{result['tracking_error']:.1%}")
                bcols[3].metric("Information ratio",f"{result['information_ratio']:.2f}" if np.isfinite(result['information_ratio']) else "N/A")
                st.caption(f"Benchmark beta: {result['beta']:.2f} · Annualized alpha: {result['alpha']:.1%}" if np.isfinite(result['beta']) and np.isfinite(result['alpha']) else "Benchmark beta/alpha unavailable for a constant-return benchmark.")
            st.subheader("Fold-by-fold parameter stability")
            st.dataframe(result["folds"],use_container_width=True,hide_index=True)
            st.download_button("EXPORT WALK-FORWARD FOLDS CSV",result["folds"].to_csv(index=False).encode(),"ulil_walk_forward_folds.csv","text/csv")
            st.download_button("EXPORT OOS DAILY RESULTS CSV",result["daily"].to_csv(index=True).encode(),"ulil_walk_forward_oos.csv","text/csv")
            st.caption("This is a moving-average research example, not a general-purpose strategy compiler. Parameters are selected only on each training window; test folds are chronological and unseen at selection time. Overlapping test folds are deduplicated. Results remain sensitive to sample selection, market regimes, data quality and assumed transaction costs. No live trading or broker routing.")
    except (ValueError,TypeError,pd.errors.ParserError) as exc:
        st.error(str(exc))
