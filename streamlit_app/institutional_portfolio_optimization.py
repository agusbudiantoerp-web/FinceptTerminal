from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize, linprog
from portfolio_optimization_engine import optimize_long_only, optimize_historical_cvar

def clean_returns(frame: pd.DataFrame, min_obs: int = 60) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or "Date" not in frame.columns or len(frame.columns) < 3:
        raise ValueError("CSV wajib berisi Date dan minimal dua kolom return aset.")
    if frame.columns.has_duplicates:
        raise ValueError("Nama kolom sumber harus unik.")
    if not isinstance(min_obs, (int, np.integer)) or isinstance(min_obs, (bool, np.bool_)) or min_obs < 2:
        raise ValueError("Minimum observations must be an integer of at least two.")
    source_assets = [c for c in frame.columns if c != "Date"]
    assets = [str(c).strip().upper() for c in source_assets]
    if any(not x or x == "DATE" for x in assets) or len(set(assets)) != len(assets):
        raise ValueError("Nama aset wajib unik dan tidak boleh kosong.")
    raw_assets = frame.loc[:, source_assets]
    if raw_assets.apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Return aset tidak boleh berisi nilai boolean.")
    data = raw_assets.copy()
    data.columns = assets
    dates = pd.to_datetime(frame["Date"], errors="coerce", utc=True)
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Tanggal harus valid dan unik.")
    data = data.apply(pd.to_numeric, errors="coerce")
    values = data.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Return harus finite dan lebih besar dari -100%; lengkapi data yang hilang.")
    data.insert(0, "Date", dates.to_numpy())
    data = data.sort_values("Date").reset_index(drop=True)
    if len(data) < min_obs:
        raise ValueError(f"Minimal {min_obs} observasi diperlukan.")
    if (data[assets].std(ddof=1) <= 0).any():
        raise ValueError("Setiap aset harus memiliki volatilitas non-zero.")
    return data

def _bounds(n,min_weight,max_weight):
    if not np.isfinite([min_weight,max_weight]).all() or min_weight<0 or max_weight>1 or min_weight>max_weight:
        raise ValueError("Batas bobot harus memenuhi 0 <= minimum <= maximum <= 1.")
    if min_weight*n>1+1e-9 or max_weight*n<1-1e-9:
        raise ValueError("Batas bobot tidak memungkinkan portofolio fully invested.")
    return [(float(min_weight),float(max_weight))]*n

def portfolio_volatility_attribution(weights, covariance, assets):
    """Euler volatility contributions reconcile exactly to portfolio volatility."""
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    names = list(assets)
    if w.ndim != 1 or cov.shape != (len(w), len(w)) or len(names) != len(w):
        raise ValueError("Weights, covariance and asset labels must have matching dimensions.")
    if not np.isfinite(w).all() or not np.isfinite(cov).all() or (w < 0).any():
        raise ValueError("Weights and covariance must be finite; weights must be non-negative.")
    if not np.allclose(cov, cov.T, rtol=1e-9, atol=1e-10):
        raise ValueError("Covariance matrix must be symmetric.")
    variance = float(w @ cov @ w)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Portfolio variance must be finite and positive.")
    volatility = float(np.sqrt(variance))
    component = w * (cov @ w) / volatility
    if not np.isfinite(component).all():
        raise ValueError("Volatility contribution produced non-finite values.")
    return pd.DataFrame({"Asset": names, "Weight": w,
        "Component Volatility": component,
        "Risk Contribution (%)": component / volatility * 100.0})



def portfolio_historical_cvar_attribution(weights, asset_returns, confidence=0.95, assets=None):
    """Allocate empirical portfolio CVaR to assets using common portfolio-tail observations.

    Signed component contributions sum to portfolio CVaR; negative values identify
    positions that hedge the realized portfolio tail in the supplied sample.
    """
    w = np.asarray(weights, dtype=float)
    returns = np.asarray(asset_returns, dtype=float)
    names = list(assets) if assets is not None else [f"Asset {i + 1}" for i in range(len(w))]
    if w.ndim != 1 or returns.ndim != 2 or returns.shape[1] != len(w) or len(names) != len(w):
        raise ValueError("Weights, return matrix and asset labels must have matching dimensions.")
    if len(returns) < 2 or not np.isfinite(w).all() or not np.isfinite(returns).all():
        raise ValueError("CVaR attribution requires at least two finite return observations.")
    if (w < 0).any() or not np.isclose(w.sum(), 1.0, rtol=1e-8, atol=1e-8):
        raise ValueError("CVaR attribution weights must be non-negative and sum to one.")
    if (returns <= -1).any():
        raise ValueError("Asset returns must be greater than -100%.")
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("CVaR confidence must be strictly between zero and one.")
    portfolio_losses = -(returns @ w)
    threshold = float(np.quantile(portfolio_losses, confidence, method="linear"))
    tail = portfolio_losses >= threshold
    if not tail.any():
        raise ValueError("No portfolio-tail observations are available for CVaR attribution.")
    component = -w * returns[tail].mean(axis=0)
    cvar = float(portfolio_losses[tail].mean())
    if not np.isfinite(component).all() or not np.isfinite(cvar):
        raise ValueError("CVaR attribution produced non-finite values.")
    return pd.DataFrame({
        "Asset": names,
        "Weight": w,
        "Component CVaR": component,
        "Tail Risk Contribution (%)": component / cvar * 100.0 if cvar != 0 else np.nan,
        "Tail Observations": int(tail.sum()),
    })


def optimize_institutional_portfolio(returns: pd.DataFrame, periods_per_year: int=252,
        risk_free_rate: float=0.03, min_weight: float=0.0, max_weight: float=0.35,
        shrinkage: float=0.10, frontier_points: int=15, candidates: int=4000,
        current_weights: dict|None=None, transaction_cost_bps: float=10.0,
        cvar_confidence: float=0.95, cvar_target_annual_return: float|None=None) -> dict:
    data=clean_returns(returns)
    assets=[c for c in data.columns if c!="Date"]
    n=len(assets); bounds=_bounds(n,min_weight,max_weight)
    if (not isinstance(periods_per_year, (int, np.integer))
            or isinstance(periods_per_year, (bool, np.bool_))
            or periods_per_year not in (12, 52, 252, 365)):
        raise ValueError("Frekuensi harus berupa integer 12, 52, 252, atau 365.")
    if (not np.isfinite([risk_free_rate, shrinkage, transaction_cost_bps]).all()
            or not 0 <= risk_free_rate <= 5
            or not 0 <= shrinkage <= 1
            or transaction_cost_bps < 0 or transaction_cost_bps > 5000):
        raise ValueError("Parameter risk-free, shrinkage, atau transaction cost tidak valid.")
    if (not isinstance(frontier_points, (int, np.integer))
            or isinstance(frontier_points, (bool, np.bool_))
            or not 5 <= frontier_points <= 40):
        raise ValueError("Efficient frontier harus memiliki 5–40 titik integer.")
    if (not isinstance(candidates, (int, np.integer))
            or isinstance(candidates, (bool, np.bool_))
            or not 100 <= candidates <= 250000):
        raise ValueError("Jumlah kandidat harus berupa integer 100–250.000.")
    r=data[assets]
    mu=r.mean().to_numpy(dtype=float)*periods_per_year
    sample_cov=r.cov().to_numpy(dtype=float)*periods_per_year
    if not np.isfinite(mu).all() or not np.isfinite(sample_cov).all():
        raise ValueError("Estimasi return atau covariance menghasilkan nilai non-finite.")
    diagonal=np.diag(np.diag(sample_cov))
    cov=(1-shrinkage)*sample_cov+shrinkage*diagonal
    cov=(cov+cov.T)/2
    if not np.isfinite(cov).all():
        raise ValueError("Covariance hasil shrinkage tidak finite.")
    try:
        eig=np.linalg.eigvalsh(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Covariance eigendecomposition tidak konvergen.") from exc
    if not np.isfinite(eig).all():
        raise ValueError("Covariance eigendecomposition menghasilkan nilai non-finite.")
    if eig.min()<=0: cov+=np.eye(n)*(abs(float(eig.min()))+1e-10)
    aligned_current=None
    if current_weights is not None:
        if not isinstance(current_weights, dict):
            raise ValueError("Current weights harus berupa mapping nama aset ke bobot.")
        unknown_assets = set(current_weights).difference(assets)
        if unknown_assets:
            raise ValueError("Current weights berisi aset yang tidak ada pada data: " + ", ".join(map(str, sorted(unknown_assets))))
        if any(isinstance(value, (bool, np.bool_)) for value in current_weights.values()):
            raise ValueError("Current weights harus numerik, bukan boolean.")
        try:
            aligned_current=np.array([float(current_weights.get(a,0.0)) for a in assets],dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Current weights harus berupa angka finite.") from exc
        total=float(aligned_current.sum())
        if (not np.isfinite(aligned_current).all() or (aligned_current<0).any()
                or not np.isfinite(total) or total<=0):
            raise ValueError("Current weights harus finite, non-negative, dan total positif.")
        aligned_current=aligned_current/total
    opt=optimize_long_only(
        mu, cov, risk_free_rate, min_weight, max_weight, candidates, 2026,
        current_weights=aligned_current, transaction_cost_bps=transaction_cost_bps,
    )
    min_w=opt["weights"][opt["minimum_volatility_index"]]
    maxs_w=opt["weights"][opt["maximum_sharpe_index"]]
    def port_metrics(w):
        gross_return=float(w@mu)
        one_way_turnover=float(np.abs(np.asarray(w,dtype=float)-opt["current_weights"]).sum()/2)
        estimated_cost=one_way_turnover*transaction_cost_bps/10000
        net_return=gross_return-estimated_cost
        vol=float(np.sqrt(max(float(w@cov@w),0)))
        if not np.isfinite([gross_return,one_way_turnover,estimated_cost,net_return,vol]).all():
            raise ValueError("Strategy metrics overflowed; check return and cost assumptions.")
        sharpe=(net_return-risk_free_rate)/vol if vol>0 else np.nan
        portfolio_returns = r.to_numpy(dtype=float) @ np.asarray(w, dtype=float)
        losses = -portfolio_returns
        var_threshold = float(np.quantile(losses, cvar_confidence, method="linear"))
        tail_losses = losses[losses >= var_threshold]
        historical_cvar = float(tail_losses.mean()) if len(tail_losses) else var_threshold
        return gross_return,net_return,vol,sharpe,one_way_turnover,estimated_cost,historical_cvar
    # Long-only global minimum-variance risk-parity allocation via equal Euler contributions.
    def risk_parity_objective(w):
        vol=np.sqrt(max(float(w@cov@w),1e-16))
        rc=w*(cov@w)/vol
        return float(np.sum((rc-vol/n)**2))
    start=np.full(n,float(min_weight),dtype=float)
    remaining=1.0-float(start.sum())
    while remaining>1e-12:
        active=np.where(start<max_weight-1e-12)[0]
        if not len(active): raise ValueError("Weight bounds do not admit a feasible starting allocation.")
        addition=min(remaining/len(active),max_weight-float(start[active].max()))
        start[active]+=addition
        remaining=1.0-float(start.sum())
    rp=minimize(risk_parity_objective,start,method="SLSQP",bounds=bounds,
        constraints=[{"type":"eq","fun":lambda w:float(w.sum()-1)}],
        options={"maxiter":2000,"ftol":1e-12})
    if not rp.success: raise RuntimeError("Risk parity optimizer failed: "+rp.message)
    cvar_result = optimize_historical_cvar(
        r.to_numpy(dtype=float), min_weight=min_weight, max_weight=max_weight,
        confidence=cvar_confidence, target_annual_return=cvar_target_annual_return,
        periods_per_year=periods_per_year,
    )
    # Find feasible minimum/maximum expected returns under weight bounds.
    lp_min=linprog(mu,A_eq=np.ones((1,n)),b_eq=[1],bounds=bounds,method="highs")
    lp_max=linprog(-mu,A_eq=np.ones((1,n)),b_eq=[1],bounds=bounds,method="highs")
    if not lp_min.success or not lp_max.success: raise ValueError("Tidak dapat menentukan rentang return yang feasible.")
    low=float(lp_min.fun); high=float(-lp_max.fun)
    targets=np.linspace(low,high,int(frontier_points))
    frontier=[]
    for target in targets:
        res=minimize(lambda w:float(w@cov@w),start,method="SLSQP",bounds=bounds,
          constraints=[{"type":"eq","fun":lambda w:float(w.sum()-1)},
                       {"type":"eq","fun":lambda w,t=target:float(w@mu-t)}],
          options={"maxiter":1500,"ftol":1e-11})
        if res.success:
            ret,net_ret,vol,sh,turnover,estimated_cost,historical_cvar=port_metrics(res.x)
            frontier.append({"Target Return":ret,"Target Gross Return":ret,"Estimated Net Return":net_ret,
                "Volatility":vol,"Net Sharpe":sh,"One-way Turnover":turnover,
                "Estimated Transaction Cost":estimated_cost,
                "Historical CVaR":historical_cvar,
                **{f"Weight {a}":float(x) for a,x in zip(assets,res.x)}})
    strategies={"Minimum Volatility":min_w,"Maximum Sharpe":maxs_w,"Risk Parity":rp.x,"Minimum CVaR":cvar_result["weights"]}
    rows=[]
    for name,w in strategies.items():
        gross_ret,net_ret,vol,sh,turnover,estimated_cost,historical_cvar=port_metrics(w)
        rows.append({"Strategy":name,"Gross Expected Return":gross_ret,
                     "Expected Return (Net of Est. Cost)":net_ret,"Volatility":vol,
                     "Net Sharpe":sh,"One-way Turnover":turnover,
                     "Estimated Transaction Cost":estimated_cost,
                     "Historical CVaR":historical_cvar,
                     **{a:float(x) for a,x in zip(assets,w)}})
    allocations=pd.DataFrame(rows)
    risk_attribution = pd.concat([
        portfolio_volatility_attribution(w, cov, assets).assign(Strategy=name)
        for name, w in strategies.items()
    ], ignore_index=True)[["Strategy", "Asset", "Weight", "Component Volatility", "Risk Contribution (%)"]]
    cvar_attribution = pd.concat([
        portfolio_historical_cvar_attribution(w, r.to_numpy(dtype=float), cvar_confidence, assets).assign(Strategy=name)
        for name, w in strategies.items()
    ], ignore_index=True)[["Strategy", "Asset", "Weight", "Component CVaR", "Tail Risk Contribution (%)", "Tail Observations"]]
    current=None
    if aligned_current is not None:
        cw=aligned_current
        target=maxs_w
        trades=target-cw
        turnover=float(np.abs(trades).sum()/2)
        estimated_cost=turnover*transaction_cost_bps/10000
        if not np.isfinite([turnover,estimated_cost]).all():
            raise ValueError("Rebalance turnover atau estimasi biaya transaksi overflow.")
        current={"current_weights":cw,"target_weights":target,"trades":trades,
                 "one_way_turnover":turnover,"estimated_cost_pct":estimated_cost,
                 "post_trade_weights":target}
    frontier_frame=pd.DataFrame(frontier)
    return {"assets":assets,"observations":len(data),"annualized_expected_returns":pd.DataFrame({"Asset":assets,"Expected Return":mu}),
       "covariance":pd.DataFrame(cov,index=assets,columns=assets),"allocations":allocations,"risk_attribution":risk_attribution,"cvar_attribution":cvar_attribution,
       "frontier":frontier_frame,"min_vol_weights":min_w,"max_sharpe_weights":maxs_w,"risk_parity_weights":rp.x,
       "current_rebalance":current,"risk_free_rate":risk_free_rate,"shrinkage":shrinkage,
       "cvar":cvar_result}


def build_optimizer_returns_from_warehouse(
    symbols,
    interval: str = "1d",
    start: str | None = None,
    end: str | None = None,
    path: str | None = None,
    min_observations: int = 60,
) -> pd.DataFrame:
    """Build complete-case decimal returns directly from the local OHLCV warehouse."""
    try:
        from .market_data_warehouse import read_bars
    except ImportError:
        from market_data_warehouse import read_bars
    if isinstance(symbols, (str, bytes)):
        raise ValueError("Warehouse symbols must be a list of at least two instruments.")
    normalized = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if len(normalized) < 2 or len(normalized) > 40:
        raise ValueError("Select between 2 and 40 warehouse instruments.")
    if not isinstance(interval, str) or interval not in {"1d", "1wk", "1mo"}:
        raise ValueError("Optimizer warehouse interval must be 1d, 1wk or 1mo.")
    bars = read_bars(normalized, interval=interval, path=path, start=start, end=end, limit=1_000_000)
    if bars.empty:
        raise ValueError("No matching OHLCV bars found in the warehouse. Ingest history first.")
    bars = bars.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
    bars["close"] = pd.to_numeric(bars["close"], errors="coerce")
    bars = bars.dropna(subset=["timestamp", "close"])
    if (bars["close"] <= 0).any():
        raise ValueError("Warehouse close prices must be positive.")
    prices = bars.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last")
    missing = sorted(set(normalized) - set(prices.columns))
    if missing:
        raise ValueError("No warehouse prices available for: " + ", ".join(missing))
    prices = prices.reindex(columns=normalized).sort_index()
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if returns.empty or len(returns) < min_observations:
        raise ValueError(f"Only {len(returns)} synchronized return observations; need at least {min_observations}.")
    if not np.isfinite(returns.to_numpy(dtype=float)).all() or (returns.to_numpy(dtype=float) <= -1).any():
        raise ValueError("Warehouse returns contain invalid or non-finite values.")
    result = returns.reset_index().rename(columns={"timestamp": "Date"})
    if "Date" not in result.columns:
        result = result.rename(columns={result.columns[0]: "Date"})
    return clean_returns(result, min_obs=min_observations)


def institutional_portfolio_optimization_page():
    st.title("INSTITUTIONAL PORTFOLIO OPTIMIZATION & ALLOCATION INTELLIGENCE")
    st.caption("Mean-variance allocation, constrained efficient frontier, maximum Sharpe, minimum volatility, risk parity, historical CVaR optimization and optional rebalance cost estimate. Research and planning only.")
    template=pd.DataFrame({"Date":pd.date_range("2025-01-01",periods=80,freq="B"),
        "BBCA.JK":np.sin(np.arange(80)/5)*.008,"TLKM.JK":np.cos(np.arange(80)/7)*.007,
        "SPY":np.sin(np.arange(80)/9)*.006,"GLD":np.cos(np.arange(80)/11)*.004})
    st.download_button("DOWNLOAD RETURNS TEMPLATE",template.to_csv(index=False).encode(),"ulil_institutional_optimizer_template.csv","text/csv")
    source_mode=st.radio("Historical return source",["Warehouse OHLCV","CSV returns"],horizontal=True,key="ulil_optimizer_source_mode")
    data=None
    if source_mode=="Warehouse OHLCV":
        try:
            from .market_data_warehouse import store_inventory
        except ImportError:
            from market_data_warehouse import store_inventory
        inventory,_quotes=store_inventory()
        available=sorted(inventory["symbol"].dropna().unique().tolist()) if not inventory.empty else []
        if not available:
            st.info("Warehouse masih kosong. Buka Historical Market Data Warehouse, lalu ingest Yahoo Finance history atau CSV OHLCV.")
            return
        selected=st.multiselect("Warehouse instruments",available,default=available[:min(6,len(available))],key="ulil_optimizer_warehouse_symbols")
        interval=st.selectbox("Warehouse bar interval",["1d","1wk","1mo"],key="ulil_optimizer_warehouse_interval")
        date1,date2=st.columns(2)
        with date1:
            start_date=st.date_input("History start",value=pd.Timestamp("2018-01-01").date(),key="ulil_optimizer_warehouse_start")
        with date2:
            end_date=st.date_input("History end (inclusive)",value=pd.Timestamp.today().date(),key="ulil_optimizer_warehouse_end")
        if st.button("LOAD SYNCHRONIZED RETURNS FROM WAREHOUSE",type="primary",key="ulil_optimizer_load_warehouse"):
            try:
                loaded=build_optimizer_returns_from_warehouse(selected,interval,start_date.isoformat(),end_date.isoformat())
                st.session_state["ulil_optimizer_warehouse_returns"]=loaded
                st.session_state["ulil_optimizer_warehouse_signature"]=(tuple(selected),interval,start_date.isoformat(),end_date.isoformat())
                st.success(f"Loaded {len(loaded)} synchronized return observations for {len(selected)} assets.")
            except Exception as exc:
                st.error(f"Warehouse data load failed: {exc}")
        signature=(tuple(selected),interval,start_date.isoformat(),end_date.isoformat())
        if st.session_state.get("ulil_optimizer_warehouse_signature")==signature:
            data=st.session_state.get("ulil_optimizer_warehouse_returns")
    else:
        upload=st.file_uploader("Upload aligned asset returns CSV (Date + asset columns)",type=["csv"],key="ulil_institutional_optimizer_returns")
        if upload is not None:
            try:
                data=clean_returns(pd.read_csv(upload))
            except Exception as exc:
                st.error(f"CSV returns validation failed: {exc}")
                return
    if data is None:
        st.info("Pilih sumber data dan muat setidaknya 60 observasi sinkron dari warehouse, atau unggah CSV return decimal.")
        return
    try:
        assets=[x for x in data.columns if x!="Date"]
        a,b,c,d=st.columns(4)
        freq=a.selectbox("Frequency",[("Daily",252),("Weekly",52),("Monthly",12),("Calendar daily",365)],format_func=lambda x:x[0],key="ulil_optimizer_freq")
        rf=b.number_input("Risk-free rate %",value=3.0,step=.25,key="ulil_optimizer_rf")/100
        minw=c.number_input("Minimum weight %",min_value=0.0,max_value=50.0,value=0.0,step=1.0,key="ulil_optimizer_min")/100
        maxw=d.number_input("Maximum weight %",min_value=1.0,max_value=100.0,value=min(100.0,max(35.0,100.0/len(assets)*1.5)),step=1.0,key="ulil_optimizer_max")/100
        e,f,g=st.columns(3)
        shrink=e.slider("Covariance shrinkage",0.0,1.0,.10,.05,key="ulil_optimizer_shrink")
        nfront=f.slider("Efficient frontier points",5,40,15,key="ulil_optimizer_frontier")
        costs=g.number_input("Estimated transaction cost (bps)",min_value=0.0,max_value=5000.0,value=10.0,step=1.0,key="ulil_optimizer_cost")
        h,i=st.columns(2)
        cvar_confidence=h.selectbox("Historical CVaR confidence", [0.90,0.95,0.975,0.99], index=1,
            format_func=lambda x:f"{x:.1%}",key="ulil_optimizer_cvar_confidence")
        cvar_target=i.number_input("Minimum annual return for CVaR strategy (%)",min_value=-100.0,
            max_value=500.0,value=0.0,step=0.5,key="ulil_optimizer_cvar_target")/100
        with st.expander("Optional current portfolio weights for rebalance analysis"):
            current={}
            for i,asset in enumerate(assets):
                current[asset]=st.number_input(f"{asset} current weight %",min_value=0.0,max_value=100.0,value=100.0/len(assets),step=1.0,key=f"ulil_optimizer_current_{asset}")/100
            use_current=st.checkbox("Include current-to-optimized rebalance analysis",key="ulil_optimizer_use_current")
        if st.button("OPTIMIZE PORTFOLIO & BUILD EFFICIENT FRONTIER",type="primary",use_container_width=True):
            result=optimize_institutional_portfolio(
                data,freq[1],rf,minw,maxw,shrink,nfront,4000,current if use_current else None,costs,
                cvar_confidence=cvar_confidence,cvar_target_annual_return=cvar_target)
            st.session_state["ulil_institutional_optimizer_result"]=result
            st.session_state["ulil_institutional_optimizer_assets"]=assets
            st.session_state["ulil_optimizer_source_returns"]=data.copy()
        result=st.session_state.get("ulil_institutional_optimizer_result")
        if result and st.session_state.get("ulil_institutional_optimizer_assets")==assets:
            st.subheader("Strategy comparison — including minimum historical CVaR")
            st.metric("Minimum CVaR", str(round(result["cvar"]["cvar"] * 100, 3)) + "% per observation")
            st.caption("CVaR confidence: " + str(result["cvar"]["confidence"]))
            cvar_attribution = pd.DataFrame({
                "Asset": assets,
                "Optimized Weight": result["cvar"]["weights"],
                "CVaR Contribution": result["cvar"]["component_cvar"],
                "Tail Risk Share (%)": result["cvar"]["risk_contribution_pct"],
            })
            st.subheader("CVaR asset contribution")
            st.dataframe(cvar_attribution, use_container_width=True, hide_index=True)
            st.caption("Component contributions use each asset's average return on portfolio-tail observations. Their sum reconciles to portfolio historical CVaR; shares may be negative when assets hedge tail losses.")
            st.dataframe(result["allocations"],use_container_width=True,hide_index=True)
            st.subheader("Euler volatility contribution by strategy")
            risk_strategy = st.selectbox("Risk attribution strategy", list(result["risk_attribution"]["Strategy"].drop_duplicates()), key="ulil_optimizer_risk_attribution_strategy")
            risk_view = result["risk_attribution"].loc[result["risk_attribution"]["Strategy"] == risk_strategy].drop(columns=["Strategy"])
            st.dataframe(risk_view, use_container_width=True, hide_index=True)
            st.metric("Reconciled component volatility", f'{risk_view["Component Volatility"].sum():.2%}')
            st.caption("Euler component volatility sums to portfolio volatility; contribution shares can be negative for hedging positions.")
            st.download_button("EXPORT EULER RISK ATTRIBUTION", result["risk_attribution"].to_csv(index=False).encode(), "ulil_portfolio_euler_risk_attribution.csv", "text/csv")
            st.subheader("Historical CVaR contribution by strategy")
            cvar_strategy = st.selectbox("CVaR attribution strategy", list(result["cvar_attribution"]["Strategy"].drop_duplicates()), key="ulil_optimizer_cvar_attribution_strategy")
            cvar_view = result["cvar_attribution"].loc[result["cvar_attribution"]["Strategy"] == cvar_strategy].drop(columns=["Strategy"])
            st.dataframe(cvar_view, use_container_width=True, hide_index=True)
            cvar_total = float(cvar_view["Component CVaR"].sum())
            st.metric("Reconciled historical CVaR", f"{cvar_total:.3%} per observation")
            st.caption("Asset components use the same portfolio-tail observations and reconcile additively to empirical CVaR. Negative components identify sample hedges; this is an ex-post historical decomposition, not a forecast.")
            st.download_button("EXPORT HISTORICAL CVaR ATTRIBUTION", result["cvar_attribution"].to_csv(index=False).encode(), "ulil_portfolio_historical_cvar_attribution.csv", "text/csv")
            st.subheader("Portfolio handoff — Risk Cockpit & Backtesting")
            strategy_name = st.selectbox("Allocation to hand off", list(result["allocations"]["Strategy"]), key="ulil_optimizer_handoff_strategy")
            selected = result["allocations"].set_index("Strategy").loc[strategy_name, assets].to_dict()
            from portfolio_optimizer_bridge import optimizer_weights_frame
            handoff = optimizer_weights_frame(selected, strategy_name)
            st.session_state["ulil_optimizer_handoff_weights"] = selected
            st.session_state["ulil_optimizer_handoff_strategy"] = strategy_name
            st.download_button("EXPORT BACKTEST ALLOCATION CSV", handoff.to_csv(index=False).encode(), "ulil_optimizer_backtest_allocation.csv", "text/csv")
            st.caption("Allocation ini dapat dibawa sebagai konfigurasi bobot target ke workflow backtest. Historical NAV di Risk Cockpit dihitung dari return historis yang sama dengan bobot tetap; ini bukan simulasi rebalancing atau eksekusi.")
            st.subheader("Efficient frontier")
            if not result["frontier"].empty:
                st.line_chart(result["frontier"].set_index("Volatility")["Target Return"])
                st.dataframe(result["frontier"],use_container_width=True,hide_index=True)
            st.subheader("Annualized expected return assumptions")
            st.dataframe(result["annualized_expected_returns"],use_container_width=True,hide_index=True)
            st.subheader("Covariance matrix")
            st.dataframe(result["covariance"],use_container_width=True)
            if result["current_rebalance"] is not None:
                x=result["current_rebalance"]
                table=pd.DataFrame({"Asset":assets,"Current Weight":x["current_weights"],"Target Weight":x["target_weights"],"Trade Weight":x["trades"]})
                st.subheader("Rebalance to maximum-Sharpe portfolio")
                st.dataframe(table,use_container_width=True,hide_index=True)
                st.metric("One-way turnover",f'{x["one_way_turnover"]:.2%}')
                st.metric("Estimated transaction cost",f'{x["estimated_cost_pct"]:.3%} of portfolio')
                st.download_button("EXPORT REBALANCING PLAN",table.to_csv(index=False).encode(),"ulil_institutional_rebalance_plan.csv","text/csv")
            st.download_button("EXPORT STRATEGY ALLOCATIONS",result["allocations"].to_csv(index=False).encode(),"ulil_institutional_allocations.csv","text/csv")
            st.download_button("EXPORT EFFICIENT FRONTIER",result["frontier"].to_csv(index=False).encode(),"ulil_efficient_frontier.csv","text/csv")
    except (ValueError,KeyError,TypeError,RuntimeError,pd.errors.ParserError) as exc:
        st.error(str(exc))
    st.caption("Expected returns use annualized historical arithmetic means; covariance uses sample covariance with diagonal shrinkage. Optimizer is long-only and fully invested. Frontier is numerical SLSQP optimization. Risk parity targets equal Euler volatility contribution. Minimum CVaR uses the Rockafellar-Uryasev linear program on historical per-observation losses and an optional annualized expected-return floor. Rebalance estimate assumes frictionless target sizing plus flat user-entered cost; excludes tax, liquidity, FX, market impact, lots, cash and broker routing.")

