from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Fincept Web Terminal", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

# Fincept-inspired Obsidian terminal styling; original Streamlit implementation.
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #090d12; color: #d9e2ec; }
[data-testid="stHeader"] { background: rgba(9,13,18,.92); }
[data-testid="stSidebar"] { background: #0d131b; border-right: 1px solid #202b37; }
.block-container { padding-top: 1.15rem; max-width: 1800px; }
h1,h2,h3 { letter-spacing: .02em; }
.terminal-brand { color:#e7a34b; font-weight:800; letter-spacing:.16em; font-size:1.05rem; }
.terminal-sub { color:#7f91a5; font-size:.68rem; letter-spacing:.13em; }
.metric-card { background:#101923; border:1px solid #243241; border-radius:7px; padding:13px 15px; min-height:92px; }
.metric-label { color:#8193a7; font-size:.68rem; letter-spacing:.12em; text-transform:uppercase; }
.metric-value { color:#e6edf5; font-size:1.45rem; font-weight:700; margin-top:5px; }
.metric-note { color:#9aabba; font-size:.76rem; }
.section-line { border-bottom:1px solid #263442; padding-bottom:7px; margin:12px 0; }
div[data-testid="stDataFrame"] { border:1px solid #243241; }
.stButton>button { border:1px solid #bd8137; color:#e7b36c; background:#17202a; }
.stButton>button:hover { border-color:#f0b35e; color:#fff; }
</style>
""", unsafe_allow_html=True)

def metric(label: str, value: str, note: str = ""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

@st.cache_data(ttl=300, show_spinner=False)
def load_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    data = yf.download(symbol, period=period, auto_adjust=True, progress=False, threads=False)
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna(how="all")

@st.cache_data(ttl=900, show_spinner=False)
def load_info(symbol: str) -> dict:
    try:
        return yf.Ticker(symbol).info or {}
    except Exception:
        return {}

def chart_price(data: pd.DataFrame, title: str = "PRICE HISTORY"):
    if data.empty:
        st.warning("Data harga tidak tersedia. Periksa ticker atau coba lagi.")
        return
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=data.index, open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"], name="Price"))
    fig.update_layout(title=title, template="plotly_dark", height=430, margin=dict(l=8,r=8,t=42,b=8),
                      paper_bgcolor="#090d12", plot_bgcolor="#090d12", xaxis_rangeslider_visible=False,
                      font=dict(color="#b7c4d2"))
    st.plotly_chart(fig, use_container_width=True)

def safe_num(value, digits=2, suffix=""):
    try:
        if value is None or not np.isfinite(float(value)): return "—"
        return f"{float(value):,.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "—"

with st.sidebar:
    st.markdown('<div class="terminal-brand">FINCEPT</div><div class="terminal-sub">WEB FINANCIAL INTELLIGENCE TERMINAL</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("WORKSPACES", ["Market Dashboard", "Equity Research", "Portfolio Analytics", "Backtesting", "About"], label_visibility="visible")
    st.markdown("---")
    st.caption("DATA: Yahoo Finance · Delayed / provider-dependent")
    st.caption("BUILD: Streamlit Edition · Preview")

st.markdown('<div class="terminal-brand">FINCEPT WEB TERMINAL</div><div class="terminal-sub">MARKET INTELLIGENCE · EQUITY RESEARCH · QUANTITATIVE ANALYTICS</div>', unsafe_allow_html=True)
st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

if page == "Market Dashboard":
    st.title("Market Overview")
    c1,c2,c3,c4 = st.columns(4)
    symbols = [("S&P 500","^GSPC"),("NASDAQ","^IXIC"),("DOW JONES","^DJI"),("IDX COMPOSITE","^JKSE")]
    for col,(label,symbol) in zip([c1,c2,c3,c4],symbols):
        with col:
            d=load_history(symbol,"5d")
            if not d.empty and len(d)>1:
                last=float(d["Close"].iloc[-1]); prev=float(d["Close"].iloc[-2]); chg=(last/prev-1)*100 if prev else 0
                metric(label,safe_num(last),f"{chg:+.2f}% vs previous close")
            else: metric(label,"—","Quote unavailable")
    st.subheader("Market Watch")
    default = "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AAPL, MSFT, NVDA"
    watch = st.text_input("Symbols (comma separated)", default)
    rows=[]
    for sym in [x.strip().upper() for x in watch.split(",") if x.strip()][:20]:
        d=load_history(sym,"5d")
        if not d.empty and len(d)>1:
            last=float(d["Close"].iloc[-1]); prev=float(d["Close"].iloc[-2])
            rows.append({"Ticker":sym,"Last":last,"Change %":(last/prev-1)*100 if prev else np.nan,"Volume":int(d["Volume"].iloc[-1])})
        else: rows.append({"Ticker":sym,"Last":np.nan,"Change %":np.nan,"Volume":np.nan})
    if rows: st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Indicative market data. Availability, delay and coverage depend on Yahoo Finance.")

elif page == "Equity Research":
    st.title("Equity Research")
    symbol=st.text_input("Ticker", "BBCA.JK").strip().upper()
    period=st.selectbox("Historical period",["6mo","1y","2y","5y"],index=1)
    if symbol:
        data=load_history(symbol,period); info=load_info(symbol)
        if not data.empty:
            last=float(data["Close"].iloc[-1]); prev=float(data["Close"].iloc[-2]) if len(data)>1 else last
            change=(last/prev-1)*100 if prev else 0
            a,b,c,d=st.columns(4)
            with a: metric("LAST PRICE",safe_num(last),f"{change:+.2f}% daily")
            with b: metric("MARKET CAP",safe_num(info.get("marketCap"),0),"Provider reported")
            with c: metric("P/E TTM",safe_num(info.get("trailingPE")),"If available")
            with d: metric("52W RANGE",f'{safe_num(info.get("fiftyTwoWeekLow"))} – {safe_num(info.get("fiftyTwoWeekHigh"))}',"Provider reported")
            chart_price(data, f"{symbol} · {period.upper()}")
            close=data["Close"].astype(float); ret=close.pct_change().dropna()
            ma20=close.rolling(20).mean(); ma50=close.rolling(50).mean()
            x,y,z=st.columns(3)
            with x: metric("VOLATILITY (ANN.)",safe_num(ret.std()*math.sqrt(252)*100,2,"%"))
            with y: metric("20D MOMENTUM",safe_num((close.iloc[-1]/close.iloc[-21]-1)*100 if len(close)>21 else np.nan,2,"%"))
            with z: metric("MAX DRAWDOWN",safe_num(((close/close.cummax())-1).min()*100,2,"%"))
            st.subheader("Technical Overview")
            tech=pd.DataFrame({"Close":close,"MA20":ma20,"MA50":ma50}).tail(120)
            st.line_chart(tech, use_container_width=True)
            with st.expander("Company profile"):
                st.write(info.get("longBusinessSummary","Company description is not available from the data provider."))
                st.json({k:info.get(k) for k in ["sector","industry","country","website","currency","exchange"] if info.get(k)})
        else: st.error("Ticker tidak ditemukan atau data provider tidak mengembalikan histori.")

elif page == "Portfolio Analytics":
    st.title("Portfolio Analytics")
    st.caption("Masukkan ticker dan bobot. Bobot akan dinormalisasi otomatis.")
    tickers=st.text_input("Tickers (comma separated)", "BBCA.JK, BBRI.JK, BMRI.JK")
    weights_text=st.text_input("Weights (%) in the same order", "40, 35, 25")
    period=st.selectbox("Analysis period",["6mo","1y","2y","5y"],index=1)
    if st.button("Run Portfolio Analysis", type="primary"):
        syms=[s.strip().upper() for s in tickers.split(",") if s.strip()]
        try: weights=np.array([float(x.strip()) for x in weights_text.split(",")])
        except ValueError: weights=np.array([])
        if not syms or len(syms)!=len(weights) or np.any(weights<0) or weights.sum()<=0:
            st.error("Jumlah bobot harus sama dengan jumlah ticker; bobot harus positif dan total lebih dari nol.")
        else:
            weights=weights/weights.sum()
            prices=pd.concat({s:load_history(s,period)["Close"] for s in syms if not load_history(s,period).empty},axis=1).dropna()
            if prices.empty or prices.shape[1]!=len(syms): st.error("Sebagian data ticker tidak tersedia atau tanggal tidak beririsan.")
            else:
                rets=prices.pct_change().dropna(); port=(rets*weights).sum(axis=1); curve=(1+port).cumprod()
                ann_return=(curve.iloc[-1]**(252/len(port))-1)*100 if len(port)>0 else np.nan
                ann_vol=port.std()*math.sqrt(252)*100; sharpe=(port.mean()*252)/(port.std()*math.sqrt(252)) if port.std()>0 else np.nan
                dd=(curve/curve.cummax()-1).min()*100
                a,b,c,d=st.columns(4)
                with a: metric("TOTAL RETURN",safe_num((curve.iloc[-1]-1)*100,2,"%"))
                with b: metric("CAGR",safe_num(ann_return,2,"%"))
                with c: metric("VOLATILITY",safe_num(ann_vol,2,"%"))
                with d: metric("SHARPE (RF=0)",safe_num(sharpe,2))
                st.subheader("Growth of $1 / Rp1")
                st.line_chart(curve, use_container_width=True)
                st.subheader("Drawdown")
                st.area_chart((curve/curve.cummax()-1)*100, use_container_width=True)
                st.dataframe(pd.DataFrame({"Ticker":syms,"Weight":weights}),hide_index=True,use_container_width=True)

elif page == "Backtesting":
    st.title("Strategy Backtesting")
    st.caption("Baseline moving-average crossover. Long-only, fully invested, no leverage. Illustrative research simulation.")
    symbol=st.text_input("Ticker", "BBCA.JK").strip().upper()
    period=st.selectbox("Period",["1y","2y","5y","10y"],index=1)
    short=st.number_input("Fast moving average",min_value=2,max_value=100,value=20)
    long=st.number_input("Slow moving average",min_value=5,max_value=300,value=50)
    fee=st.number_input("Transaction cost (%)",min_value=0.0,max_value=2.0,value=0.1,step=0.05)
    if st.button("Run Backtest",type="primary"):
        data=load_history(symbol,period)
        if data.empty: st.error("Data tidak tersedia.")
        elif short>=long: st.error("Fast moving average harus lebih kecil dari slow moving average.")
        else:
            close=data["Close"].astype(float); fast=close.rolling(int(short)).mean(); slow=close.rolling(int(long)).mean()
            signal=(fast>slow).astype(float); position=signal.shift(1).fillna(0)
            asset_ret=close.pct_change().fillna(0); trades=position.diff().abs().fillna(position)
            strat_ret=position*asset_ret-(trades*fee/100)
            equity=(1+strat_ret).cumprod(); bh=(1+asset_ret).cumprod()
            total=(equity.iloc[-1]-1)*100; vol=strat_ret.std()*math.sqrt(252)*100
            sharpe=(strat_ret.mean()*252)/(strat_ret.std()*math.sqrt(252)) if strat_ret.std()>0 else np.nan
            dd=(equity/equity.cummax()-1).min()*100
            a,b,c,d=st.columns(4)
            with a: metric("STRATEGY RETURN",safe_num(total,2,"%"))
            with b: metric("SHARPE",safe_num(sharpe,2))
            with c: metric("MAX DRAWDOWN",safe_num(dd,2,"%"))
            with d: metric("VOLATILITY",safe_num(vol,2,"%"))
            st.subheader("Equity Curve vs Buy & Hold")
            st.line_chart(pd.DataFrame({"Strategy":equity,"Buy & Hold":bh}),use_container_width=True)
            st.caption(f"Trade events: {int(trades.sum())} · Cost assumption: {fee:.2f}% per position change.")
            st.warning("Backtest historis bukan prediksi. Hasil belum memasukkan slippage, pajak, batas likuiditas, dan corporate actions selain penyesuaian harga provider.")

else:
    st.title("About Fincept Web Terminal")
    st.markdown("""
    **Fincept Web Terminal – Streamlit Edition** is an independent browser-based adaptation inspired by the open-source Fincept Terminal interface.

    - Dark, multi-workspace financial-terminal layout.
    - Market watch and historical price charts.
    - Equity research indicators and company profile.
    - Portfolio return, volatility, Sharpe ratio and drawdown.
    - Moving-average strategy backtesting.

    The original Fincept desktop application is built with C++20, Qt6 and embedded Python. This Streamlit application is a separate web interface; it does not embed the Qt desktop executable. Compatible Python analytics can be integrated selectively after dependency and licence review.

    **Data and limitations:** market data comes from Yahoo Finance and may be delayed, incomplete or unavailable. This application is for research and education, not investment advice. No live order execution is included.
    """)
