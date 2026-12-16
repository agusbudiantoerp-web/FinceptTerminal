from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

from intelligence import ai_research_desk_page, ai_agents_page, ai_chat_page, news_aggregation_page, advanced_quant_page
from parity import feature_coverage_page, documentation_page, about_page
from corporate_finance import corporate_finance_page
from derivatives_quant import derivatives_quant_page
from data_sources import data_sources_page
from advanced_workbench import calendars_page, algo_paper_page, notes_settings_page
from quantlib_suite import quantlib_suite_page
from intelligence_expansion import crypto_center_page, portfolio_optimizer_page, gdelt_search
from geopolitics_analytics import geopolitics_analytics_page
from private_markets import private_markets_page
from data_studio import data_mapping_page, report_builder_page
from etl_pipeline import etl_pipeline_page
from idx_market_ticker import idx_market_ticker_strip
from native_connectors import native_data_connectors_page
from native_backtesting import native_backtesting_page
from native_quant_lab import native_quant_lab_page
from financial_statement_intelligence import financial_statement_intelligence_page
from native_fixed_income import native_fixed_income_page
from native_analytics_hub import native_statistics_page, native_alternative_investment_page
from native_options_analytics import native_options_analytics_page
from native_gex_analytics import native_gex_page
from native_portfolio_risk import native_portfolio_risk_page
from native_active_management import native_active_management_page
from native_portfolio_policy import native_portfolio_policy_page
from native_concentration import native_concentration_page
from native_mna_structuring import native_mna_structuring_page
from asia_markets import asia_markets_page
from dbnomics_data import dbnomics_page
from government_data import government_data_page
from macro_intelligence import macro_intelligence_page
from cross_asset_regime import cross_asset_regime_page
from fundamental_research import fundamental_research_page
from node_editor import node_editor_page
from ulil_relationship_map import relationship_map_page
from prediction_markets import prediction_markets_page
from excel_workbench import excel_workbench_page
from file_manager import file_manager_page
from mcp_servers import mcp_servers_page
from alpha_arena import alpha_arena_page
from code_editor import code_editor_page
from profile_page import profile_page
from support_page import support_page
from ulil_akshare_data import akshare_data_page
from trading_desk import crypto_trading_page, equity_trading_page, paper_blotter_page
from execution_intelligence import execution_intelligence_page
from market_microstructure import market_microstructure_page
from market_maker_intelligence import market_maker_intelligence_page
from algo_trading_engine import algo_trading_engine_page
from order_management import order_management_page
from market_breadth import market_breadth_page
from market_data_hub import market_data_hub_page
from ulil_economic_calendar import economic_calendar_page
from sector_intelligence import sector_intelligence_page
from corporate_actions import corporate_actions_page
from earnings_intelligence import earnings_intelligence_page
from broker_flow_intelligence import broker_flow_intelligence_page
from advanced_factor_screener import advanced_factor_screener_page
from multi_asset_stress import multi_asset_stress_page
from institutional_risk import institutional_risk_page
from risk_budgeting import risk_budgeting_page
from factor_risk_model import factor_risk_model_page
from hrp_portfolio import hrp_portfolio_page
from portfolio_rebalancing import portfolio_rebalancing_page
from black_litterman import black_litterman_page
from monte_carlo_portfolio import monte_carlo_portfolio_page
from walk_forward_lab import walk_forward_lab_page
from strategy_attribution import strategy_attribution_page
from advanced_strategy_lab import advanced_strategy_lab_page
from options_strategy_builder import options_strategy_builder_page
from multi_asset_strategy_engine import multi_asset_strategy_page
from advanced_charting import advanced_charting_page
from advanced_workspace import workspace_builder_page
from news_intelligence_workspace import news_workspace_page
from sovereign_risk_intelligence import sovereign_risk_page
from environmental_intelligence import environmental_performance_page
from fx_currency_intelligence import fx_currency_page
from global_rates_intelligence import global_rates_page
from global_bond_intelligence import global_bond_market_page
from global_commodities import global_commodities_page
from global_derivatives import derivatives_intelligence_page
from portfolio_execution import portfolio_execution_page
from broker_connectivity import broker_connectivity_page
from market_feed_engine import market_feed_engine_page
from market_data_warehouse import warehouse_page
from corporate_actions_engine import corporate_actions_page
from market_data_reconciliation import market_data_reconciliation_page
from market_surveillance import market_surveillance_page
from pretrade_risk import pretrade_risk_page
from portfolio_ledger import portfolio_ledger_page
from trade_reconciliation import trade_reconciliation_page
from unified_risk_dashboard import unified_risk_dashboard_page
from performance_attribution import performance_attribution_page
from cashflow_analytics import cashflow_analytics_page
from watchlist_center import watchlist_page
from tax_lot_analytics import tax_lot_page
from dividend_income import dividend_page
from holdings_reconciliation import holdings_reconciliation_page
from corporate_action_processor import corporate_action_processor_page
from rights_subscription import rights_subscription_page
from spin_off_processor import spin_off_processor_page
from cash_in_lieu import cash_in_lieu_page
from merger_conversion import merger_conversion_page
from corporate_action_reconciliation import corporate_action_reconciliation_page
from corporate_action_event_intelligence import corporate_action_event_intelligence_page
from corporate_action_elections import corporate_action_elections_page
from historical_entitlement_replay import historical_entitlement_replay_page
from dividend_settlement_reconciliation import dividend_settlement_reconciliation_page
from institutional_nav import institutional_nav_page
try:
    from institutional_performance import institutional_performance_page
except Exception as _institutional_performance_import_error:
    _institutional_performance_import_error_text = repr(_institutional_performance_import_error)
    def institutional_performance_page():
        st.error("Institutional Performance module failed to load.")
        st.code(_institutional_performance_import_error_text)

from institutional_fx_valuation import institutional_fx_valuation_page
from fx_cash_ledger import fx_cash_ledger_page
from fx_cash_reconciliation import fx_cash_reconciliation_page
from unified_multicurrency_portfolio import unified_multicurrency_portfolio_page
from institutional_fx_attribution import institutional_fx_attribution_page
from institutional_nav_consolidation import institutional_nav_consolidation_page
from institutional_portfolio_risk_cockpit import institutional_portfolio_risk_cockpit_page
from portfolio_concentration import portfolio_concentration_page
from historical_crisis_replay import historical_crisis_replay_page
from liquidity_redemption import liquidity_redemption_page
from collateral_margin import collateral_margin_page
from treasury_cash_forecast import treasury_cash_forecast_page
from institutional_liquidity_risk import institutional_liquidity_risk_page
from contingency_funding import contingency_funding_page
from collateral_intraday_control import collateral_intraday_control_page
from collateral_settlement_control import collateral_settlement_control_page
from intraday_liquidity_control_tower import intraday_liquidity_control_tower_page
from payment_failure_incident_management import payment_failure_incident_management_page
from payment_recovery_orchestration import payment_recovery_orchestration_page
from bank_settlement_confirmation import bank_settlement_confirmation_page
from swift_iso20022_validation import swift_iso20022_validation_page
from swift_message_reconciliation import swift_message_reconciliation_page
from payment_repair_case_management import payment_repair_case_page
from treasury_cash_position_control import treasury_cash_position_page
from treasury_forecast_scenarios import treasury_forecast_scenarios_page
from treasury_cash_pool_sweep import treasury_cash_pool_sweep_page
from intercompany_funding_control import intercompany_funding_page
from intercompany_balance_reconciliation import intercompany_balance_reconciliation_page
from intercompany_netting_optimization import intercompany_netting_page
from bank_account_mandate_control import bank_account_mandate_page
from intercompany_interest_accrual_ui import intercompany_interest_accrual_page
from intercompany_maturity_ladder_ui import intercompany_maturity_ladder_page
from intercompany_rate_reset_ui import intercompany_rate_reset_page
from intercompany_debt_service_ui import intercompany_debt_service_page
from debt_covenant_forecast_ui import debt_covenant_forecast_page
from debt_refinancing_analysis_ui import debt_refinancing_page
from covenant_remediation_ui import covenant_remediation_page
from debt_interest_rate_hedging_ui import debt_interest_rate_hedging_page
from treasury_funding_cost_allocation import funding_cost_allocation_page
from treasury_funds_transfer_pricing import funds_transfer_pricing_page
from treasury_repricing_gap import repricing_gap_page
from basel_liquidity_ratios import liquidity_ratios_page
from deposit_beta_analytics import deposit_beta_page
from fx_forward_curve import fx_forward_page
from fx_swap_rollover import fx_swap_rollover_page
from bank_fee_analytics import bank_fee_analytics_page
from facility_covenant_analytics import facility_covenant_page
from counterparty_settlement_risk_ui import counterparty_settlement_risk_page
from settlement_custody import settlement_custody_page
from fund_administration import fund_administration_page
from fund_general_ledger import fund_general_ledger_page
from fund_period_close import fund_period_close_page
from fund_accrual_fx import fund_accrual_fx_page
from fund_investment_accounting import investment_accounting_page
from fund_investor_operations import fund_investor_operations_page, fund_institutional_services_page
from fund_admin_controls import fund_admin_controls_page
from fund_data_integration import fund_data_integration_page
from fund_consolidated_reporting import fund_consolidated_reporting_page
from portfolio_fund_control_tower import portfolio_fund_control_tower_page
from income_corporate_action import income_corporate_action_page
from corporate_action_accounting import corporate_action_accounting_page
from brinson_fachler_attribution import brinson_attribution_page
from multi_asset_risk_intelligence import multi_asset_risk_page
from institutional_portfolio_optimization import institutional_portfolio_optimization_page
from fixed_income_portfolio_intelligence_ui import fixed_income_portfolio_intelligence_page
from bond_ladder_ldi_ui import bond_ladder_ldi_page
from credit_portfolio_intelligence_ui import credit_portfolio_intelligence_page
from counterparty_risk_intelligence_ui import counterparty_risk_intelligence_page
from interest_rate_swap_analytics_ui import interest_rate_swap_analytics_page
from options_pricing_greeks_ui import options_pricing_greeks_page
from futures_forwards_analytics_ui import futures_forwards_analytics_page
from cds_credit_derivatives_ui import institutional_cds_page
from credit_index_tranche_analytics_ui import institutional_credit_tranche_page
from structured_credit_clo_ui import institutional_clo_page
from securitization_abs_analytics_ui import institutional_abs_page
from mbs_analytics_ui import institutional_mbs_page
from cmbs_analytics_ui import institutional_cmbs_page
from agency_mbs_servicing_ui import agency_mbs_servicing_page
from agency_mbs_prepaid_reporting_ui import agency_mbs_prepaid_reporting_page
from agency_mbs_rate_risk_ui import agency_mbs_rate_risk_page
from agency_mbs_execution_ui import agency_mbs_execution_page
from institutional_analytics_suite_ui import institutional_analytics_suite_page
from block_trade_allocation import block_trade_allocation_page
from system_diagnostics import system_diagnostics_page

st.set_page_config(page_title="Ulil Financial Terminal", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")

BG, PANEL, LINE, GOLD, MUTED = "#080d13", "#101923", "#263545", "#e6a34b", "#8294a8"
st.markdown("""
<style>
:root{color-scheme:dark}.stApp{background:linear-gradient(180deg,#080e16,#0a111b);color:#dce5ef}
[data-testid="stSidebar"]{display:none}[data-testid="stHeader"]{background:rgba(8,14,22,.96);border-bottom:1px solid #223246}
.block-container{padding:1.15rem clamp(1rem,2.5vw,2.4rem) 2.5rem;max-width:1800px}
[data-testid="stHorizontalBlock"]{align-items:stretch;gap:1rem}[data-testid="stVerticalBlock"]{gap:.8rem}
h1{font-size:1.65rem!important;margin:.25rem 0 .35rem!important}h2{font-size:1.22rem!important;margin:1rem 0 .45rem!important}h3{font-size:1.02rem!important;margin:.8rem 0 .35rem!important}
.terminal-head{display:flex;align-items:center;justify-content:space-between;gap:1rem;border:1px solid #26384b;background:linear-gradient(110deg,#111d2a,#0d1722);border-radius:12px;padding:16px 20px;margin:0 0 16px;box-shadow:0 8px 24px rgba(0,0,0,.16)}
.brand{color:#efb45f;font-size:1.12rem;font-weight:850;letter-spacing:.11em}.subbrand{color:#91a3b7;font-size:.68rem;letter-spacing:.09em;margin-top:5px}.status{color:#80d9a8;font-size:.68rem;white-space:nowrap}
.panel,.metric-card{background:#111c28;border:1px solid #26384b;border-radius:10px;padding:14px 16px}.metric-card{min-height:94px;box-shadow:0 4px 14px rgba(0,0,0,.1)}
.metric-label{color:#93a6ba;font-size:.66rem;letter-spacing:.09em;text-transform:uppercase}.metric-value{color:#f1f5f9;font-size:1.35rem;font-weight:760;margin-top:7px;overflow-wrap:anywhere}.metric-note{color:#a7b5c4;font-size:.73rem;margin-top:3px}
.section-line{border-bottom:1px solid #2a3d52;padding:0 0 8px;margin:1.1rem 0 .85rem;color:#efb45f;font-size:.75rem;letter-spacing:.1em;font-weight:750}
[data-testid="stMetric"]{background:#111c28;border:1px solid #26384b;padding:12px 14px;border-radius:10px}[data-testid="stMetricLabel"]{color:#9aabbd}[data-testid="stMetricValue"]{font-size:1.35rem}
.stSelectbox label,.stTextInput label,.stTextArea label,.stNumberInput label,.stFileUploader label,.stRadio label,.stMultiSelect label{color:#aab8c7;font-size:.78rem;font-weight:600}
.stButton>button,.stDownloadButton>button{min-height:2.45rem;border:1px solid #49627b;color:#e8c18a;background:#172637;border-radius:8px;font-weight:650;transition:all .15s ease}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#e6a34b;color:#fff;background:#21364b}.stButton>button[kind="primary"]{background:#8a5c27;color:#fff5e8;border-color:#c28b49}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="textarea"]>div{background:#101b27;border-color:#30445a;border-radius:8px}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:5px;border-bottom:1px solid #2b3d51}[data-testid="stTabs"] button[role="tab"]{background:#111c28;border:1px solid transparent;border-radius:8px 8px 0 0;padding:9px 14px}
[data-testid="stTabs"] button[aria-selected="true"]{color:#f0bb70;border-color:#344b63;border-bottom-color:#0b131d}
[data-testid="stExpander"]{border:1px solid #2a3d52;border-radius:9px;background:#0e1924}
div[data-testid="stDataFrame"],div[data-testid="stTable"]{border:1px solid #2b3e53;border-radius:9px;overflow:hidden}
[data-testid="stAlert"]{border-radius:9px}[data-testid="stForm"]{border:1px solid #293c50;border-radius:10px;padding:16px;background:rgba(16,27,39,.55)}
[data-testid="stFileUploader"] section{border:1px dashed #40566d;border-radius:9px;background:#101b27}hr{border-color:#293c50}footer{visibility:hidden}
@media(max-width:800px){.terminal-head{align-items:flex-start;flex-direction:column;padding:13px}.brand{font-size:.95rem;letter-spacing:.07em}.status{white-space:normal}.block-container{padding:.7rem .75rem 2rem}}
</style>
""", unsafe_allow_html=True)

def metric(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def section(label):
    st.markdown(f'<div class="section-line">{label.upper()}</div>', unsafe_allow_html=True)

def fmt(value, digits=2, suffix=""):
    try:
        v=float(value)
        return f"{v:,.{digits}f}{suffix}" if np.isfinite(v) else "—"
    except (TypeError, ValueError):
        return "—"

@st.cache_data(ttl=300, show_spinner=False)
def history(symbol: str, period: str="1y", interval: str="1d") -> pd.DataFrame:
    try:
        d=yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False, threads=False)
        if d is None or d.empty: return pd.DataFrame()
        if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
        return d.dropna(how="all")
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=900, show_spinner=False)
def info(symbol: str) -> dict:
    try: return yf.Ticker(symbol).info or {}
    except Exception: return {}

@st.cache_data(ttl=1800, show_spinner=False)
def statements(symbol: str):
    try:
        t=yf.Ticker(symbol)
        return t.income_stmt, t.balance_sheet, t.cashflow
    except Exception:
        return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()

def close_series(d):
    return d["Close"].astype(float).dropna() if not d.empty and "Close" in d else pd.Series(dtype=float)

def returns_metrics(r):
    r=pd.Series(r).dropna()
    if r.empty: return {}
    wealth=(1+r).cumprod()
    years=len(r)/252
    cagr=(wealth.iloc[-1]**(1/years)-1)*100 if years>0 and wealth.iloc[-1]>0 else np.nan
    vol=r.std()*np.sqrt(252)*100
    dd=(wealth/wealth.cummax()-1)
    downside=r[r<0]
    sortino=(r.mean()*252)/(downside.std()*np.sqrt(252)) if len(downside)>1 and downside.std()>0 else np.nan
    sharpe=(r.mean()*252)/(r.std()*np.sqrt(252)) if r.std()>0 else np.nan
    return {"Total Return %":(wealth.iloc[-1]-1)*100,"CAGR %":cagr,"Volatility %":vol,"Sharpe":sharpe,"Sortino":sortino,"Max Drawdown %":dd.min()*100}

def price_chart(d, symbol, ma=True):
    if d.empty: st.warning("Data harga tidak tersedia untuk simbol ini."); return
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=0.035,
                      row_heights=[0.76,0.24],subplot_titles=(symbol,"VOLUME"))
    fig.add_trace(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name=symbol),row=1,col=1)
    c=close_series(d)
    if ma:
        for n in (20,50,200):
            if len(c)>=n:
                fig.add_trace(go.Scatter(x=c.index,y=c.rolling(n).mean(),name=f"MA{n}",mode="lines"),row=1,col=1)
    if "Volume" in d.columns:
        fig.add_trace(go.Bar(x=d.index,y=d["Volume"],name="Volume",marker=dict(color="#536b82"),showlegend=False),row=2,col=1)
    fig.update_layout(template="plotly_dark",height=500,margin=dict(l=8,r=8,t=42,b=8),paper_bgcolor=BG,plot_bgcolor=BG,
                      xaxis_rangeslider_visible=False,legend=dict(orientation="h",y=1.08),font=dict(color="#c4d0dc"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(title_text="Price",row=1,col=1,showgrid=True,gridcolor="#263545")
    fig.update_yaxes(title_text="Volume",row=2,col=1,showgrid=False)
    st.plotly_chart(fig,use_container_width=True)

def technical_frame(close):
    delta=close.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rs=gain/loss.replace(0,np.nan)
    rsi=100-(100/(1+rs))
    ema12=close.ewm(span=12,adjust=False).mean(); ema26=close.ewm(span=26,adjust=False).mean()
    macd=ema12-ema26; signal=macd.ewm(span=9,adjust=False).mean()
    mid=close.rolling(20).mean(); std=close.rolling(20).std()
    return pd.DataFrame({"Close":close,"RSI14":rsi,"MACD":macd,"MACD Signal":signal,"BB Upper":mid+2*std,"BB Middle":mid,"BB Lower":mid-2*std,"MA20":close.rolling(20).mean(),"MA50":close.rolling(50).mean()})

def download_prices(symbols, period):
    cols={}
    for s in symbols:
        d=history(s,period)
        c=close_series(d)
        if not c.empty: cols[s]=c
    return pd.DataFrame(cols).sort_index().ffill().dropna(how="all")

def _parse_watchlist(raw: str) -> list[str]:
    """Normalize a comma-separated watchlist, preserving order and removing duplicates."""
    return list(dict.fromkeys(
        token.strip().upper() for token in str(raw).split(",") if token.strip()
    ))[:60]


def _price_alert_status(last_price, condition: str, target_price: float) -> str:
    """Evaluate a session-scoped threshold alert against the latest available quote."""
    try:
        last = float(last_price)
        target = float(target_price)
        if not np.isfinite(last) or not np.isfinite(target):
            return "NO QUOTE"
    except (TypeError, ValueError):
        return "NO QUOTE"
    if condition == "Above" and last >= target:
        return "TRIGGERED"
    if condition == "Below" and last <= target:
        return "TRIGGERED"
    return "ARMED"


def market_page():
    st.markdown('<div class="section-line">GLOBAL MARKETS / LIVE WORKSPACE</div>', unsafe_allow_html=True)
    refresh_col, status_col = st.columns([1, 4])
    with refresh_col:
        if st.button("↻ REFRESH MARKET DATA", key="refresh_market_data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    with status_col:
        st.caption("Data provider: Yahoo Finance · Cache refresh clears locally cached quotes and reloads the dashboard.")
    indices=[("S&P 500","^GSPC"),("NASDAQ","^IXIC"),("DOW JONES","^DJI"),("IDX COMPOSITE","^JKSE"),("NIKKEI 225","^N225"),("HANG SENG","^HSI"),("FTSE 100","^FTSE"),("DAX","^GDAXI")]
    quote_cols=st.columns(4)
    for i,(name,sym) in enumerate(indices):
        d=history(sym,"5d"); c=close_series(d)
        with quote_cols[i%4]:
            if len(c)>1:
                pct=(c.iloc[-1]/c.iloc[-2]-1)*100
                metric(name,fmt(c.iloc[-1]),f"{pct:+.2f}% · {sym}")
            else: metric(name,"—","Quote unavailable")
    st.markdown('<div class="section-line">ADVANCED MARKET MONITOR / MULTI-PANEL</div>', unsafe_allow_html=True)
    layout=st.radio("Panel arrangement",["Balanced 3-panel","Wide chart","Watchlist focus"],horizontal=True,key="market_layout")
    ratios={"Balanced 3-panel":[1.0,2.0,1.0],"Wide chart":[0.85,2.8,0.9],"Watchlist focus":[1.45,1.6,0.9]}[layout]
    left,center,right=st.columns(ratios,gap="small")
    default="BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AMRT.JK, AAPL, MSFT, NVDA, GOOGL"
    with left:
        section("Watchlist")
        if "ulil_market_watchlist" not in st.session_state:
            st.session_state.ulil_market_watchlist = _parse_watchlist(default)
        saved_watchlist = st.session_state.ulil_market_watchlist
        raw_watchlist = st.text_area(
            "Instruments (comma-separated)",
            value=", ".join(saved_watchlist),
            height=105,
            key="market_watch_symbols",
        )
        symbols = _parse_watchlist(raw_watchlist)
        save_col, export_col = st.columns(2)
        with save_col:
            if st.button("SAVE WATCHLIST", key="save_market_watchlist", use_container_width=True):
                st.session_state.ulil_market_watchlist = symbols
                st.success(f"{len(symbols)} symbols saved for this session.")
        with export_col:
            st.download_button(
                "EXPORT CSV",
                pd.DataFrame({"Symbol": symbols}).to_csv(index=False).encode("utf-8"),
                "ulil_watchlist.csv",
                "text/csv",
                use_container_width=True,
            )
        watch=[]
        latest_prices={}
        for s in symbols:
            q=close_series(history(s,"5d"))
            if len(q)>1:
                last=float(q.iloc[-1])
                latest_prices[s]=last
                watch.append({"Symbol":s,"Last":last,"Chg %":(last/float(q.iloc[-2])-1)*100})
            elif len(q)==1:
                latest_prices[s]=float(q.iloc[-1])
                watch.append({"Symbol":s,"Last":float(q.iloc[-1]),"Chg %":np.nan})
            else:
                watch.append({"Symbol":s,"Last":np.nan,"Chg %":np.nan})
        if watch:
            wf=pd.DataFrame(watch)
            st.dataframe(wf,use_container_width=True,hide_index=True,height=340,
                         column_config={"Last":st.column_config.NumberColumn(format="%.2f"),"Chg %":st.column_config.NumberColumn(format="%+.2f%%")})
        else:
            st.info("Tambahkan ticker untuk membangun watchlist.")
        options = symbols or saved_watchlist
        selected=st.selectbox("Selected instrument",options,index=0 if options else None,key="market_selected")

        with st.expander("PRICE ALERTS", expanded=False):
            st.caption("Threshold alerts are checked when this page refreshes; they are not push notifications or continuous streaming alerts.")
            if "ulil_market_price_alerts" not in st.session_state:
                st.session_state.ulil_market_price_alerts = []
            if options:
                with st.form("market_price_alert_form"):
                    alert_symbol=st.selectbox("Instrument",options,key="market_alert_symbol")
                    alert_condition=st.radio("Trigger when price is",["Above","Below"],horizontal=True,key="market_alert_condition")
                    suggested=float(latest_prices.get(alert_symbol,1000.0))
                    if not np.isfinite(suggested) or suggested <= 0:
                        suggested=1000.0
                    alert_target=float(st.number_input("Target price",min_value=0.000001,value=suggested,format="%.4f",key="market_alert_target"))
                    add_alert=st.form_submit_button("ADD PRICE ALERT",use_container_width=True)
                if add_alert:
                    st.session_state.ulil_market_price_alerts.append({
                        "Ticker":alert_symbol,"Condition":alert_condition,"Target":alert_target
                    })
                    st.success(f"Alert added for {alert_symbol}.")
            alerts=st.session_state.ulil_market_price_alerts
            if alerts:
                alert_rows=[]
                triggered=[]
                for idx, alert in enumerate(alerts):
                    last=latest_prices.get(alert["Ticker"])
                    state=_price_alert_status(last,alert["Condition"],alert["Target"])
                    alert_rows.append({
                        "Ticker":alert["Ticker"],"Condition":alert["Condition"],
                        "Target":alert["Target"],"Last":last,"Status":state,
                    })
                    if state=="TRIGGERED":
                        triggered.append(f'{alert["Ticker"]} {alert["Condition"].lower()} {fmt(alert["Target"])} (last {fmt(last)})')
                st.dataframe(pd.DataFrame(alert_rows),use_container_width=True,hide_index=True)
                if triggered:
                    st.warning("PRICE ALERT TRIGGERED · " + " | ".join(triggered))
                if st.button("CLEAR ALL PRICE ALERTS",key="clear_market_alerts"):
                    st.session_state.ulil_market_price_alerts=[]
                    st.rerun()
            else:
                st.info("Belum ada price alert aktif.")
    with center:
        section("Price action")
        period=st.selectbox("Chart range",["1mo","3mo","6mo","1y","2y","5y"],index=3,key="market_chart_period")
        chart_data=history(selected,period) if selected else pd.DataFrame()
        price_chart(chart_data,selected or "Instrument")
        if not chart_data.empty:
            close=close_series(chart_data)
            tech=technical_frame(close)
            m1,m2,m3=st.columns(3)
            with m1: metric("LAST",fmt(close.iloc[-1]),selected)
            with m2: metric("RSI 14",fmt(tech.RSI14.iloc[-1]),"Momentum")
            with m3: metric("VOL. ANN.",fmt(close.pct_change().std()*np.sqrt(252)*100,1,"%"),"Historical")
    with right:
        section("Instrument details")
        inf=info(selected) if selected else {}
        st.markdown(f"**{inf.get('longName',selected or '—')}**")
        details=[("Exchange",inf.get("fullExchangeName") or inf.get("exchange")),
                 ("Currency",inf.get("currency")),("Open",fmt(inf.get("open"))),
                 ("Previous close",fmt(inf.get("previousClose"))),("Day range",f'{fmt(inf.get("dayLow"))} – {fmt(inf.get("dayHigh"))}'),
                 ("Volume",fmt(inf.get("volume"),0)),("Avg. volume",fmt(inf.get("averageVolume"),0)),
                 ("Market cap",fmt(inf.get("marketCap"),0)),("P/E",fmt(inf.get("trailingPE"))),
                 ("P/B",fmt(inf.get("priceToBook"))),("52W high",fmt(inf.get("fiftyTwoWeekHigh"))),
                 ("52W low",fmt(inf.get("fiftyTwoWeekLow"))),("Sector",inf.get("sector")),("Industry",inf.get("industry"))]
        for label,value in details:
            st.markdown(f'<div style="display:flex;justify-content:space-between;border-bottom:1px solid {LINE};padding:6px 0;font-size:.75rem"><span style="color:{MUTED}">{label}</span><b>{value if value is not None else "—"}</b></div>',unsafe_allow_html=True)
        section("Market depth / top of book")
        bid, ask = inf.get("bid"), inf.get("ask")
        bid_size, ask_size = inf.get("bidSize"), inf.get("askSize")
        if bid is not None or ask is not None:
            depth_cols=st.columns(2)
            with depth_cols[0]:
                metric("BEST BID",fmt(bid),f"Size: {fmt(bid_size,0)}" if bid_size is not None else "Size not supplied")
            with depth_cols[1]:
                metric("BEST ASK",fmt(ask),f"Size: {fmt(ask_size,0)}" if ask_size is not None else "Size not supplied")
            if bid is not None and ask is not None and float(bid)+float(ask)>0:
                st.caption(f"Indicative spread: {fmt(float(ask)-float(bid))} · {fmt((float(ask)-float(bid))/((float(ask)+float(bid))/2)*100,3,'%')} of mid")
            st.caption("Provider snapshot only: best bid/ask is not a full order book and may be delayed.")
        else:
            st.info("Full order-book depth is not supplied by the current Yahoo Finance data connection. No synthetic bid/ask ladder is displayed.")
        st.caption(inf.get("shortBusinessSummary","")[:300] if inf.get("shortBusinessSummary") else "Instrument profile supplied by data provider.")
    st.markdown('<div class="section-line">SECTOR / EQUITY HEATMAP</div>', unsafe_allow_html=True)
    universe=st.selectbox("Universe",["IDX liquid sample","US mega-cap sample"],index=0,key="heat_universe")
    basket=["BBCA.JK","BBRI.JK","BMRI.JK","TLKM.JK","ASII.JK","AMRT.JK","ICBP.JK","INDF.JK","ANTM.JK","ADRO.JK"] if universe=="IDX liquid sample" else ["AAPL","MSFT","NVDA","AMZN","GOOGL","META","TSLA","JPM","AVGO","WMT"]
    heat=[]
    for s in basket:
        q=close_series(history(s,"5d"))
        if len(q)>1:
            heat.append({"Ticker":s,"Last":float(q.iloc[-1]),"Change %":float((q.iloc[-1]/q.iloc[-2]-1)*100)})
    if heat:
        hf=pd.DataFrame(heat).sort_values("Change %",ascending=False)
        fig=go.Figure(go.Treemap(
            labels=hf["Ticker"].tolist(),parents=[""]*len(hf),values=[1]*len(hf),
            text=[f'{v:+.2f}%' for v in hf["Change %"]],
            customdata=hf[["Last","Change %"]].to_numpy(),
            textinfo="label+text",textfont=dict(size=14),
            marker=dict(colors=hf["Change %"].tolist(),colorscale=[[0,"#b94d55"],[0.5,"#263545"],[1,"#36a477"]],
                        cmid=0,line=dict(color=BG,width=2)),
            hovertemplate="<b>%{label}</b><br>Last: %{customdata[0]:,.2f}<br>Change: %{customdata[1]:+.2f}%<extra></extra>",
            tiling=dict(packing="squarify")
        ))
        fig.update_layout(template="plotly_dark",height=340,margin=dict(l=5,r=5,t=5,b=5),
                          paper_bgcolor=BG,font=dict(color="#f1f5f9",size=14))
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(hf,use_container_width=True,hide_index=True,
                     column_config={"Last":st.column_config.NumberColumn(format="%.2f"),
                                    "Change %":st.column_config.NumberColumn(format="%+.2f%%")})
    else:
        st.info("Data perubahan harga belum tersedia untuk universe ini.")
    st.caption("Angka perubahan harian ditampilkan di setiap tile. Quotes dapat tertunda; universe ini merupakan sampel pilihan, bukan seluruh bursa.")


def screener_page():
    st.title("ADVANCED EQUITY SCREENER")
    st.caption("Fundamental, technical, valuation and liquidity filters. Provider fields may be unavailable for some IDX / US instruments.")
    with st.expander("Universe and filters",expanded=True):
        raw=st.text_area("Ticker universe (comma-separated)",
            "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AMRT.JK, ANTM.JK, ADRO.JK, AAPL, MSFT, NVDA, GOOGL, AMZN, META",
            height=85,key="screener_universe")
        c1,c2,c3,c4=st.columns(4)
        with c1: period=st.selectbox("History",["3mo","6mo","1y","2y"],index=2,key="screener_period")
        with c2: min_market_cap=st.number_input("Minimum market cap",min_value=0,value=0,step=1000000000,key="scr_min_cap")
        with c3: max_pe=st.number_input("Maximum P/E (0 = ignore)",min_value=0.0,value=0.0,step=1.0,key="scr_max_pe")
        with c4: min_avg_volume=st.number_input("Minimum average volume",min_value=0,value=0,step=10000,key="scr_min_volume")
        c5,c6,c7,c8=st.columns(4)
        with c5: min_change=st.number_input("Minimum daily change %",value=-100.0,step=1.0,key="scr_min_change")
        with c6: max_change=st.number_input("Maximum daily change %",value=100.0,step=1.0,key="scr_max_change")
        with c7: rsi_floor=st.number_input("RSI minimum",min_value=0.0,max_value=100.0,value=0.0,step=5.0,key="scr_rsi_floor")
        with c8: rsi_ceiling=st.number_input("RSI maximum",min_value=0.0,max_value=100.0,value=100.0,step=5.0,key="scr_rsi_ceiling")
        trend_filter=st.selectbox("Trend filter",["All","Close above MA50","Close below MA50"],key="scr_trend")
    symbols=list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:60]
    if not symbols:
        st.info("Masukkan ticker untuk memulai screening."); return
    if st.button("RUN ADVANCED SCREENER",type="primary",key="run_screener"):
        rows=[]
        progress=st.progress(0.0,text="Scanning market universe…")
        for i,symbol in enumerate(symbols):
            d=history(symbol,period); close=close_series(d)
            if len(close)>=2:
                inf=info(symbol); tech=technical_frame(close)
                last=float(close.iloc[-1]); prev=float(close.iloc[-2])
                avg_vol=float(d["Volume"].tail(20).mean()) if "Volume" in d and d["Volume"].notna().any() else np.nan
                rows.append({
                    "Ticker":symbol,"Last":last,"Change %":(last/prev-1)*100,
                    "RSI 14":float(tech["RSI14"].iloc[-1]) if pd.notna(tech["RSI14"].iloc[-1]) else np.nan,
                    "MA20":float(tech["MA20"].iloc[-1]) if pd.notna(tech["MA20"].iloc[-1]) else np.nan,
                    "MA50":float(tech["MA50"].iloc[-1]) if pd.notna(tech["MA50"].iloc[-1]) else np.nan,
                    "Avg Volume 20D":avg_vol,"P/E":inf.get("trailingPE"),
                    "Forward P/E":inf.get("forwardPE"),"P/B":inf.get("priceToBook"),
                    "Market Cap":inf.get("marketCap"),"Profit Margin":inf.get("profitMargins"),
                    "ROE":inf.get("returnOnEquity"),"Debt/Equity":inf.get("debtToEquity"),
                    "Dividend Yield":inf.get("dividendYield")})
            progress.progress((i+1)/len(symbols),text=f"Scanning {symbol} · {i+1}/{len(symbols)}")
        progress.empty()
        st.session_state["screener_results"]=pd.DataFrame(rows)
    results=st.session_state.get("screener_results",pd.DataFrame())
    if results.empty:
        st.info("Tekan RUN ADVANCED SCREENER untuk mengambil data."); return
    filtered=results.copy()
    filtered=filtered[(filtered["Change %"]>=min_change)&(filtered["Change %"]<=max_change)]
    filtered=filtered[(filtered["RSI 14"].fillna(-1)>=rsi_floor)&(filtered["RSI 14"].fillna(101)<=rsi_ceiling)]
    if min_market_cap>0: filtered=filtered[filtered["Market Cap"].fillna(0)>=min_market_cap]
    if max_pe>0: filtered=filtered[filtered["P/E"].notna()&(filtered["P/E"]>0)&(filtered["P/E"]<=max_pe)]
    if min_avg_volume>0: filtered=filtered[filtered["Avg Volume 20D"].fillna(0)>=min_avg_volume]
    if trend_filter=="Close above MA50": filtered=filtered[filtered["Last"]>filtered["MA50"]]
    elif trend_filter=="Close below MA50": filtered=filtered[filtered["Last"]<filtered["MA50"]]
    filtered=filtered.sort_values("Change %",ascending=False)
    k=st.columns(4)
    with k[0]: metric("SCANNED",len(results),"With price history")
    with k[1]: metric("MATCHED",len(filtered),"After active filters")
    with k[2]: metric("ADVANCERS",int((results["Change %"]>0).sum()),"Daily change > 0%")
    with k[3]: metric("AVG CHANGE",fmt(results["Change %"].mean(),2,"%"),"Original universe")
    st.dataframe(filtered,use_container_width=True,hide_index=True,
        column_config={
            "Last":st.column_config.NumberColumn(format="%.2f"),
            "Change %":st.column_config.NumberColumn(format="%+.2f%%"),
            "RSI 14":st.column_config.NumberColumn(format="%.1f"),
            "MA20":st.column_config.NumberColumn(format="%.2f"),
            "MA50":st.column_config.NumberColumn(format="%.2f"),
            "Avg Volume 20D":st.column_config.NumberColumn(format="%.0f"),
            "P/E":st.column_config.NumberColumn(format="%.2f"),
            "Forward P/E":st.column_config.NumberColumn(format="%.2f"),
            "P/B":st.column_config.NumberColumn(format="%.2f"),
            "Market Cap":st.column_config.NumberColumn(format="%.0f"),
            "Profit Margin":st.column_config.NumberColumn(format="%.2f%%"),
            "ROE":st.column_config.NumberColumn(format="%.2f%%"),
            "Dividend Yield":st.column_config.NumberColumn(format="%.2f%%")})
    st.download_button("DOWNLOAD SCREEN RESULTS (CSV)",filtered.to_csv(index=False).encode("utf-8"),
        file_name="ulil_advanced_equity_screener.csv",mime="text/csv",use_container_width=True)
    st.caption("P/E, P/B, margin, ROE and dividend yield use provider-reported fields. Missing values are not treated as zero fundamentals. Liquidity filter uses 20-day average share volume, not monetary turnover.")


def global_intelligence_page():
    st.title("GLOBAL MARKET INTELLIGENCE")
    st.caption("Cross-asset monitor · Provider-dependent quotes · Refresh data before use.")
    if st.button("↻ REFRESH GLOBAL DATA",key="refresh_global"):
        st.cache_data.clear(); st.rerun()
    tabs=st.tabs(["Global Indices","FX Monitor","Bond Monitor","Commodities","Economic Calendar"])
    index_list=[("S&P 500","^GSPC"),("NASDAQ Composite","^IXIC"),("Dow Jones","^DJI"),("Russell 2000","^RUT"),
                ("IDX Composite","^JKSE"),("Nikkei 225","^N225"),("Hang Seng","^HSI"),("Shanghai Composite","000001.SS"),
                ("FTSE 100","^FTSE"),("DAX","^GDAXI"),("CAC 40","^FCHI"),("Euro Stoxx 50","^STOXX50E"),
                ("Nifty 50","^NSEI"),("KOSPI","^KS11"),("ASX 200","^AXJO")]
    with tabs[0]:
        section("Global equity indices")
        rows=[]
        for name,sym in index_list:
            c=close_series(history(sym,"5d"))
            if len(c)>1: rows.append({"Index":name,"Ticker":sym,"Last":c.iloc[-1],"Change %":(c.iloc[-1]/c.iloc[-2]-1)*100})
            else: rows.append({"Index":name,"Ticker":sym,"Last":np.nan,"Change %":np.nan})
        idf=pd.DataFrame(rows)
        st.dataframe(idf,use_container_width=True,hide_index=True,column_config={
            "Last":st.column_config.NumberColumn(format="%.2f"),
            "Change %":st.column_config.NumberColumn(format="%+.2f%%")})
        valid=idf.dropna(subset=["Change %"])
        if not valid.empty:
            fig=px.bar(valid.sort_values("Change %"),x="Change %",y="Index",orientation="h",color="Change %",color_continuous_scale="RdYlGn")
            fig.update_layout(template="plotly_dark",paper_bgcolor=BG,plot_bgcolor=BG,height=480)
            st.plotly_chart(fig,use_container_width=True)
    with tabs[1]:
        section("Major FX pairs")
        fx=[("EUR/USD","EURUSD=X"),("GBP/USD","GBPUSD=X"),("USD/JPY","JPY=X"),("USD/CHF","CHF=X"),
            ("AUD/USD","AUDUSD=X"),("USD/CAD","CAD=X"),("USD/IDR","IDR=X"),("USD/CNY","CNY=X"),
            ("USD/SGD","SGD=X"),("USD/HKD","HKD=X")]
        rows=[]
        for name,sym in fx:
            c=close_series(history(sym,"5d"))
            rows.append({"Pair":name,"Provider symbol":sym,"Last":c.iloc[-1] if len(c) else np.nan,
                         "Change %":(c.iloc[-1]/c.iloc[-2]-1)*100 if len(c)>1 else np.nan})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True,
            column_config={"Last":st.column_config.NumberColumn(format="%.5f"),"Change %":st.column_config.NumberColumn(format="%+.3f%%")})
        st.caption("FX quotes are indicative provider data. Pair conventions and availability can vary by symbol.")
    with tabs[2]:
        section("Rates and fixed-income proxies")
        rate_symbols=[("US 13-week Treasury yield","^IRX","Index yield quote"),
                      ("US 5-year Treasury yield","^FVX","Index yield quote"),
                      ("US 10-year Treasury yield","^TNX","Index yield quote"),
                      ("US 30-year Treasury yield","^TYX","Index yield quote"),
                      ("US 7–10Y Treasury ETF","IEF","Bond ETF price proxy"),
                      ("US 20+Y Treasury ETF","TLT","Bond ETF price proxy"),
                      ("Short Treasury ETF","SHY","Bond ETF price proxy"),
                      ("USD emerging-market bond ETF","EMB","Bond ETF price proxy")]
        rows=[]
        for name,sym,note in rate_symbols:
            c=close_series(history(sym,"5d"))
            rows.append({"Instrument":name,"Ticker":sym,"Last":c.iloc[-1] if len(c) else np.nan,
                         "Change %":(c.iloc[-1]/c.iloc[-2]-1)*100 if len(c)>1 else np.nan,"Type":note})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True,
            column_config={"Last":st.column_config.NumberColumn(format="%.4f"),"Change %":st.column_config.NumberColumn(format="%+.3f%%")})
        st.caption("Treasury index symbols quote yields; ETFs quote market prices and are not yields. No Indonesian government bond yield feed is connected.")
    with tabs[3]:
        section("Commodities")
        commodities=[("Gold","GC=F","Futures"),("Silver","SI=F","Futures"),("Crude Oil WTI","CL=F","Futures"),
                     ("Brent Crude","BZ=F","Futures"),("Natural Gas","NG=F","Futures"),("Copper","HG=F","Futures"),
                     ("Corn","ZC=F","Futures"),("Wheat","ZW=F","Futures"),("Soybeans","ZS=F","Futures")]
        rows=[]
        for name,sym,kind in commodities:
            c=close_series(history(sym,"5d"))
            rows.append({"Commodity":name,"Ticker":sym,"Last":c.iloc[-1] if len(c) else np.nan,
                         "Change %":(c.iloc[-1]/c.iloc[-2]-1)*100 if len(c)>1 else np.nan,"Instrument":kind})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True,
            column_config={"Last":st.column_config.NumberColumn(format="%.3f"),"Change %":st.column_config.NumberColumn(format="%+.3f%%")})
        st.caption("Coal and LME nickel are not represented by reliable standard Yahoo Finance spot symbols in this module; they are deliberately not replaced with invented prices.")
        custom=st.text_input("Optional additional Yahoo Finance commodity ticker","",key="custom_commodity").strip().upper()
        if custom:
            c=close_series(history(custom,"1mo"))
            if len(c): metric(custom,fmt(c.iloc[-1]),f"{(c.iloc[-1]/c.iloc[-2]-1)*100:+.2f}% · provider quote")
            else: st.warning("No quote returned for this custom symbol.")
    with tabs[4]:
        section("Economic calendar")
        st.info("Tidak ada live economic-calendar feed yang terhubung. Unggah CSV dari sumber resmi/penyedia data Anda; aplikasi tidak membuat jadwal atau tingkat dampak sendiri.")
        template=pd.DataFrame(columns=["Date","Country","Event","Impact","Actual","Forecast","Previous","Source"])
        st.download_button("DOWNLOAD CSV TEMPLATE",template.to_csv(index=False).encode("utf-8"),
            file_name="economic_calendar_template.csv",mime="text/csv")
        uploaded=st.file_uploader("Import economic calendar CSV",type=["csv"],key="economic_calendar_upload")
        if uploaded is not None:
            try:
                cal=pd.read_csv(uploaded)
                required=["Date","Country","Event","Impact"]
                missing=[x for x in required if x not in cal.columns]
                if missing: st.error("Kolom wajib tidak ditemukan: "+", ".join(missing))
                else:
                    cal["Date"]=pd.to_datetime(cal["Date"],errors="coerce")
                    cal=cal.dropna(subset=["Date"]).sort_values("Date")
                    impact=st.multiselect("Impact filter",sorted(cal["Impact"].dropna().astype(str).unique().tolist()),
                                          default=sorted(cal["Impact"].dropna().astype(str).unique().tolist()))
                    view=cal[cal["Impact"].astype(str).isin(impact)]
                    st.dataframe(view,use_container_width=True,hide_index=True)
                    st.download_button("EXPORT FILTERED CALENDAR",view.to_csv(index=False).encode("utf-8"),
                        file_name="economic_calendar_filtered.csv",mime="text/csv")
            except Exception as exc: st.error(f"CSV tidak dapat dibaca: {exc}")
        st.caption("Gunakan kalender dari sumber resmi seperti bank sentral atau lembaga statistik; cantumkan kolom Source untuk jejak data.")

def quant_research_page():
    st.title("QUANT RESEARCH")
    st.caption("Time-series diagnostics, technical indicators, volatility and strategy analytics.")
    a,b,c=st.columns([1.2,1,1])
    with a: symbols_raw=st.text_input("Instruments (comma-separated)","BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK",key="quant_symbols")
    with b: period=st.selectbox("Research window",["3mo","6mo","1y","2y","5y"],index=2,key="quant_period")
    with c: benchmark=st.text_input("Benchmark","^JKSE",key="quant_benchmark").strip().upper()
    symbols=list(dict.fromkeys(x.strip().upper() for x in symbols_raw.split(",") if x.strip()))[:20]
    if not symbols: st.info("Masukkan minimal satu ticker."); return
    tabs=st.tabs(["Technical Matrix","Correlation","Volatility & Risk","Strategy Diagnostics"])
    with tabs[0]:
        selected=st.selectbox("Instrument",symbols,key="quant_selected")
        close=close_series(history(selected,period))
        if close.empty: st.warning("Price history unavailable.")
        else:
            tech=technical_frame(close)
            last=tech.iloc[-1]
            k=st.columns(5)
            with k[0]: metric("RSI 14",fmt(last["RSI14"]),"Momentum oscillator")
            with k[1]: metric("MACD",fmt(last["MACD"]),"EMA12 − EMA26")
            with k[2]: metric("MA20",fmt(last["MA20"]),"Trend")
            with k[3]: metric("MA50",fmt(last["MA50"]),"Trend")
            with k[4]: metric("BB WIDTH",fmt((last["BB Upper"]-last["BB Lower"])/last["BB Middle"]*100 if pd.notna(last["BB Middle"]) and last["BB Middle"] else np.nan,2,"%"),"20D Bollinger width")
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=tech.index,y=tech["Close"],name="Close"))
            fig.add_trace(go.Scatter(x=tech.index,y=tech["MA20"],name="MA20"))
            fig.add_trace(go.Scatter(x=tech.index,y=tech["MA50"],name="MA50"))
            fig.update_layout(template="plotly_dark",paper_bgcolor=BG,plot_bgcolor=BG,height=370)
            st.plotly_chart(fig,use_container_width=True)
            st.line_chart(tech[["RSI14","MACD","MACD Signal"]].tail(180),use_container_width=True)
            st.dataframe(tech.tail(20).sort_index(ascending=False),use_container_width=True)
    with tabs[1]:
        prices=download_prices(symbols,period)
        rets=prices.pct_change().dropna(how="all")
        if len(rets.columns)>=2 and not rets.empty:
            corr=rets.corr()
            fig=px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdYlGn",aspect="auto")
            fig.update_layout(template="plotly_dark",paper_bgcolor=BG,height=max(400,35*len(corr)))
            st.plotly_chart(fig,use_container_width=True)
            st.dataframe(corr,use_container_width=True)
            st.caption(f"Pairwise correlation uses {len(rets)} aligned daily return observations; correlations are historical, not causal.")
        else: st.warning("Minimal dua instrumen dengan data return yang beririsan diperlukan.")
    with tabs[2]:
        prices=download_prices(symbols,period)
        rets=prices.pct_change().dropna(how="all")
        if not rets.empty:
            rows=[]
            for sym in rets:
                r=rets[sym].dropna()
                rows.append({"Ticker":sym,"Ann. Volatility %":r.std()*np.sqrt(252)*100,
                    "Downside Volatility %":r[r<0].std()*np.sqrt(252)*100 if len(r[r<0])>1 else np.nan,
                    "Max Drawdown %":((1+r).cumprod()/(1+r).cumprod().cummax()-1).min()*100,
                    "VaR 95% Daily %":r.quantile(.05)*100,"CVaR 95% Daily %":r[r<=r.quantile(.05)].mean()*100})
            risk=pd.DataFrame(rows).sort_values("Ann. Volatility %",ascending=False)
            st.dataframe(risk,use_container_width=True,hide_index=True)
            fig=px.bar(risk,x="Ticker",y="Ann. Volatility %",color="Ann. Volatility %",color_continuous_scale="RdYlGn_r")
            fig.update_layout(template="plotly_dark",paper_bgcolor=BG,height=350)
            st.plotly_chart(fig,use_container_width=True)
            st.caption("VaR/CVaR dihitung secara historis dari return harian; tidak menjamin batas kerugian masa depan.")
        else: st.warning("Tidak ada data return yang cukup.")
    with tabs[3]:
        selected=st.selectbox("Strategy instrument",symbols,key="quant_strategy_symbol")
        fast=int(st.number_input("Fast moving average",min_value=2,max_value=100,value=20,key="quant_fast"))
        slow=int(st.number_input("Slow moving average",min_value=5,max_value=300,value=50,key="quant_slow"))
        cost=float(st.number_input("One-way transaction cost (%)",min_value=0.0,max_value=2.0,value=0.10,step=0.05,key="quant_cost"))
        close=close_series(history(selected,period))
        if len(close)<slow+5: st.warning("Insufficient history for selected windows.")
        else:
            signal=(close.rolling(fast).mean()>close.rolling(slow).mean()).astype(float)
            position=signal.shift(1).fillna(0)
            asset_ret=close.pct_change().fillna(0)
            turnover=position.diff().abs().fillna(position.abs())
            strategy_ret=position*asset_ret-turnover*cost/100
            bh=asset_ret
            sm=returns_metrics(strategy_ret); bm=returns_metrics(bh)
            k=st.columns(4)
            with k[0]: metric("STRATEGY",fmt(sm.get("Total Return %"),2,"%"),"MA crossover")
            with k[1]: metric("BUY & HOLD",fmt(bm.get("Total Return %"),2,"%"),"Same instrument")
            with k[2]: metric("STRATEGY SHARPE",fmt(sm.get("Sharpe")),"Risk-adjusted")
            with k[3]: metric("MAX DRAWDOWN",fmt(sm.get("Max Drawdown %"),2,"%"),"Strategy")
            curves=pd.DataFrame({"MA Strategy":(1+strategy_ret).cumprod(),"Buy & Hold":(1+bh).cumprod()})
            st.line_chart(curves,use_container_width=True)
            st.dataframe(pd.DataFrame({"Metric":list(sm.keys()),"Strategy":[sm[x] for x in sm],"Buy & Hold":[bm.get(x,np.nan) for x in sm]}),use_container_width=True,hide_index=True)
            st.caption("Illustrative historical diagnostic only. No out-of-sample validation, slippage model, taxes or order execution.")
            
def workspace_page():
    st.title("WORKSPACE LAYOUT")
    st.caption("Preset panel arrangements for the Streamlit terminal. Panels are arranged by columns; native Qt-style drag docking is not supported by Streamlit.")
    preset=st.radio("Workspace preset",["Market Desk","Research Desk","Portfolio & Risk","Macro Desk"],horizontal=True,key="workspace_preset")
    if preset=="Market Desk":
        left,mid,right=st.columns([1.0,2.0,1.0])
        with left:
            section("Watchlist")
            raw=st.text_area("Tickers","BBCA.JK, BBRI.JK, BMRI.JK, AAPL, MSFT",height=100,key="ws_market_symbols")
            for sym in [x.strip().upper() for x in raw.split(",") if x.strip()][:8]:
                c=close_series(history(sym,"5d"))
                st.write(f"**{sym}** · {fmt(c.iloc[-1]) if len(c) else '—'}")
        with mid:
            section("Primary chart")
            sym=st.text_input("Chart symbol","BBCA.JK",key="ws_market_chart").strip().upper()
            price_chart(history(sym,"1y"),sym)
        with right:
            section("Instrument snapshot")
            sym2=st.text_input("Details symbol","BBCA.JK",key="ws_market_details").strip().upper()
            inf=info(sym2)
            for label,key in [("Name","longName"),("Exchange","exchange"),("Currency","currency"),("Market cap","marketCap"),("P/E","trailingPE"),("P/B","priceToBook")]:
                st.write(f"**{label}:** {inf.get(key,'—')}")
    elif preset=="Research Desk":
        left,right=st.columns([1.5,1])
        with left:
            section("Research chart")
            sym=st.text_input("Research ticker","AAPL",key="ws_research_symbol").strip().upper()
            d=history(sym,"2y"); price_chart(d,sym)
        with right:
            section("Technical matrix")
            c=close_series(d) if "d" in locals() else pd.Series(dtype=float)
            if not c.empty: st.dataframe(technical_frame(c).tail(15),use_container_width=True)
            else: st.info("No technical history available.")
    elif preset=="Portfolio & Risk":
        left,right=st.columns(2)
        with left:
            section("Portfolio universe")
            raw=st.text_input("Tickers","BBCA.JK, BBRI.JK, BMRI.JK",key="ws_portfolio_symbols")
            syms=[x.strip().upper() for x in raw.split(",") if x.strip()]
            prices=download_prices(syms,"1y")
            st.dataframe(prices.tail(10),use_container_width=True)
        with right:
            section("Correlation panel")
            if len(prices.columns)>1:
                corr=prices.pct_change().corr()
                fig=px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdYlGn")
                fig.update_layout(template="plotly_dark",paper_bgcolor=BG,height=400)
                st.plotly_chart(fig,use_container_width=True)
            else: st.info("Add at least two symbols with data.")
    else:
        left,right=st.columns([1.2,1])
        with left:
            section("Macro indices")
            symbols=["^GSPC","^IXIC","^JKSE","^N225","^FTSE","^GDAXI"]
            rows=[]
            for sym in symbols:
                c=close_series(history(sym,"5d"))
                rows.append({"Ticker":sym,"Last":c.iloc[-1] if len(c) else np.nan,
                             "Change %":(c.iloc[-1]/c.iloc[-2]-1)*100 if len(c)>1 else np.nan})
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        with right:
            section("Commodities")
            for sym in ["GC=F","CL=F","BZ=F","HG=F"]:
                c=close_series(history(sym,"5d"))
                st.write(f"**{sym}** · {fmt(c.iloc[-1]) if len(c) else 'Unavailable'}")


def equity_page():
    st.title("EQUITY RESEARCH")
    top=st.columns([1,1,1])
    with top[0]: symbol=st.text_input("Ticker / Symbol","BBCA.JK").strip().upper()
    with top[1]: period=st.selectbox("Price history",["6mo","1y","2y","5y","10y"],index=1)
    with top[2]: currency=st.selectbox("Financial statement view",["Annual","Quarterly"])
    if not symbol: return
    t=yf.Ticker(symbol); d=history(symbol,period); inf=info(symbol); close=close_series(d)
    if close.empty: st.error("Ticker tidak ditemukan atau provider tidak mengembalikan data."); return
    prev=close.iloc[-2] if len(close)>1 else close.iloc[-1]
    cols=st.columns(5)
    vals=[("LAST PRICE",fmt(close.iloc[-1]),f"{(close.iloc[-1]/prev-1)*100:+.2f}% day"),
          ("MARKET CAP",fmt(inf.get("marketCap"),0),"Provider reported"),
          ("P/E TTM",fmt(inf.get("trailingPE")),"Trailing"),
          ("P/B",fmt(inf.get("priceToBook")),"If available"),
          ("DIVIDEND YIELD",fmt((inf.get("dividendYield") or 0)*100,2,"%"),"Provider reported")]
    for col,(a,b,c) in zip(cols,vals):
        with col: metric(a,b,c)
    section("Price chart · moving averages")
    price_chart(d,symbol)
    tabs=st.tabs(["Company Profile","Financial Statements","Fundamental Ratios","Technical Indicators","Valuation"])
    with tabs[0]:
        a,b=st.columns([1.4,1])
        with a:
            st.subheader(inf.get("longName",symbol))
            st.write(inf.get("longBusinessSummary") or "Company description is not available from this provider.")
        with b:
            profile={k:inf.get(k) for k in ["sector","industry","country","website","currency","exchange","fullTimeEmployees","city"] if inf.get(k) is not None}
            st.json(profile)
    with tabs[1]:
        inc,bal,cf=statements(symbol)
        if currency=="Quarterly":
            try: inc=t.quarterly_income_stmt; bal=t.quarterly_balance_sheet; cf=t.quarterly_cashflow
            except Exception: pass
        for label,frame in [("Income Statement",inc),("Balance Sheet",bal),("Cash Flow",cf)]:
            st.subheader(label)
            if frame is not None and not frame.empty: st.dataframe(frame,use_container_width=True)
            else: st.info(f"{label}: data belum tersedia dari provider.")
    with tabs[2]:
        ratio_rows=[
            ("Trailing P/E",inf.get("trailingPE")),("Forward P/E",inf.get("forwardPE")),("Price / Book",inf.get("priceToBook")),
            ("PEG",inf.get("pegRatio")),("Profit Margin",inf.get("profitMargins")),("Operating Margin",inf.get("operatingMargins")),
            ("Gross Margin",inf.get("grossMargins")),("ROA",inf.get("returnOnAssets")),("ROE",inf.get("returnOnEquity")),
            ("Debt / Equity",inf.get("debtToEquity")),("Current Ratio",inf.get("currentRatio")),("Quick Ratio",inf.get("quickRatio")),
            ("Revenue Growth",inf.get("revenueGrowth")),("Earnings Growth",inf.get("earningsGrowth")),("Beta",inf.get("beta")),
            ("Enterprise Value",inf.get("enterpriseValue")),("EV / EBITDA",inf.get("enterpriseToEbitda"))]
        rf=pd.DataFrame([{"Ratio":k,"Value":fmt(v*100,2,"%") if k in ["Profit Margin","Operating Margin","Gross Margin","ROA","ROE","Revenue Growth","Earnings Growth"] and v is not None else fmt(v)} for k,v in ratio_rows])
        st.dataframe(rf,use_container_width=True,hide_index=True)
        st.caption("Rasio ditampilkan sesuai field yang disediakan Yahoo Finance; definisi dan periode dapat berbeda antar emiten.")
    with tabs[3]:
        tech=technical_frame(close)
        a,b,c=st.columns(3)
        with a: metric("RSI 14",fmt(tech.RSI14.iloc[-1]),"Above 70 = overbought convention")
        with b: metric("MACD",fmt(tech.MACD.iloc[-1]),"EMA 12 − EMA 26")
        with c: metric("VOLATILITY (ANN.)",fmt(close.pct_change().std()*np.sqrt(252)*100,2,"%"),"Historical")
        st.line_chart(tech[["RSI14"]].tail(180),use_container_width=True)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=tech.index,y=tech.Close,name="Close"))
        fig.add_trace(go.Scatter(x=tech.index,y=tech["BB Upper"],name="Bollinger upper"))
        fig.add_trace(go.Scatter(x=tech.index,y=tech["BB Middle"],name="BB middle"))
        fig.add_trace(go.Scatter(x=tech.index,y=tech["BB Lower"],name="Bollinger lower"))
        fig.update_layout(template="plotly_dark",height=360,paper_bgcolor=BG,plot_bgcolor=BG)
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(tech.tail(15).sort_index(ascending=False),use_container_width=True)
    with tabs[4]:
        st.caption("Model valuasi sederhana berbasis EPS × P/E asumsi. Bukan target harga resmi dan bukan pengganti DCF penuh.")
        eps=inf.get("trailingEps")
        a,b=st.columns(2)
        with a: assumed_pe=st.number_input("Assumed fair P/E",min_value=1.0,max_value=100.0,value=float(np.clip(inf.get("trailingPE") or 15,1,100)),step=0.5)
        with b: margin=float(st.number_input("Margin of safety (%)",min_value=0.0,max_value=80.0,value=20.0,step=1.0))
        if eps is not None and np.isfinite(float(eps)):
            fair=float(eps)*assumed_pe; entry=fair*(1-margin/100)
            x,y=st.columns(2)
            with x: metric("MODEL FAIR VALUE",fmt(fair),"EPS × assumed P/E")
            with y: metric("VALUE AFTER MOS",fmt(entry),f"{margin:.0f}% margin of safety")
            st.write(f"Last price: **{fmt(close.iloc[-1])}** · Implied upside to model fair value: **{fmt((fair/close.iloc[-1]-1)*100,2,'%')}**")
        else: st.info("EPS tidak tersedia; model P/E sederhana tidak dapat dihitung.")

def portfolio_page():
    st.title("PORTFOLIO ANALYTICS")
    st.caption("Masukkan daftar aset dan bobot. Bobot dinormalisasi; perhitungan memakai return harian yang tersedia.")
    a,b,c=st.columns([1.3,1,1])
    with a: raw=st.text_input("Tickers (comma-separated)","BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK")
    with b: raww=st.text_input("Weights (%) in same order","35, 25, 25, 15")
    with c: period=st.selectbox("Lookback",["6mo","1y","2y","5y"],index=1)
    syms=[x.strip().upper() for x in raw.split(",") if x.strip()]
    try: w=np.array([float(x.strip()) for x in raww.split(",")],dtype=float)
    except ValueError: w=np.array([])
    if not syms or len(w)!=len(syms) or np.any(w<0) or w.sum()<=0:
        st.error("Jumlah bobot harus sama dengan jumlah ticker; bobot tidak boleh negatif dan total harus lebih dari nol."); return
    w=w/w.sum()
    prices=download_prices(syms,period)
    missing=[s for s in syms if s not in prices.columns]
    if missing: st.warning("Data tidak tersedia: "+", ".join(missing))
    original_pairs=[(x.strip().upper(), weight) for x,weight in zip(raw.split(","), np.array([float(v.strip()) for v in raww.split(",")]))]
    available_pairs=[(s,weight) for s,weight in original_pairs if s in prices.columns]
    syms=[s for s,_ in available_pairs]
    w=np.array([weight for _,weight in available_pairs],dtype=float)
    if not syms or len(syms)!=len(w) or w.sum()<=0: st.error("Tidak cukup data yang beririsan atau bobot valid."); return
    w=w/w.sum()
    rets=prices[syms].pct_change().dropna()
    port=(rets*w).sum(axis=1); wealth=(1+port).cumprod()
    m=returns_metrics(port)
    cols=st.columns(5)
    for col,(label,key) in zip(cols,[("TOTAL RETURN","Total Return %"),("CAGR","CAGR %"),("VOLATILITY","Volatility %"),("SHARPE","Sharpe"),("MAX DRAWDOWN","Max Drawdown %")]):
        with col: metric(label,fmt(m.get(key),2,"%" if "%" in key else ""), "Historical estimate")
    tabs=st.tabs(["Performance","Allocation & Attribution","Risk & Correlation","Optimization"])
    with tabs[0]:
        st.subheader("Portfolio vs benchmark")
        bench=st.selectbox("Benchmark",["^JKSE","^GSPC","^IXIC","SPY"],index=0)
        bd=close_series(history(bench,period))
        compare=pd.DataFrame({"Portfolio":wealth})
        if not bd.empty:
            br=bd.pct_change().reindex(port.index).fillna(0); compare["Benchmark"]=(1+br).cumprod()
        st.line_chart(compare,use_container_width=True)
        st.area_chart((wealth/wealth.cummax()-1)*100,use_container_width=True)
        st.dataframe(pd.DataFrame({"Ticker":syms,"Weight %":w*100,"Contribution %":(rets.mean()*252*w*100).values}),use_container_width=True,hide_index=True)
    with tabs[1]:
        st.subheader("Asset allocation")
        alloc=pd.DataFrame({"Ticker":syms,"Weight":w})
        fig=px.pie(alloc,names="Ticker",values="Weight",hole=.55)
        fig.update_layout(template="plotly_dark",paper_bgcolor=BG,height=350)
        st.plotly_chart(fig,use_container_width=True)
        st.subheader("Annualized return contribution")
        contrib=(rets.mean()*252*w*100).sort_values(ascending=False)
        st.bar_chart(contrib)
    with tabs[2]:
        st.subheader("Risk metrics")
        risk=pd.DataFrame({s:returns_metrics(rets[s]) for s in syms}).T
        st.dataframe(risk,use_container_width=True)
        st.subheader("Correlation matrix")
        corr=rets.corr()
        fig=px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdYlGn",aspect="auto")
        fig.update_layout(template="plotly_dark",paper_bgcolor=BG,height=430)
        st.plotly_chart(fig,use_container_width=True)
        cov=rets.cov()*252
        st.caption(f"Annualized portfolio variance: {float(w@cov.values@w):.6f}")
    with tabs[3]:
        st.subheader("Long-only random portfolio frontier")
        st.caption("Monte Carlo approximation; weights sum to 100%, no short selling. Illustrative, not an optimizer guarantee.")
        n=int(st.slider("Portfolio simulations",500,10000,3000,500))
        rng=np.random.default_rng(42); sims=rng.dirichlet(np.ones(len(syms)),size=n)
        mu=rets.mean().values*252; cov=rets.cov().values*252
        er=sims@mu; vol=np.sqrt(np.einsum("ij,jk,ik->i",sims,cov,sims))
        sharpe=np.divide(er,vol,out=np.zeros_like(er),where=vol>0)
        cloud=pd.DataFrame({"Volatility %":vol*100,"Expected Return %":er*100,"Sharpe (rf=0)":sharpe})
        fig=px.scatter(cloud,x="Volatility %",y="Expected Return %",color="Sharpe (rf=0)",hover_data=["Sharpe (rf=0)"])
        fig.update_layout(template="plotly_dark",paper_bgcolor=BG,height=430)
        st.plotly_chart(fig,use_container_width=True)
        best=int(np.argmax(sharpe))
        st.write("Highest historical Sharpe candidate")
        st.dataframe(pd.DataFrame({"Ticker":syms,"Current Weight %":w*100,"Candidate Weight %":sims[best]*100}),hide_index=True,use_container_width=True)

def backtest_page():
    st.title("STRATEGY BACKTESTING")
    a,b,c=st.columns(3)
    with a: symbol=st.text_input("Asset ticker","BBCA.JK").strip().upper()
    with b: benchmark=st.text_input("Benchmark ticker","^JKSE").strip().upper()
    with c: period=st.selectbox("Backtest period",["1y","2y","5y","10y"],index=1)
    x,y,z=st.columns(3)
    with x: strategy=st.selectbox("Strategy",["Moving Average Crossover","RSI Mean Reversion","Momentum Breakout","Buy & Hold"])
    with y: fast=int(st.number_input("Fast / RSI window",min_value=2,max_value=100,value=20))
    with z: slow=int(st.number_input("Slow window",min_value=5,max_value=300,value=50))
    a,b=st.columns(2)
    with a: fee=float(st.number_input("Transaction cost (%)",0.0,2.0,0.10,0.05))
    with b: initial=float(st.number_input("Initial capital",min_value=1000.0,value=10000000.0,step=1000000.0))
    if st.button("RUN BACKTEST",type="primary"):
        d=history(symbol,period); c=close_series(d)
        if len(c)<max(slow,fast)+5: st.error("Data terlalu sedikit untuk parameter strategi.")
        elif strategy=="Moving Average Crossover":
            signal=(c.rolling(fast).mean()>c.rolling(slow).mean()).astype(float)
        elif strategy=="RSI Mean Reversion":
            delta=c.diff(); up=delta.clip(lower=0).ewm(alpha=1/fast,adjust=False).mean()
            dn=(-delta.clip(upper=0)).ewm(alpha=1/fast,adjust=False).mean()
            rsi=100-100/(1+up/dn.replace(0,np.nan))
            signal=pd.Series(np.where(rsi<30,1.0,np.where(rsi>70,0.0,np.nan)),index=c.index).ffill().fillna(0)
        elif strategy=="Momentum Breakout":
            signal=(c/c.shift(fast)-1>0).astype(float)
        else: signal=pd.Series(1.0,index=c.index)
        position=signal.shift(1).fillna(0)
        asset_ret=c.pct_change().fillna(0)
        turnover=position.diff().abs().fillna(position.abs())
        strat_ret=position*asset_ret-turnover*fee/100
        bh=asset_ret
        equity=initial*(1+strat_ret).cumprod(); benchmark_curve=initial*(1+bh).cumprod()
        m=returns_metrics(strat_ret); bm=returns_metrics(bh)
        cols=st.columns(5)
        for col,(label,key) in zip(cols,[("STRATEGY RETURN","Total Return %"),("CAGR","CAGR %"),("SHARPE","Sharpe"),("MAX DD","Max Drawdown %"),("VOLATILITY","Volatility %")]):
            with col: metric(label,fmt(m.get(key),2,"%" if "%" in key else ""), "Backtest")
        bd=close_series(history(benchmark,period))
        benchmark_metrics={}
        if not bd.empty:
            br=bd.pct_change().reindex(strat_ret.index).fillna(0)
            benchmark_curve=initial*(1+br).cumprod()
            benchmark_metrics=returns_metrics(br)
        st.subheader("Equity curve comparison")
        st.line_chart(pd.DataFrame({"Strategy":equity,"Buy & Hold":initial*(1+bh).cumprod(),"Benchmark":benchmark_curve}),use_container_width=True)
        st.subheader("Trade history")
        changes=position.diff().fillna(position)
        events=pd.DataFrame({"Date":changes.index,"Action":np.where(changes>0,"BUY",np.where(changes<0,"SELL","")),"Price":c.values,"Position":position.values})
        events=events[events.Action!=""].copy()
        st.dataframe(events.sort_values("Date",ascending=False),use_container_width=True,hide_index=True)
        st.write(f"Trade events: **{len(events)}** · Ending capital: **{fmt(equity.iloc[-1],0)}** · Buy & Hold return: **{fmt(bm.get('Total Return %'),2,'%')}** · Benchmark ({benchmark}) return: **{fmt(benchmark_metrics.get('Total Return %'),2,'%')}**")
        st.warning("Simulasi historis, bukan prediksi. Belum memperhitungkan slippage, pajak, likuiditas, biaya pinjam, dan corporate actions selain penyesuaian data provider.")


@st.cache_data(ttl=900, show_spinner=False)
def world_bank_indicator(country: str, indicator: str) -> pd.DataFrame:
    """Fetch a public World Bank time series; no API key required."""
    import requests
    url = f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
    try:
        response = requests.get(url, params={"format":"json","per_page":100}, timeout=20)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
            return pd.DataFrame()
        rows = [{"Year": int(x["date"]), "Value": x.get("value")} for x in payload[1] if x.get("value") is not None]
        return pd.DataFrame(rows).sort_values("Year") if rows else pd.DataFrame(columns=["Year","Value"])
    except Exception:
        return pd.DataFrame()

def economic_dashboard_page():
    st.title("ECONOMIC DATA & GLOBAL INDICATORS")
    st.caption("Public World Bank indicators. Annual frequency; latest observation can lag the current year.")
    countries = {"Indonesia":"IDN","United States":"USA","China":"CHN","Australia":"AUS","India":"IND","Japan":"JPN","Singapore":"SGP"}
    indicators = {
        "GDP growth (%)":("NY.GDP.MKTP.KD.ZG","Annual GDP growth"),
        "Inflation, consumer prices (%)":("FP.CPI.TOTL.ZG","Annual CPI inflation"),
        "Unemployment (%)":("SL.UEM.TOTL.ZS","Unemployment, modeled ILO estimate"),
        "Current account (% GDP)":("BN.CAB.XOKA.GD.ZS","Current account balance"),
        "Gross savings (% GDP)":("NY.GNS.ICTR.ZS","Gross domestic savings")
    }
    a,b = st.columns(2)
    with a: country_name = st.selectbox("Country",list(countries),index=0)
    with b: indicator_name = st.selectbox("Indicator",list(indicators),index=0)
    code, description = indicators[indicator_name]
    data = world_bank_indicator(countries[country_name],code)
    if data.empty:
        st.warning("World Bank tidak mengembalikan data untuk pilihan ini. Coba indikator atau negara lain.")
        return
    latest = data.iloc[-1]
    prior = data.iloc[-2] if len(data)>1 else None
    x,y,z = st.columns(3)
    with x: metric("LATEST OBSERVATION",fmt(latest["Value"],2,"%"),str(int(latest["Year"])))
    with y: metric("PREVIOUS OBSERVATION",fmt(prior["Value"],2,"%") if prior is not None else "—",str(int(prior["Year"])) if prior is not None else "—")
    with z: metric("CHANGE",fmt(latest["Value"]-prior["Value"],2," pp") if prior is not None else "—","Percentage-point change")
    st.subheader(f"{country_name} · {description}")
    fig=px.line(data,x="Year",y="Value",markers=True,title=indicator_name)
    fig.update_layout(template="plotly_dark",paper_bgcolor=BG,height=420,xaxis_title="Year",yaxis_title=indicator_name)
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(data.sort_values("Year",ascending=False),use_container_width=True,hide_index=True)
    st.caption("Source: World Bank Open Data API. Values are published observations, not intraday market quotes or forecasts.")

def news_intelligence_page():
    st.title("NEWS & MARKET INTELLIGENCE")
    st.caption("Headlines retrieved from Yahoo Finance search/news endpoints. Availability and publication coverage depend on the provider.")
    a,b = st.columns([2,1])
    with a: query = st.text_input("Company, ticker or topic", "Indonesia market")
    with b: max_items = st.selectbox("Headlines", [5,10,15,25],index=2)
    if st.button("REFRESH NEWS",type="primary"):
        st.cache_data.clear()
    items=[]
    try:
        result = yf.Search(query.strip(), max_results=max_items, news_count=max_items)
        items = result.news or []
    except Exception:
        try:
            symbol = query.strip().upper()
            items = yf.Ticker(symbol).news or []
        except Exception:
            items=[]
    if not items:
        st.info("Belum ada berita yang dapat diambil untuk kueri ini. Coba ticker seperti BBCA.JK, AAPL, atau kata kunci lain.")
        return
    rows=[]
    for item in items[:max_items]:
        content = item.get("content",item) if isinstance(item,dict) else {}
        if not isinstance(content,dict): content = item if isinstance(item,dict) else {}
        title = content.get("title") or item.get("title","Untitled")
        publisher = content.get("provider",{}).get("displayName") if isinstance(content.get("provider"),dict) else content.get("publisher",item.get("publisher",""))
        link = content.get("canonicalUrl",{}).get("url") if isinstance(content.get("canonicalUrl"),dict) else content.get("link",item.get("link",""))
        published = content.get("pubDate") or item.get("providerPublishTime") or item.get("published")
        rows.append({"Headline":title,"Publisher":publisher or "—","Published":str(published or "—"),"URL":link or ""})
    frame=pd.DataFrame(rows).drop_duplicates(subset=["Headline"])
    st.metric("ARTICLES RETURNED",len(frame))
    st.dataframe(frame,use_container_width=True,hide_index=True,column_config={"URL":st.column_config.LinkColumn("Article",display_text="Open article")})
    st.caption("Headlines are third-party content. This module does not reproduce full copyrighted articles or guarantee a real-time feed.")

def paper_trading_page():
    st.title("PAPER TRADING & ORDER SIMULATOR")
    st.caption("Simulated orders using available Yahoo Finance prices. No broker connection and no real-money execution.")
    if "paper_cash" not in st.session_state:
        st.session_state.paper_cash = 100_000_000.0
        st.session_state.paper_initial = 100_000_000.0
        st.session_state.paper_positions = {}
        st.session_state.paper_trades = []
    with st.expander("Account settings",expanded=False):
        st.write(f"Initial simulated capital: **{fmt(st.session_state.paper_initial,0)}**")
        if st.button("RESET PAPER ACCOUNT",type="secondary"):
            st.session_state.paper_cash=100_000_000.0
            st.session_state.paper_initial=100_000_000.0
            st.session_state.paper_positions={}
            st.session_state.paper_trades=[]
            st.rerun()
    left,right=st.columns([1,1.35])
    with left:
        st.subheader("New simulated order")
        with st.form("paper_order_form"):
            symbol=st.text_input("Ticker","BBCA.JK").strip().upper()
            side=st.selectbox("Side",["BUY","SELL"])
            quantity=float(st.number_input("Quantity (shares)",min_value=1.0,value=100.0,step=100.0))
            submitted=st.form_submit_button("PLACE SIMULATED ORDER",type="primary",use_container_width=True)
        if submitted:
            price_series=close_series(history(symbol,"5d"))
            if price_series.empty:
                st.error("Harga tidak tersedia. Order tidak diproses.")
            else:
                price=float(price_series.iloc[-1])
                positions=st.session_state.paper_positions
                held=float(positions.get(symbol,0.0))
                gross=price*quantity
                if side=="BUY" and gross>st.session_state.paper_cash:
                    st.error("Saldo simulasi tidak mencukupi.")
                elif side=="SELL" and quantity>held:
                    st.error(f"Jumlah jual melebihi posisi. Tersedia: {fmt(held,0)} saham.")
                else:
                    if side=="BUY":
                        st.session_state.paper_cash-=gross
                        positions[symbol]=held+quantity
                    else:
                        st.session_state.paper_cash+=gross
                        positions[symbol]=held-quantity
                    st.session_state.paper_trades.append({"Time (UTC)":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),"Ticker":symbol,"Side":side,"Quantity":quantity,"Reference Price":price,"Gross Value":gross})
                    st.success(f"Simulated {side} recorded at {fmt(price)}. No broker order was sent.")
    positions=st.session_state.paper_positions
    active={k:v for k,v in positions.items() if v>0}
    market_values={}
    for ticker,qty in active.items():
        p=close_series(history(ticker,"5d"))
        if not p.empty: market_values[ticker]=(qty,float(p.iloc[-1]))
    market_value=sum(q*p for q,p in market_values.values())
    equity=st.session_state.paper_cash+market_value
    c1,c2,c3=st.columns(3)
    with c1: metric("CASH",fmt(st.session_state.paper_cash,0),"Simulated buying power")
    with c2: metric("MARKET VALUE",fmt(market_value,0),"Latest available close")
    with c3: metric("ACCOUNT EQUITY",fmt(equity,0),f"Return {fmt((equity/st.session_state.paper_initial-1)*100,2,'%')}")
    st.subheader("Open positions")
    holdings=[]
    for ticker,qty in active.items():
        price=market_values.get(ticker,(qty,np.nan))[1]
        holdings.append({"Ticker":ticker,"Quantity":qty,"Last Price":price,"Market Value":qty*price if np.isfinite(price) else np.nan})
    st.dataframe(pd.DataFrame(holdings,columns=["Ticker","Quantity","Last Price","Market Value"]),use_container_width=True,hide_index=True)
    st.subheader("Order and transaction history")
    trades=pd.DataFrame(st.session_state.paper_trades)
    if trades.empty:
        st.info("Belum ada transaksi simulasi.")
    else:
        st.dataframe(trades.sort_values("Time (UTC)",ascending=False),use_container_width=True,hide_index=True)
        st.download_button("EXPORT TRANSACTION CSV",trades.to_csv(index=False).encode("utf-8"),"paper_trading_history.csv","text/csv")
    st.warning("Paper account tersimpan di session aplikasi dan dapat hilang ketika sesi di-reset atau berakhir. Harga memakai data provider yang mungkin tertunda; slippage, pajak, corporate actions, dan antrean order tidak dimodelkan.")


def _normal_cdf(x):
    return 0.5*(1.0+math.erf(x/math.sqrt(2.0)))

def derivatives_fixed_income_page():
    st.title("DERIVATIVES & FIXED INCOME ANALYTICS")
    st.caption("Transparent analytical models for European options and conventional fixed-coupon bonds. Not a full QuantLib replacement.")
    options,bonds=st.tabs(["European Option Pricing","Bond Pricing & Risk"])
    with options:
        st.subheader("Black–Scholes–Merton")
        a,b,c=st.columns(3)
        with a: spot=float(st.number_input("Underlying spot",min_value=0.01,value=100.0,step=1.0))
        with b: strike=float(st.number_input("Strike",min_value=0.01,value=100.0,step=1.0))
        with c: years=float(st.number_input("Time to expiry (years)",min_value=0.01,value=1.0,step=0.25))
        d,e,f=st.columns(3)
        with d: rate=float(st.number_input("Risk-free rate (%)",value=4.0,step=0.25))/100
        with e: vol=float(st.number_input("Volatility (%)",min_value=0.01,value=25.0,step=1.0))/100
        with f: dividend=float(st.number_input("Dividend yield (%)",min_value=0.0,value=0.0,step=0.25))/100
        side=st.radio("Option type",["Call","Put"],horizontal=True)
        if spot>0 and strike>0 and years>0 and vol>0:
            root=vol*math.sqrt(years)
            d1=(math.log(spot/strike)+(rate-dividend+0.5*vol*vol)*years)/root
            d2=d1-root
            discount_q=math.exp(-dividend*years)
            discount_r=math.exp(-rate*years)
            pdf=math.exp(-0.5*d1*d1)/math.sqrt(2*math.pi)
            call=spot*discount_q*_normal_cdf(d1)-strike*discount_r*_normal_cdf(d2)
            put=strike*discount_r*_normal_cdf(-d2)-spot*discount_q*_normal_cdf(-d1)
            if side=="Call":
                price=call; delta=discount_q*_normal_cdf(d1)
                theta=-(spot*discount_q*pdf*vol)/(2*math.sqrt(years))-rate*strike*discount_r*_normal_cdf(d2)+dividend*spot*discount_q*_normal_cdf(d1)
            else:
                price=put; delta=discount_q*(_normal_cdf(d1)-1)
                theta=-(spot*discount_q*pdf*vol)/(2*math.sqrt(years))+rate*strike*discount_r*_normal_cdf(-d2)-dividend*spot*discount_q*_normal_cdf(-d1)
            gamma=discount_q*pdf/(spot*root)
            vega=spot*discount_q*pdf*math.sqrt(years)*0.01
            theta_day=theta/365
            cols=st.columns(5)
            for col,(label,value) in zip(cols,[("MODEL PRICE",price),("DELTA",delta),("GAMMA",gamma),("VEGA / 1% VOL",vega),("THETA / DAY",theta_day)]):
                with col: metric(label,fmt(value,5),"Analytical estimate")
            st.write(f"**d1:** {fmt(d1,5)} · **d2:** {fmt(d2,5)} · **Call:** {fmt(call,5)} · **Put:** {fmt(put,5)}")
            st.caption("Assumptions: European exercise, lognormal returns, constant volatility/rates/dividend yield, frictionless market. Greeks are model sensitivities; vega is per 1 volatility point and theta is per calendar day.")
        else:
            st.error("Spot, strike, expiry, and volatility must be positive.")
    with bonds:
        st.subheader("Fixed-coupon bond calculator")
        a,b,c=st.columns(3)
        with a: face=float(st.number_input("Face value",min_value=1.0,value=1000.0,step=100.0))
        with b: coupon=float(st.number_input("Annual coupon rate (%)",min_value=0.0,value=6.0,step=0.25))/100
        with c: ytm=float(st.number_input("Yield to maturity (%)",value=5.0,step=0.25))/100
        d,e=st.columns(2)
        with d: maturity=float(st.number_input("Maturity (years)",min_value=0.25,value=5.0,step=0.25))
        with e: frequency=int(st.selectbox("Coupon frequency",[1,2,4,12],index=1))
        periods=max(1,int(round(maturity*frequency)))
        periodic_yield=ytm/frequency
        if face>0 and maturity>0 and periodic_yield>-1:
            coupon_cash=face*coupon/frequency
            cashflows=np.full(periods,coupon_cash,dtype=float); cashflows[-1]+=face
            discount=np.power(1+periodic_yield,np.arange(1,periods+1))
            pv=cashflows/discount
            price=float(pv.sum())
            macaulay=float(np.sum((np.arange(1,periods+1)/frequency)*pv)/price)
            modified=macaulay/(1+periodic_yield)
            convexity=float(np.sum(cashflows*(np.arange(1,periods+1)*(np.arange(1,periods+1)+1)/(frequency**2))/np.power(1+periodic_yield,np.arange(3,periods+3)))/price)
            cols=st.columns(4)
            for col,(label,value) in zip(cols,[("MODEL CLEAN PRICE",price),("MACAULAY DURATION",macaulay),("MODIFIED DURATION",modified),("CONVEXITY",convexity)]):
                with col: metric(label,fmt(value,4),"Fixed-coupon model")
            st.write(f"**Premium / discount to par:** {fmt((price/face-1)*100,2,'%')} · **Annual coupon:** {fmt(coupon*face,2)}")
            st.caption("Assumes periodic coupons, flat yield curve, no accrued-interest adjustment, no default risk, and no embedded options. This is a simplified bond model, not a full curve-based valuation.")
        else:
            st.error("Check face value, maturity, and yield inputs.")

def runtime_build_sha() -> str:
    """Return the exact source commit checked out by the running deployment."""
    repo_root = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        candidate = result.stdout.strip().lower()
        if result.returncode == 0 and len(candidate) == 40 and all(c in "0123456789abcdef" for c in candidate):
            return candidate
    except (OSError, subprocess.SubprocessError):
        pass
    # Streamlit Community Cloud may not retain the .git directory. Accept
    # common platform/CI commit variables, plus an explicit deployment secret.
    for variable in (
        "ULIL_BUILD_SHA",
        "GIT_COMMIT_SHA",
        "GIT_COMMIT",
        "SOURCE_COMMIT",
        "SOURCE_VERSION",
        "COMMIT_SHA",
        "GITHUB_SHA",
    ):
        fallback = os.environ.get(variable, "").strip().lower()
        if len(fallback) == 40 and all(c in "0123456789abcdef" for c in fallback):
            return fallback
    return "unknown"


def main():
    build_sha = runtime_build_sha()
    st.markdown(f'<div class="terminal-head"><div><div class="brand">ULIL FINANCIAL INTELLIGENCE TERMINAL</div><div class="subbrand">GLOBAL MARKETS · EQUITY RESEARCH · PORTFOLIO RISK · QUANT BACKTEST · BUILD SHA {build_sha}</div></div><div class="status">● SYSTEM READY &nbsp; | &nbsp; {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}</div></div>',unsafe_allow_html=True)
    idx_market_ticker_strip()
    if "terminal_module" not in st.session_state:
        st.session_state.terminal_module="Advanced Market Monitor"
    modules=["Advanced Market Monitor","Cross-Asset Regime Monitor","Global FX & Currency Intelligence","Global Rates & Sovereign Yield Curve Monitor","Global Bond Market Intelligence","Global Commodities & Futures Intelligence","Global Derivatives & Volatility Intelligence","Sovereign Risk & Country Intelligence","Environmental & Climate Intelligence","News & Market Intelligence","Advanced Charting & Technical Analysis","Unified Market Data Hub","Market Breadth & Relative Strength","Global Market Intelligence","News Aggregation","AI Research Desk","AI Agents","AI Chat","Economic Dashboard","Advanced Equity Screener","Global Advanced Factor Screener","Equity Research","Portfolio Analytics","Paper Trading","Derivatives & Fixed Income","Quant Research","Advanced Quant Research","Backtesting","Fincept Feature Parity","Terminal System Diagnostics","Corporate Finance & M&A","Derivatives Quant Suite","Data Sources & Connectors","Event & Corporate Calendar","Global Economic Release Calendar","Algo Strategy Lab","Trade Visualizer","Terminal Notes & Settings","Quantitative Finance Suite","Crypto & Digital Assets","Geopolitics & Maritime","Portfolio Optimization Lab","Private Markets PE VC","Data Mapping Studio","Research Report Builder","Native Data Connectors (204)","Native Fincept Backtesting","Native AI Quant Lab","Native Financial Statement Intelligence","Native Fixed-Income Analytics","Native Statistical & Econometric Workbench","Native Alternative Investments","Native Options & Volatility Analytics","Native Gamma Exposure & OI","Native Portfolio Risk & Attribution","Native Active Management","Native Portfolio Policy & Retirement","Native Portfolio Concentration","Native M&A Deal Structuring","Workspace Layout","Asia-Pacific Markets","DBnomics Economic Data","Government Open Data","Global Macro Intelligence","Fundamental Research & Quality","Global Sector Intelligence","Corporate Actions Intelligence","Earnings Intelligence","Broker & Foreign Flow Intelligence","Multi-Asset Stress Testing","Institutional Risk Management","Portfolio Risk Budgeting","Factor Risk Model","Hierarchical Risk Parity","Portfolio Rebalancing Engine","Black-Litterman Allocation","Monte Carlo Portfolio Simulation","Walk-Forward Strategy Optimization","Strategy Performance Attribution","Advanced Quant Strategy Lab","Options Strategy Builder","Multi-Asset Strategy Engine","Visual Node Editor","Relationship Map","Prediction Markets","Excel Workbench","File Manager","MCP Servers","Alpha Arena","Code Editor","Profile","Support","Terminal Documentation","About ULIL Terminal","AkShare China Data","Crypto Trading","Equity Trading","Paper Trading Blotter","Multi-Asset Execution & TCA","Market Microstructure & Liquidity Intelligence","Market Maker & Trade Flow Intelligence","Algo Trading Engine & Paper Execution","Order Management & Trade Lifecycle","Portfolio Execution & Allocation","Multi-Broker Connectivity Hub","Market Data Feed Control Tower","Historical Market Data Warehouse","Corporate Actions & Price Adjustment","Multi-Provider Market Data Reconciliation & Exchange Calendar","Market Surveillance & Anomaly Detection","Pre-Trade Risk Controls & Compliance Gate","Multi-Account Portfolio Ledger","Trade Reconciliation","Unified Portfolio Risk Dashboard","Portfolio Performance Attribution","Portfolio Cash Flow & XIRR Analytics","Watchlist & Price Alert Center","Tax Lot & Capital Gains Analytics","Dividend & Income Ledger","Portfolio Holdings Reconciliation","Corporate Action Processor","Rights Issue & Subscription Processor","Spin-off & Basis Allocation Processor","Cash-in-Lieu & Fractional Share Processor","Merger & Stock Conversion Processor","Corporate Action Reconciliation Engine","Corporate Action Event Intelligence","Corporate Action Entitlement & Election Manager","Historical Entitlement & Position Replay","Dividend Settlement & Withholding Reconciliation","Institutional NAV & Valuation Control","Institutional Performance & TWR / XIRR","Multi-Currency Institutional Valuation","Multi-Currency Cash & FX Accounting","FX Cash Ledger Integrity & Reconciliation","Unified Multi-Currency Portfolio Accounting","Institutional FX Attribution & Return Bridge","Institutional Portfolio NAV Consolidation","Institutional Portfolio Performance & Risk Cockpit","Institutional Portfolio Concentration Intelligence","Historical Crisis Replay & Reverse Stress","Liquidity Stress & Redemption Capacity Engine","Collateral & Margin Management","Fund Treasury & Cash Forecasting","Institutional Liquidity Risk & Funding Intelligence","Institutional Contingency Funding Plan","Intraday Liquidity Control Tower & Emergency Funding Optimization","Liquidity Incident Management & Payment Failure Recovery","Payment Recovery Orchestration & Settlement Retry","Bank Statement Matching & Settlement Confirmation Control","SWIFT / ISO 20022 Message Validation & Payment Lifecycle","SWIFT Message Reconciliation, Payment Status & Return Analytics","Payment Repair Queue & Exception Case Management","Collateral Optimization & Intraday Liquidity Control","Collateral Reconciliation, Margin Dispute & Settlement Optimization","Settlement & Custody Operations","Institutional Fund Investor & Transfer Agency Operations","Institutional Fund Distribution, Share Class & Compliance","Fund Administrator Reconciliation & NAV Restatement Control","Institutional Fund Data Integration & Close Governance","Fund Consolidated Reporting & NAV Control","Institutional Portfolio & Fund Operations Control Tower","Institutional Fund Administration Control Center","Institutional Fund Accounting & General Ledger","Fund Period Closing & Audit Control Center","Fund Accrual, Fee & Multi-Currency Accounting Engine","Fund Investment Accounting & NAV Bridge","Fund Income Accrual & Corporate Action Journal Engine","Institutional Brinson-Fachler Benchmark Attribution","Institutional Multi-Asset Risk & Performance Intelligence","Institutional Portfolio Optimization & Allocation Intelligence","Institutional Fixed-Income & Bond Portfolio Intelligence","Institutional Bond Ladder & Liability-Driven Investment","Institutional Credit Portfolio & Default Risk Intelligence","Counterparty Credit Risk & XVA Intelligence","Institutional Interest Rate Swap Analytics","Institutional Options Pricing & Greeks Intelligence","Institutional Futures, Forwards & Commodity Derivatives Intelligence","Institutional CDS & Credit Derivatives Intelligence","Institutional Credit Index & Tranche Analytics","Institutional Structured Credit & CLO Analytics","Institutional Securitization & ABS Analytics","Institutional Mortgage-Backed Securities (MBS) Analytics","Institutional Commercial Mortgage-Backed Securities (CMBS) Analytics","Institutional Agency MBS & Mortgage Servicing Analytics","Agency MBS Prepayment, Pool Factor & Investor Remittance Intelligence","Agency MBS Effective Duration, Convexity & OAS Analytics","Agency MBS TBA, Dollar-Roll & Specified-Pool Analytics","Institutional Analytics Suite","Institutional Block Trade Allocation","Treasury Operations & Cash Position Control","Treasury Forecast Scenarios & Cash Pool Visibility","Treasury Cash Pooling & Sweep Control","Intercompany Funding & Transfer Pricing Control","Intercompany Loan Balance Confirmation & Reconciliation","Intercompany Netting & Settlement Optimization","Bank Fee & Cash Account Cost Analytics","Facility Utilization & Covenant Compliance","Counterparty Exposure & Settlement Risk Analytics","Bank Account Mandate & Signatory Control","Intercompany Interest Accrual & Settlement Reconciliation","Intercompany Maturity Ladder & Refinancing Concentration","Intercompany Interest Rate Reset & Benchmark Repricing","Intercompany Debt Service & Amortization Forecast","Debt Covenant Headroom & Forecast Stress","Debt Prepayment & Refinancing Decision Engine","Covenant Cure, Waiver & Remediation Control","Debt Interest-Rate Hedging & Hedge Effectiveness","Treasury Funding Cost Attribution & Liquidity Cost Allocation","Funds Transfer Pricing & Liquidity Premium Analytics","Asset-Liability Repricing Gap & NII Sensitivity","Basel Liquidity Ratios & HQLA Control","Deposit Beta & Customer Pricing Margin Analytics","FX Forward Curve & Covered Interest Parity Analytics","FX Swap Rollover & Funding Cost Analytics"]
    def _module_group(label):
        n=label.lower()
        if "crypto" in n or "digital assets" in n: return "Crypto & Digital Assets"
        if any(k in n for k in ["fund ","transfer agency","share class","nav restatement","fund administrator","fund consolidated","fund period","fund accrual","fund investment","fund income","fund accounting","fund data","portfolio & fund"]): return "Fund Operations"
        if any(k in n for k in ["trade","trading","execution","broker","market maker","microstructure","settlement","custody","pre-trade","surveillance","algo trading","block trade"]): return "Trading & Execution"
        if any(k in n for k in ["portfolio","risk","attribution","rebalancing","black-litterman","monte carlo","collateral","liquidity","treasury","cash flow","tax lot","dividend","holdings","multi-currency","fx cash","institutional nav","brinson","credit portfolio"]): return "Portfolio & Risk"
        if any(k in n for k in ["bond","fixed-income","fixed income","derivative","options","volatility","swap","cds","tranche","clo","securitization","mortgage","mbs","cmbs","futures","rates","yield curve","commodit"]): return "Fixed Income & Derivatives"
        if any(k in n for k in ["ai ","agent","alpha arena","quant","backtest","strategy","factor","statistical","node editor","code editor"]): return "AI & Quant Research"
        if any(k in n for k in ["economic","macro","sovereign","geopolit","government data","dbnomics","asia markets","country intelligence","news","sector","earnings","fundamental","corporate finance","m&a","private markets","equity research","screener","relationship map","prediction"]): return "Research & Intelligence"
        if any(k in n for k in ["data ","data-","warehouse","file manager","excel","mcp","profile","support","documentation","about ulil","notes","settings","workspace","feature parity","diagnostic","calendar","akshare"]): return "Data & Workspace"
        return "Markets & Overview"
    groups={}
    for module in modules: groups.setdefault(_module_group(module),[]).append(module)
    group_names=list(groups)
    current=st.session_state.get("terminal_module","Advanced Market Monitor")
    current_group=next((g for g,items in groups.items() if current in items),"Markets & Overview")
    st.markdown('<div class="section-line">WORKSPACE NAVIGATION</div>',unsafe_allow_html=True)
    nav_a,nav_b,nav_c=st.columns([1.05,2.15,1.4],gap="medium")
    with nav_a: chosen_group=st.selectbox("MODULE GROUP",group_names,index=group_names.index(current_group),key="terminal_group_picker")
    group_items=groups[chosen_group]
    with nav_b:
        current_index=group_items.index(current) if current in group_items else 0
        # Keep a separate widget state per group so switching groups never leaves
        # the module selectbox holding a value that is absent from its new options.
        module_picker_key=f"terminal_module_picker_{chosen_group}"
        chosen_module=st.selectbox("SELECT WORKSPACE",group_items,index=current_index,key=module_picker_key)
    with nav_c: st.markdown(f'<div class="panel"><div class="metric-label">ACTIVE WORKSPACE</div><div style="font-weight:750;margin-top:7px;color:#efb45f">{chosen_group}</div><div style="font-size:.75rem;color:#aab8c7;margin-top:4px">{len(group_items)} modules in this group</div></div>',unsafe_allow_html=True)
    if chosen_module!=st.session_state.terminal_module:
        st.session_state.terminal_module=chosen_module
        st.rerun()
    st.markdown('<div style="border-bottom:1px solid #293c50;margin:12px 0 18px"></div>',unsafe_allow_html=True)
    page=st.session_state.terminal_module
    if page in ("Market Dashboard","Advanced Market Monitor"): market_page()
    elif page=="Advanced Charting & Technical Analysis": advanced_charting_page(history)
    elif page=="Unified Market Data Hub": market_data_hub_page()
    elif page=="Market Breadth & Relative Strength": market_breadth_page(history)
    elif page in ("Market Screener","Advanced Equity Screener"): screener_page()
    elif page=="Global Advanced Factor Screener": advanced_factor_screener_page()
    elif page=="Global Market Intelligence": global_intelligence_page()
    elif page=="News Aggregation": news_aggregation_page()
    elif page=="News & Market Intelligence": news_intelligence_page()
    elif page=="News & Intelligence Workspace": news_workspace_page(history, close_series, fmt)
    elif page=="Sovereign Risk & Country Intelligence": sovereign_risk_page()
    elif page=="Environmental & Climate Intelligence": environmental_performance_page()
    elif page=="Cross-Asset Regime Monitor": cross_asset_regime_page()
    elif page=="Global FX & Currency Intelligence": fx_currency_page()
    elif page=="Global Rates & Sovereign Yield Curve Monitor": global_rates_page()
    elif page=="Global Bond Market Intelligence": global_bond_market_page()
    elif page=="Global Commodities & Futures Intelligence": global_commodities_page()
    elif page=="Global Derivatives & Volatility Intelligence": derivatives_intelligence_page()
    elif page=="AI Research Desk": ai_research_desk_page()
    elif page=="AI Agents": ai_agents_page()
    elif page=="AI Chat": ai_chat_page()
    elif page=="Economic Dashboard": economic_dashboard_page()
    elif page=="Paper Trading": paper_trading_page()
    elif page=="Derivatives & Fixed Income": derivatives_fixed_income_page()
    elif page=="Equity Research": equity_page()
    elif page=="Portfolio Analytics": portfolio_page()
    elif page=="Quant Research": quant_research_page()
    elif page=="Advanced Quant Research": advanced_quant_page()
    elif page=="Backtesting": backtest_page()
    elif page=="Fincept Feature Parity": feature_coverage_page()
    elif page=="Terminal System Diagnostics": system_diagnostics_page()
    elif page=="Corporate Finance & M&A": corporate_finance_page()
    elif page=="Derivatives Quant Suite": derivatives_quant_page()
    elif page=="Data Sources & Connectors": data_sources_page()
    elif page=="Event & Corporate Calendar": calendars_page()
    elif page=="Global Economic Release Calendar": economic_calendar_page()
    elif page in ("Algo Strategy Lab","Trade Visualizer"): algo_paper_page(history)
    elif page=="Terminal Notes & Settings": notes_settings_page()
    elif page=="Quantitative Finance Suite": quantlib_suite_page()
    elif page=="Crypto & Digital Assets": crypto_center_page()
    elif page=="Geopolitics & Maritime": geopolitics_analytics_page(gdelt_search)
    elif page=="Portfolio Optimization Lab": portfolio_optimizer_page(history)
    elif page=="Private Markets PE VC": private_markets_page()
    elif page=="Data Mapping Studio": data_mapping_page()
    elif page=="Data Pipeline & ETL Orchestrator": etl_pipeline_page()
    elif page=="Research Report Builder": report_builder_page()
    elif page=="Native Data Connectors (204)": native_data_connectors_page()
    elif page=="Native Fincept Backtesting": native_backtesting_page()
    elif page=="Native AI Quant Lab": native_quant_lab_page(history)
    elif page=="Native Financial Statement Intelligence": financial_statement_intelligence_page()
    elif page=="Native Fixed-Income Analytics": native_fixed_income_page()
    elif page=="Native Statistical & Econometric Workbench": native_statistics_page()
    elif page=="Native Alternative Investments": native_alternative_investment_page()
    elif page=="Native Options & Volatility Analytics": native_options_analytics_page()
    elif page=="Native Gamma Exposure & OI": native_gex_page()
    elif page=="Native Portfolio Risk & Attribution": native_portfolio_risk_page(history)
    elif page=="Native Active Management": native_active_management_page(history)
    elif page=="Native Portfolio Policy & Retirement": native_portfolio_policy_page()
    elif page=="Native Portfolio Concentration": native_concentration_page()
    elif page=="Native M&A Deal Structuring": native_mna_structuring_page()
    elif page=="Workspace Layout": workspace_builder_page(history, close_series, price_chart, technical_frame, download_prices, info, fmt)
    elif page=="Asia-Pacific Markets": asia_markets_page()
    elif page=="DBnomics Economic Data": dbnomics_page()
    elif page=="Government Open Data": government_data_page()
    elif page=="Global Macro Intelligence": macro_intelligence_page()
    elif page=="Fundamental Research & Quality": fundamental_research_page()
    elif page=="Global Sector Intelligence": sector_intelligence_page()
    elif page=="Corporate Actions Intelligence": corporate_actions_page()
    elif page=="Earnings Intelligence": earnings_intelligence_page()
    elif page=="Broker & Foreign Flow Intelligence": broker_flow_intelligence_page()
    elif page=="Multi-Asset Stress Testing": multi_asset_stress_page()
    elif page=="Institutional Risk Management": institutional_risk_page()
    elif page=="Portfolio Risk Budgeting": risk_budgeting_page()
    elif page=="Factor Risk Model": factor_risk_model_page()
    elif page=="Hierarchical Risk Parity": hrp_portfolio_page()
    elif page=="Portfolio Rebalancing Engine": portfolio_rebalancing_page()
    elif page=="Black-Litterman Allocation": black_litterman_page()
    elif page=="Monte Carlo Portfolio Simulation": monte_carlo_portfolio_page()
    elif page=="Walk-Forward Strategy Optimization": walk_forward_lab_page()
    elif page=="Strategy Performance Attribution": strategy_attribution_page()
    elif page=="Advanced Quant Strategy Lab": advanced_strategy_lab_page()
    elif page=="Options Strategy Builder": options_strategy_builder_page()
    elif page=="Multi-Asset Strategy Engine": multi_asset_strategy_page()
    elif page=="Visual Node Editor": node_editor_page()
    elif page=="Relationship Map": relationship_map_page()
    elif page=="Prediction Markets": prediction_markets_page()
    elif page=="Excel Workbench": excel_workbench_page()
    elif page=="File Manager": file_manager_page()
    elif page=="MCP Servers": mcp_servers_page()
    elif page=="Alpha Arena": alpha_arena_page()
    elif page=="Code Editor": code_editor_page()
    elif page=="Profile": profile_page()
    elif page=="Support": support_page()
    elif page=="Terminal Documentation": documentation_page()
    elif page=="About ULIL Terminal": about_page()
    elif page=="AkShare China Data": akshare_data_page()
    elif page=="Crypto Trading": crypto_trading_page()
    elif page=="Equity Trading": equity_trading_page()
    elif page=="Paper Trading Blotter": paper_blotter_page()
    elif page=="Multi-Asset Execution & TCA": execution_intelligence_page()
    elif page=="Market Microstructure & Liquidity Intelligence": market_microstructure_page()
    elif page=="Market Maker & Trade Flow Intelligence": market_maker_intelligence_page()
    elif page=="Algo Trading Engine & Paper Execution": algo_trading_engine_page()
    elif page=="Order Management & Trade Lifecycle": order_management_page()
    elif page=="Portfolio Execution & Allocation": portfolio_execution_page()
    elif page=="Multi-Broker Connectivity Hub": broker_connectivity_page()
    elif page=="Market Data Feed Control Tower": market_feed_engine_page()
    elif page=="Historical Market Data Warehouse": warehouse_page()
    elif page=="Corporate Actions & Price Adjustment": corporate_actions_page()
    elif page=="Multi-Provider Market Data Reconciliation & Exchange Calendar": market_data_reconciliation_page()
    elif page=="Market Surveillance & Anomaly Detection": market_surveillance_page()
    elif page=="Pre-Trade Risk Controls & Compliance Gate": pretrade_risk_page()
    elif page=="Multi-Account Portfolio Ledger": portfolio_ledger_page()
    elif page=="Trade Reconciliation": trade_reconciliation_page()
    elif page=="Unified Portfolio Risk Dashboard": unified_risk_dashboard_page()
    elif page=="Portfolio Performance Attribution": performance_attribution_page()
    elif page=="Portfolio Cash Flow & XIRR Analytics": cashflow_analytics_page()
    elif page=="Watchlist & Price Alert Center": watchlist_page()
    elif page=="Tax Lot & Capital Gains Analytics": tax_lot_page()
    elif page=="Dividend & Income Ledger": dividend_page()
    elif page=="Portfolio Holdings Reconciliation": holdings_reconciliation_page()
    elif page=="Corporate Action Processor": corporate_action_processor_page()
    elif page=="Rights Issue & Subscription Processor": rights_subscription_page()
    elif page=="Spin-off & Basis Allocation Processor": spin_off_processor_page()
    elif page=="Cash-in-Lieu & Fractional Share Processor": cash_in_lieu_page()
    elif page=="Merger & Stock Conversion Processor": merger_conversion_page()
    elif page=="Corporate Action Reconciliation Engine": corporate_action_reconciliation_page()
    elif page=="Corporate Action Event Intelligence": corporate_action_event_intelligence_page()
    elif page=="Corporate Action Entitlement & Election Manager": corporate_action_elections_page()
    elif page=="Historical Entitlement & Position Replay": historical_entitlement_replay_page()
    elif page=="Dividend Settlement & Withholding Reconciliation": dividend_settlement_reconciliation_page()
    elif page=="Institutional NAV & Valuation Control": institutional_nav_page()
    elif page=="Institutional Performance & TWR / XIRR": institutional_performance_page()
    elif page=="Multi-Currency Institutional Valuation": institutional_fx_valuation_page()
    elif page=="Multi-Currency Cash & FX Accounting": fx_cash_ledger_page()
    elif page=="FX Cash Ledger Integrity & Reconciliation": fx_cash_reconciliation_page()
    elif page=="Unified Multi-Currency Portfolio Accounting": unified_multicurrency_portfolio_page()
    elif page=="Institutional FX Attribution & Return Bridge": institutional_fx_attribution_page()
    elif page=="Institutional Portfolio NAV Consolidation": institutional_nav_consolidation_page()
    elif page=="Institutional Portfolio Performance & Risk Cockpit": institutional_portfolio_risk_cockpit_page()
    elif page=="Institutional Portfolio Concentration Intelligence": portfolio_concentration_page()
    elif page=="Historical Crisis Replay & Reverse Stress": historical_crisis_replay_page()
    elif page=="Liquidity Stress & Redemption Capacity Engine": liquidity_redemption_page()
    elif page=="Collateral & Margin Management": collateral_margin_page()
    elif page=="Fund Treasury & Cash Forecasting": treasury_cash_forecast_page()
    elif page=="Institutional Liquidity Risk & Funding Intelligence": institutional_liquidity_risk_page()
    elif page=="Institutional Contingency Funding Plan": contingency_funding_page()
    elif page=="Intraday Liquidity Control Tower & Emergency Funding Optimization": intraday_liquidity_control_tower_page()
    elif page=="Liquidity Incident Management & Payment Failure Recovery": payment_failure_incident_management_page()
    elif page=="Payment Recovery Orchestration & Settlement Retry": payment_recovery_orchestration_page()
    elif page=="Bank Statement Matching & Settlement Confirmation Control": bank_settlement_confirmation_page()
    elif page=="SWIFT / ISO 20022 Message Validation & Payment Lifecycle": swift_iso20022_validation_page()
    elif page=="SWIFT Message Reconciliation, Payment Status & Return Analytics": swift_message_reconciliation_page()
    elif page=="Payment Repair Queue & Exception Case Management": payment_repair_case_page()
    elif page=="Treasury Operations & Cash Position Control": treasury_cash_position_page()
    elif page=="Treasury Forecast Scenarios & Cash Pool Visibility": treasury_forecast_scenarios_page()
    elif page=="Treasury Cash Pooling & Sweep Control": treasury_cash_pool_sweep_page()
    elif page=="Intercompany Funding & Transfer Pricing Control": intercompany_funding_page()
    elif page=="Intercompany Loan Balance Confirmation & Reconciliation": intercompany_balance_reconciliation_page()
    elif page=="Intercompany Netting & Settlement Optimization": intercompany_netting_page()
    elif page=="Bank Fee & Cash Account Cost Analytics": bank_fee_analytics_page()
    elif page=="Facility Utilization & Covenant Compliance": facility_covenant_page()
    elif page=="Counterparty Exposure & Settlement Risk Analytics": counterparty_settlement_risk_page()
    elif page=="Bank Account Mandate & Signatory Control": bank_account_mandate_page()
    elif page=="Intercompany Interest Accrual & Settlement Reconciliation": intercompany_interest_accrual_page()
    elif page=="Intercompany Maturity Ladder & Refinancing Concentration": intercompany_maturity_ladder_page()
    elif page=="Intercompany Interest Rate Reset & Benchmark Repricing": intercompany_rate_reset_page()
    elif page=="Intercompany Debt Service & Amortization Forecast": intercompany_debt_service_page()
    elif page=="Debt Covenant Headroom & Forecast Stress": debt_covenant_forecast_page()
    elif page=="Debt Prepayment & Refinancing Decision Engine": debt_refinancing_page()
    elif page=="Covenant Cure, Waiver & Remediation Control": covenant_remediation_page()
    elif page=="Debt Interest-Rate Hedging & Hedge Effectiveness": debt_interest_rate_hedging_page()
    elif page=="Treasury Funding Cost Attribution & Liquidity Cost Allocation": funding_cost_allocation_page()
    elif page=="Funds Transfer Pricing & Liquidity Premium Analytics": funds_transfer_pricing_page()
    elif page=="Asset-Liability Repricing Gap & NII Sensitivity": repricing_gap_page()
    elif page=="Basel Liquidity Ratios & HQLA Control": liquidity_ratios_page()
    elif page=="Deposit Beta & Customer Pricing Margin Analytics": deposit_beta_page()
    elif page=="FX Forward Curve & Covered Interest Parity Analytics": fx_forward_page()
    elif page=="FX Swap Rollover & Funding Cost Analytics": fx_swap_rollover_page()
    elif page=="Collateral Optimization & Intraday Liquidity Control": collateral_intraday_control_page()
    elif page=="Collateral Reconciliation, Margin Dispute & Settlement Optimization": collateral_settlement_control_page()
    elif page=="Settlement & Custody Operations": settlement_custody_page()
    elif page=="Institutional Fund Investor & Transfer Agency Operations": fund_investor_operations_page()
    elif page=="Institutional Fund Distribution, Share Class & Compliance": fund_institutional_services_page()
    elif page=="Fund Administrator Reconciliation & NAV Restatement Control": fund_admin_controls_page()
    elif page=="Institutional Fund Data Integration & Close Governance": fund_data_integration_page()
    elif page=="Fund Consolidated Reporting & NAV Control": fund_consolidated_reporting_page()
    elif page=="Institutional Portfolio & Fund Operations Control Tower": portfolio_fund_control_tower_page()
    elif page=="Institutional Fund Administration Control Center": fund_administration_page()
    elif page=="Institutional Fund Accounting & General Ledger": fund_general_ledger_page()
    elif page=="Fund Period Closing & Audit Control Center": fund_period_close_page()
    elif page=="Fund Accrual, Fee & Multi-Currency Accounting Engine": fund_accrual_fx_page()
    elif page=="Fund Investment Accounting & NAV Bridge": investment_accounting_page()
    elif page=="Fund Income Accrual & Corporate Action Journal Engine": income_corporate_action_page()
    elif page=="Institutional Corporate Action Accounting & Reconciliation": corporate_action_accounting_page()
    elif page=="Institutional Brinson-Fachler Benchmark Attribution": brinson_attribution_page()
    elif page=="Institutional Multi-Asset Risk & Performance Intelligence": multi_asset_risk_page()
    elif page=="Institutional Portfolio Optimization & Allocation Intelligence": institutional_portfolio_optimization_page()
    elif page=="Institutional Fixed-Income & Bond Portfolio Intelligence": fixed_income_portfolio_intelligence_page()
    elif page=="Institutional Bond Ladder & Liability-Driven Investment": bond_ladder_ldi_page()
    elif page=="Institutional Credit Portfolio & Default Risk Intelligence": credit_portfolio_intelligence_page()
    elif page=="Counterparty Credit Risk & XVA Intelligence": counterparty_risk_intelligence_page()
    elif page=="Institutional Interest Rate Swap Analytics": interest_rate_swap_analytics_page()
    elif page=="Institutional Options Pricing & Greeks Intelligence": options_pricing_greeks_page()
    elif page=="Institutional Futures, Forwards & Commodity Derivatives Intelligence": futures_forwards_analytics_page()
    elif page=="Institutional CDS & Credit Derivatives Intelligence": institutional_cds_page()
    elif page=="Institutional Credit Index & Tranche Analytics": institutional_credit_tranche_page()
    elif page=="Institutional Structured Credit & CLO Analytics": institutional_clo_page()
    elif page=="Institutional Securitization & ABS Analytics": institutional_abs_page()
    elif page=="Institutional Mortgage-Backed Securities (MBS) Analytics": institutional_mbs_page()
    elif page=="Institutional Commercial Mortgage-Backed Securities (CMBS) Analytics": institutional_cmbs_page()
    elif page=="Institutional Agency MBS & Mortgage Servicing Analytics": agency_mbs_servicing_page()
    elif page=="Agency MBS Prepayment, Pool Factor & Investor Remittance Intelligence": agency_mbs_prepaid_reporting_page()
    elif page=="Agency MBS Effective Duration, Convexity & OAS Analytics": agency_mbs_rate_risk_page()
    elif page=="Agency MBS TBA, Dollar-Roll & Specified-Pool Analytics": agency_mbs_execution_page()
    elif page=="Institutional Analytics Suite": institutional_analytics_suite_page(history)
    elif page=="Institutional Block Trade Allocation": block_trade_allocation_page()
    else:
        st.error("Workspace route is not registered.")
        st.caption(f"Workspace '{page}' is listed in navigation but has no page handler.")
    st.markdown('<div style="border-top:1px solid #263545;margin:18px 0 8px"></div>',unsafe_allow_html=True)
    st.caption(f"ULIL TERMINAL · {page.upper()} · Independent Streamlit adaptation · Provider-dependent market data · Research only; no trade execution.")

if __name__=="__main__": main()
