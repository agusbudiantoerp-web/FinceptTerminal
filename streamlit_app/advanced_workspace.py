from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


PRESETS = {
    "Market Desk": ["Global Indices", "Watchlist", "Primary Chart", "Technical Snapshot"],
    "Research Desk": ["Primary Chart", "Technical Snapshot", "Company Snapshot", "Relative Performance"],
    "Portfolio & Risk": ["Watchlist", "Portfolio Returns", "Correlation Matrix", "Primary Chart"],
    "Macro Desk": ["Global Indices", "Commodities", "Relative Performance"],
}
AVAILABLE = ["Global Indices", "Watchlist", "Primary Chart", "Technical Snapshot", "Company Snapshot", "Portfolio Returns", "Correlation Matrix", "Relative Performance", "Commodities"]
DEFAULT_TICKERS = "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, AAPL, MSFT"


def _symbols(raw: str) -> list[str]:
    return list(dict.fromkeys(x.strip().upper() for x in str(raw).replace("\n", ",").split(",") if x.strip()))[:20]


def workspace_builder_page(history, close_series, price_chart, technical_frame, download_prices, info, fmt) -> None:
    st.title("ADVANCED WORKSPACE & DASHBOARD BUILDER")
    st.caption("Compose a multi-panel research workspace, reorder panels, select grid width and export/import layout presets. Layouts persist in the current Streamlit session; server-side account sync and native drag-docking are not available.")
    if "ulil_ws_layouts" not in st.session_state:
        st.session_state.ulil_ws_layouts = dict(PRESETS)
    if "ulil_ws_active_panels" not in st.session_state:
        st.session_state.ulil_ws_active_panels = list(PRESETS["Market Desk"])
    if "ulil_ws_tickers" not in st.session_state:
        st.session_state.ulil_ws_tickers = DEFAULT_TICKERS

    saved = st.session_state.ulil_ws_layouts
    names = list(saved)
    top_a, top_b, top_c = st.columns([1.4, 1, 1])
    with top_a:
        choice = st.selectbox("Load workspace", names + ["Custom"], key="ulil_ws_load_choice")
    with top_b:
        columns = st.selectbox("Grid columns", [1, 2, 3, 4], index=2, key="ulil_ws_columns")
    with top_c:
        layout_name = st.text_input("Layout name", "My Research Workspace", key="ulil_ws_name")
    if st.session_state.get("ulil_ws_last_choice") != choice:
        if choice != "Custom":
            st.session_state.ulil_ws_active_panels = list(saved[choice])
            st.session_state["ulil_ws_panels"] = list(saved[choice])
        st.session_state.ulil_ws_last_choice = choice
    active = st.multiselect("Visible panels · order determines reading sequence", AVAILABLE, default=[p for p in st.session_state.ulil_ws_active_panels if p in AVAILABLE], key="ulil_ws_panels")
    st.session_state.ulil_ws_active_panels = active
    ticker_raw = st.text_input("Workspace instruments", st.session_state.ulil_ws_tickers, key="ulil_ws_ticker_input")
    st.session_state.ulil_ws_tickers = ticker_raw
    symbols = _symbols(ticker_raw)
    actions_a, actions_b, actions_c = st.columns(3)
    with actions_a:
        if st.button("SAVE LAYOUT", use_container_width=True, type="primary"):
            if not layout_name.strip():
                st.error("Masukkan nama layout.")
            elif not active:
                st.error("Pilih setidaknya satu panel.")
            else:
                saved[layout_name.strip()[:60]] = list(active)
                st.session_state.ulil_ws_layouts = saved
                st.success(f"Layout '{layout_name.strip()}' disimpan pada sesi ini.")
                st.rerun()
    with actions_b:
        payload = json.dumps({"version": 1, "name": layout_name, "columns": columns, "tickers": ticker_raw, "panels": active}, indent=2)
        st.download_button("EXPORT LAYOUT JSON", payload.encode("utf-8"), "ulil_workspace_layout.json", "application/json", use_container_width=True)
    with actions_c:
        uploaded = st.file_uploader("IMPORT LAYOUT JSON", type=["json"], key="ulil_ws_import")
        if uploaded is not None:
            try:
                obj = json.load(uploaded)
                panels = obj.get("panels", [])
                if obj.get("version") != 1 or not isinstance(panels, list) or not panels or any(x not in AVAILABLE for x in panels):
                    raise ValueError("Format versi atau daftar panel tidak valid.")
                st.session_state.ulil_ws_active_panels = panels
                st.session_state.ulil_ws_tickers = str(obj.get("tickers", DEFAULT_TICKERS))
                imported_name = str(obj.get("name", "Imported Workspace"))[:60]
                st.session_state.ulil_ws_layouts[imported_name] = panels
                st.session_state.ulil_ws_active_panels = panels
                st.session_state.ulil_ws_last_choice = "Custom"
                st.session_state["ulil_ws_panels"] = panels
                st.success("Layout berhasil diimpor ke sesi aktif.")
                st.rerun()
            except Exception as exc:
                st.error(f"Import gagal: {exc}")

    if not symbols:
        st.warning("Tambahkan ticker untuk mengaktifkan panel instrumen.")
        return
    panel_width = max(1, int(columns))
    st.divider()
    for offset in range(0, len(active), panel_width):
        row_panels = active[offset:offset + panel_width]
        cols = st.columns(len(row_panels), gap="medium")
        for col, panel in zip(cols, row_panels):
            with col:
                st.markdown(f"#### {panel.upper()}")
                if panel == "Global Indices":
                    rows = []
                    for label, ticker in [("S&P 500", "^GSPC"), ("NASDAQ", "^IXIC"), ("DOW", "^DJI"), ("IDX", "^JKSE"), ("NIKKEI", "^N225"), ("HANG SENG", "^HSI")]:
                        series = close_series(history(ticker, "5d"))
                        rows.append({"Index": label, "Last": float(series.iloc[-1]) if len(series) else np.nan, "Change %": float((series.iloc[-1] / series.iloc[-2] - 1) * 100) if len(series) > 1 else np.nan})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                elif panel == "Watchlist":
                    rows = []
                    for ticker in symbols:
                        series = close_series(history(ticker, "5d"))
                        rows.append({"Ticker": ticker, "Last": float(series.iloc[-1]) if len(series) else np.nan, "Change %": float((series.iloc[-1] / series.iloc[-2] - 1) * 100) if len(series) > 1 else np.nan})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                elif panel == "Primary Chart":
                    ticker = st.selectbox("Chart ticker", symbols, key=f"ws_chart_{offset}_{panel}")
                    period = st.selectbox("Chart range", ["3mo", "6mo", "1y", "2y", "5y"], index=2, key=f"ws_period_{offset}_{panel}")
                    price_chart(history(ticker, period), ticker)
                elif panel == "Technical Snapshot":
                    ticker = st.selectbox("Technical ticker", symbols, key=f"ws_tech_{offset}_{panel}")
                    series = close_series(history(ticker, "2y"))
                    if not series.empty:
                        frame = technical_frame(series)
                        st.metric("RSI 14", fmt(frame["RSI14"].iloc[-1]))
                        st.metric("MACD", fmt(frame["MACD"].iloc[-1]))
                        st.dataframe(frame.tail(12), use_container_width=True)
                    else:
                        st.info("Technical history unavailable.")
                elif panel == "Company Snapshot":
                    ticker = st.selectbox("Company ticker", symbols, key=f"ws_info_{offset}_{panel}")
                    data = info(ticker)
                    for label, key in [("Company", "longName"), ("Exchange", "exchange"), ("Currency", "currency"), ("Sector", "sector"), ("Market Cap", "marketCap"), ("P/E", "trailingPE"), ("P/B", "priceToBook")]:
                        st.write(f"**{label}:** {data.get(key, '—')}")
                elif panel == "Portfolio Returns":
                    prices = download_prices(symbols, "1y")
                    if len(prices.columns):
                        rebased = prices.divide(prices.bfill().iloc[0]).multiply(100)
                        st.line_chart(rebased, height=260)
                        st.caption("Normalized close index; not a weighted portfolio return.")
                    else:
                        st.info("No overlapping price history.")
                elif panel == "Correlation Matrix":
                    prices = download_prices(symbols, "1y")
                    if len(prices.columns) > 1:
                        corr = prices.pct_change(fill_method=None).corr(min_periods=20)
                        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
                        fig.update_layout(template="plotly_dark", height=340)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("At least two valid instruments are required.")
                elif panel == "Relative Performance":
                    prices = download_prices(symbols, "1y")
                    if len(prices.columns):
                        normalized = prices.divide(prices.bfill().iloc[0]).multiply(100)
                        st.line_chart(normalized, height=280)
                    else:
                        st.info("No data for relative performance.")
                elif panel == "Commodities":
                    rows = []
                    for label, ticker in [("Gold", "GC=F"), ("WTI Crude", "CL=F"), ("Brent", "BZ=F"), ("Copper", "HG=F")]:
                        series = close_series(history(ticker, "5d"))
                        rows.append({"Commodity": label, "Last": float(series.iloc[-1]) if len(series) else np.nan})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Data is provider-dependent and may be delayed, missing or adjusted. Session layouts are not cloud-synced across devices. Panels are responsive columns, not native detachable windows.")
