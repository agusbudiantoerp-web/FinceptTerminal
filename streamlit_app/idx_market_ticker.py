from __future__ import annotations

from datetime import datetime, timezone
import io
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


# Default reference baskets. Review constituent membership against the latest IDX
# announcement; users can replace these lists with an official IDX constituent CSV.
LQ45_DEFAULT = """
AADI ADMR ADRO AKRA AMMN AMRT ANTM ASII BBCA BBNI BBRI BBTN BMRI BRPT BUMI
CPIN DEWA ELSA EMTK ERAA ESSA EXCL GGRM GOTO HRTA ICBP INCO INDF INDY
INKP ISAT ITMG JPFA KLBF MBMA MDKA MEDC PGAS PTBA PWON SMGR TLKM UNTR UNVR WIFI
""".split()

KOMPAS100_DEFAULT = """
AADI ACES ADMR ADRO AKRA AMMN AMRT ANTM ARCI ARTO ASII BBCA BBNI BBRI BBTN
BBYB BFIN BIPI BKSL BMRI BNBR BRIS BRMS BSDE BUKA BULL BUMI BUVA CBDK CMRY
COIN CPIN CTRA CUAN DEWA DSNG ELSA EMAS EMTK ENRG ERAA ESSA EXCL GGRM GOTO
HEAL HRTA HRUM ICBP IMPC INCO INDF INDY INET INKP ISAT ITMG JPFA JSMR KIJA
KLBF KPIG LSIP MAPA MAPI MBMA MDKA MEDC MIKA MINA MYOR NCKL PANI PGAS PGEO
PNLF PSAB PTBA PTRO PWON RAJA RATU RMKE SCMA SGER SMGR SMIL SMRA SSIA TAPG
TINS TLKM TOBA TOWR TPIA UNTR UNVR WIFI WIRG
""".split()


def _normalize_membership(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"Index", "Ticker"}
    if not required.issubset(frame.columns):
        raise ValueError("CSV wajib memiliki kolom Index dan Ticker.")
    data = frame.copy()
    data["Index"] = data["Index"].astype(str).str.strip().str.upper()
    data["Ticker"] = data["Ticker"].astype(str).str.strip().str.upper()
    data = data[data["Index"].isin(["LQ45", "KOMPAS100"])]
    data["Ticker"] = data["Ticker"].str.replace(r"\.JK$", "", regex=True)
    data = data[data["Ticker"].str.fullmatch(r"[A-Z0-9]+", na=False)]
    data["Yahoo Symbol"] = data["Ticker"] + ".JK"
    data["Yahoo Ticker"] = data["Yahoo Symbol"]  # Backward-compatible alias
    if "Company" not in data:
        data["Company"] = ""
    return data.drop_duplicates(["Index", "Ticker"]).reset_index(drop=True)


def default_membership() -> pd.DataFrame:
    rows = []
    for index_name, tickers in [("LQ45", LQ45_DEFAULT), ("KOMPAS100", KOMPAS100_DEFAULT)]:
        rows.extend({"Index": index_name, "Ticker": ticker, "Company": ""} for ticker in tickers)
    return _normalize_membership(pd.DataFrame(rows))


@st.cache_data(ttl=45, show_spinner=False)
def fetch_idx_quotes(symbols: tuple[str, ...]) -> tuple[pd.DataFrame, str]:
    """Fetch Yahoo Finance intraday quotes in small batches to limit provider timeouts."""
    symbols = tuple(dict.fromkeys(symbols))
    rows = []
    def series_for(frame: pd.DataFrame, symbol: str, field: str, batch_size: int) -> pd.Series:
        if frame is None or frame.empty:
            return pd.Series(dtype=float)
        try:
            if isinstance(frame.columns, pd.MultiIndex):
                if (symbol, field) in frame.columns:
                    return pd.to_numeric(frame[(symbol, field)], errors="coerce").dropna()
                if (field, symbol) in frame.columns:
                    return pd.to_numeric(frame[(field, symbol)], errors="coerce").dropna()
                return pd.Series(dtype=float)
            if field in frame.columns and batch_size == 1:
                return pd.to_numeric(frame[field], errors="coerce").dropna()
        except Exception:
            pass
        return pd.Series(dtype=float)
    for offset in range(0, len(symbols), 20):
        batch = symbols[offset:offset + 20]
        try:
            intraday = yf.download(tickers=list(batch), period="1d", interval="1m", group_by="ticker", auto_adjust=False, prepost=False, progress=False, threads=True, timeout=25)
        except Exception:
            intraday = pd.DataFrame()
        try:
            daily = yf.download(tickers=list(batch), period="5d", interval="1d", group_by="ticker", auto_adjust=False, prepost=False, progress=False, threads=True, timeout=25)
        except Exception:
            daily = pd.DataFrame()
        for symbol in batch:
            close = series_for(intraday, symbol, "Close", len(batch))
            volume = series_for(intraday, symbol, "Volume", len(batch))
            high = series_for(intraday, symbol, "High", len(batch))
            low = series_for(intraday, symbol, "Low", len(batch))
            daily_close = series_for(daily, symbol, "Close", len(batch))
            last = float(close.iloc[-1]) if len(close) else np.nan
            previous = float(daily_close.iloc[-2]) if len(daily_close) >= 2 else np.nan
            if not np.isfinite(last):
                last = float(daily_close.iloc[-1]) if len(daily_close) else np.nan
                quote_type = "DAILY FALLBACK" if np.isfinite(last) else "NO DATA"
            else:
                quote_type = "INTRADAY 1-MIN"
            change = (last / previous - 1) * 100 if np.isfinite(last) and np.isfinite(previous) and previous else np.nan
            rows.append({"Ticker": symbol.removesuffix(".JK"), "Yahoo Symbol": symbol, "Last (IDR)": last, "Change %": change, "Day High": float(high.max()) if len(high) else np.nan, "Day Low": float(low.min()) if len(low) else np.nan, "Volume": int(volume.sum()) if len(volume) else np.nan, "Quote Type": quote_type, "Quote Time": str(close.index[-1]) if len(close) else (str(daily_close.index[-1]) if len(daily_close) else "")})
    return pd.DataFrame(rows), datetime.now(timezone.utc).isoformat()


def _render_scrolling_ticker(quotes: pd.DataFrame) -> None:
    """Render a continuously scrolling, right-to-left market ticker."""
    if quotes is None or quotes.empty:
        return
    valid = quotes[quotes["Last (IDR)"].notna()].copy()
    if valid.empty:
        return

    items = []
    for _, row in valid.sort_values("Ticker").iterrows():
        ticker = escape(str(row.get("Ticker", "")))
        price = row.get("Last (IDR)", np.nan)
        change = row.get("Change %", np.nan)
        try:
            price = float(price)
        except (TypeError, ValueError):
            price = np.nan
        try:
            change = float(change)
        except (TypeError, ValueError):
            change = np.nan
        if not np.isfinite(price):
            continue
        if np.isfinite(change):
            color = "#39d98a" if change > 0 else "#ff6577" if change < 0 else "#c4cfda"
            change_text = f"{change:+.2f}%"
        else:
            color = "#c4cfda"
            change_text = "N/A"
        items.append(
            f'<span class="idx-ticker-item"><b>{ticker}</b>'
            f'<span class="idx-ticker-price">Rp {price:,.0f}</span>'
            f'<span class="idx-ticker-change" style="color:{color}">{change_text}</span></span>'
        )
    if not items:
        return
    sequence = " <span class='idx-ticker-separator'>◆</span> ".join(items)
    st.markdown(
        f"""
        <style>
        .idx-ticker-window{{width:100%;overflow:hidden;white-space:nowrap;margin:8px 0 12px;
            border:1px solid #26394d;border-radius:8px;background:#07111c;padding:10px 0;}}
        .idx-ticker-track{{display:flex;width:max-content;align-items:center;
            animation:idx-ticker-scroll 180s linear infinite;will-change:transform;}}
        .idx-ticker-window:hover .idx-ticker-track{{animation-play-state:paused;}}
        .idx-ticker-group{{display:flex;align-items:center;flex-shrink:0;}}
        .idx-ticker-item{{display:inline-flex;align-items:center;gap:9px;padding:0 17px;
            color:#dce6f0;font:12px/1.2 Arial,sans-serif;}}
        .idx-ticker-price{{font-weight:700;color:#f4f7fb;font-variant-numeric:tabular-nums;}}
        .idx-ticker-change{{font-weight:700;font-variant-numeric:tabular-nums;}}
        .idx-ticker-separator{{color:#52677d;font-size:9px;}}
        @keyframes idx-ticker-scroll{{from{{transform:translateX(0)}}to{{transform:translateX(-50%)}}}}
        @media(prefers-reduced-motion:reduce){{.idx-ticker-track{{animation:none;}}}}
        </style>
        <div class="idx-ticker-window" aria-label="IDX stock prices scrolling right to left">
          <div class="idx-ticker-track">
            <div class="idx-ticker-group">{sequence}</div>
            <div class="idx-ticker-group" aria-hidden="true">{sequence}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_index_table(title: str, members: pd.DataFrame, quotes: pd.DataFrame, key: str) -> None:
    st.subheader(title)
    merged = members.merge(quotes, on="Ticker", how="left", suffixes=("", "_quote"))
    if "Company" in merged and merged["Company"].astype(str).str.len().gt(0).any():
        columns = ["Ticker", "Company", "Last (IDR)", "Change %", "Day High", "Day Low", "Volume", "Quote Type"]
    else:
        columns = ["Ticker", "Last (IDR)", "Change %", "Day High", "Day Low", "Volume", "Quote Type"]
    for col in columns:
        if col not in merged:
            merged[col] = np.nan
    merged = merged[columns].sort_values("Change %", ascending=False, na_position="last")
    available = int(merged["Last (IDR)"].notna().sum())
    up = int((merged["Change %"] > 0).sum())
    down = int((merged["Change %"] < 0).sum())
    a, b, c = st.columns(3)
    a.metric("COVERAGE", f"{available}/{len(members)}")
    b.metric("ADVANCERS", up)
    c.metric("DECLINERS", down)
    st.dataframe(
        merged, use_container_width=True, hide_index=True, height=430,
        column_config={
            "Last (IDR)": st.column_config.NumberColumn(format="Rp %.2f"),
            "Day High": st.column_config.NumberColumn(format="%.2f"),
            "Day Low": st.column_config.NumberColumn(format="%.2f"),
            "Change %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Volume": st.column_config.NumberColumn(format="%d"),
        },
    )
    st.download_button(
        f"EXPORT {key} CSV", merged.to_csv(index=False).encode("utf-8"),
        file_name=f"ulil_{key.lower()}_live_quotes.csv", mime="text/csv", key=f"download_{key}",
    )


@st.fragment(run_every="60s")
def idx_market_ticker_strip() -> None:
    st.markdown(
        """
        <style>
        .idx-strip{margin:10px 0 14px;padding:10px 12px;border:1px solid #24364a;
        border-radius:10px;background:linear-gradient(100deg,#0b1521,#101d2b);}
        .idx-strip-title{font-size:11px;letter-spacing:1.5px;color:#8ba5bd;font-weight:700;margin-bottom:8px}
        .idx-strip-note{font-size:10px;color:#8293a5;margin-top:6px}
        </style>
        <div class="idx-strip"><div class="idx-strip-title">IDX EQUITY TICKER · LQ45 / KOMPAS100</div>
        """, unsafe_allow_html=True,
    )
    with st.expander("LIVE IDX STOCK BOARD · Yahoo Finance", expanded=True):
        st.caption("Harga saham konstituen LQ45 dan KOMPAS100. Refresh berkala melalui Yahoo Finance; data dapat terlambat, tidak dijamin real-time, dan bergantung pada ketersediaan simbol.")
        membership = default_membership()
        uploaded = st.file_uploader(
            "Perbarui daftar konstituen resmi (CSV: Index,Ticker,Company)",
            type=["csv"], key="idx_constituents_upload",
            help="Gunakan daftar terbaru dari pengumuman BEI. Nilai Index harus LQ45 atau KOMPAS100.",
        )
        if uploaded is not None:
            try:
                membership = _normalize_membership(pd.read_csv(uploaded))
                st.success(f"Daftar konstituen dimuat: {len(membership)} baris.")
            except Exception as exc:
                st.error(f"File konstituen tidak valid: {exc}")
        refresh = st.button("↻ REFRESH IDX QUOTES", type="primary", use_container_width=True, key="refresh_idx_ticker")
        if refresh:
            fetch_idx_quotes.clear()
            st.session_state["idx_quotes_enabled"] = True
        # Do not block the entire Streamlit script on a multi-batch Yahoo request
        # during the initial page render. Users can activate the live board on demand.
        if not st.session_state.get("idx_quotes_enabled", False):
            st.info("Papan harga IDX dimuat sesuai permintaan agar navigasi workspace tetap responsif. Tekan REFRESH IDX QUOTES untuk mengambil data Yahoo Finance.")
            st.markdown("</div>", unsafe_allow_html=True)
            return
        symbols = tuple(sorted(set(membership["Yahoo Symbol"].tolist())))
        with st.spinner(f"Mengambil harga {len(symbols)} saham IDX dari Yahoo Finance…"):
            quotes, refreshed = fetch_idx_quotes(symbols)
        st.caption(f"Last retrieval: {refreshed} · Cache: 45 detik · Auto refresh: setiap 60 detik")
        st.caption("Harga diperbarui otomatis setiap 60 detik setelah papan diaktifkan. Harga intraday Yahoo tersedia jika feed simbol tersebut aktif.")
        _render_scrolling_ticker(quotes)
        if quotes.empty or quotes["Last (IDR)"].notna().sum() == 0:
            st.warning("Yahoo Finance belum mengembalikan harga untuk simbol IDX pada sesi ini. Coba refresh saat jam perdagangan.")
            return
        lq, comp = st.tabs(["IDX LQ45", "IDX KOMPAS100"])
        with lq:
            _render_index_table("LQ45 · CONSTITUENT STOCK PRICES", membership[membership["Index"] == "LQ45"], quotes, "LQ45")
        with comp:
            _render_index_table("KOMPAS100 · CONSTITUENT STOCK PRICES", membership[membership["Index"] == "KOMPAS100"], quotes, "KOMPAS100")
        st.caption("Sumber harga: Yahoo Finance melalui yfinance. Quote type membedakan intraday 1-menit dan fallback daily close. Daftar LQ45 mengikuti pengumuman insidental BEI efektif 18 Nov 2026–29 Jan 2027; daftar KOMPAS100 mengikuti evaluasi efektif 3 Agu 2026–29 Jan 2027. Unggah CSV BEI terbaru bila ada evaluasi lanjutan.")
    st.markdown("</div>", unsafe_allow_html=True)
