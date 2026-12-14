from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


FACTOR_COLUMNS = {
    "Momentum": "12M Momentum %",
    "Value": "Earnings Yield %",
    "Quality": "ROE %",
    "Low Volatility": "Annualized Volatility %",
}


def calculate_factor_scores(
    frame: pd.DataFrame, weights: dict[str, float] | None = None, min_factors: int = 2
) -> pd.DataFrame:
    """Weighted cross-sectional percentile ranks; missing factors are not imputed."""
    if not isinstance(min_factors, (int, np.integer)) or isinstance(min_factors, (bool, np.bool_)) or not 1 <= min_factors <= 4:
        raise ValueError("min_factors must be an integer from 1 to 4.")
    if frame is None or not isinstance(frame, pd.DataFrame):
        raise ValueError("Factor input must be a DataFrame.")
    if frame.empty:
        return frame.copy()
    if frame.columns.has_duplicates:
        raise ValueError("Factor input columns must be unique.")
    if "Ticker" not in frame.columns:
        raise ValueError("Factor input requires a Ticker column.")
    tickers = frame["Ticker"].astype(str).str.strip()
    if tickers.eq("").any() or tickers.duplicated().any():
        raise ValueError("Ticker values must be non-empty and unique.")
    data = frame.copy()
    factor_names = ("Momentum", "Value", "Quality", "Low Volatility")
    supplied_weights = weights or {name: 1.0 for name in factor_names}
    if not isinstance(supplied_weights, dict) or set(supplied_weights) - set(factor_names):
        raise ValueError("Weights may only contain Momentum, Value, Quality and Low Volatility.")
    normalized_weights = {}
    for name in factor_names:
        value = supplied_weights.get(name, 1.0)
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Factor weights must be numeric, not boolean.")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Factor weights must be finite non-negative numbers.") from exc
        if not np.isfinite(value) or value < 0:
            raise ValueError("Factor weights must be finite non-negative numbers.")
        normalized_weights[name] = value
    if sum(normalized_weights.values()) <= 0:
        raise ValueError("At least one factor weight must be positive.")
    specifications = {
        "Momentum": ("12M Momentum %", True),
        "Value": ("Earnings Yield %", True),
        "Quality": ("ROE %", True),
        "Low Volatility": ("Annualized Volatility %", False),
    }
    score_cols = []
    for label, (column, higher_is_better) in specifications.items():
        if column not in data:
            data[column] = np.nan
        values = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if values.notna().sum() >= 2:
            score = values.rank(pct=True, ascending=higher_is_better) * 100
            data[label + " Score"] = score
        else:
            data[label + " Score"] = np.nan
        score_cols.append(label + " Score")
    score_weights = pd.Series({name + " Score": normalized_weights[name] for name in factor_names})
    active_weights = score_weights[score_weights > 0]
    weighted_scores = data[active_weights.index].mul(active_weights, axis="columns")
    available_weight = data[active_weights.index].notna().mul(active_weights, axis="columns").sum(axis=1)
    data["Composite Factor Score"] = weighted_scores.sum(axis=1, min_count=1).div(available_weight.where(available_weight > 0))
    for name in factor_names:
        contribution_column = f"{name} Weighted Contribution"
        factor_column = f"{name} Score"
        data[contribution_column] = (
            data[factor_column] * normalized_weights[name]
            / available_weight.where(available_weight > 0)
        )
    data["Available Factors"] = data[score_cols].notna().sum(axis=1)
    # Dispersion is a transparent measure of factor disagreement, not a forecast.
    factor_matrix = data[score_cols]
    data["Factor Score Dispersion"] = factor_matrix.std(axis=1, ddof=0)
    data["Factor Score Range"] = factor_matrix.max(axis=1) - factor_matrix.min(axis=1)
    data["Strongest Factor"] = factor_matrix.idxmax(axis=1).str.replace(" Score", "", regex=False)
    data["Weakest Factor"] = factor_matrix.idxmin(axis=1).str.replace(" Score", "", regex=False)
    insufficient_coverage = data["Available Factors"] < min_factors
    data.loc[insufficient_coverage, ["Factor Score Dispersion", "Factor Score Range",
                                     "Strongest Factor", "Weakest Factor"]] = np.nan
    data["Factor Balance Score"] = (
        data["Composite Factor Score"] - 0.5 * data["Factor Score Dispersion"]
    ).clip(lower=0, upper=100)
    contribution_cols = [f"{name} Weighted Contribution" for name in factor_names]
    data["Weighted Contribution Total"] = data[contribution_cols].sum(axis=1, min_count=1)
    data["Contribution Reconciliation Difference"] = (
        data["Weighted Contribution Total"] - data["Composite Factor Score"]
    )
    data.loc[data["Available Factors"] < min_factors, "Composite Factor Score"] = np.nan
    data = data.sort_values(["Composite Factor Score", "Ticker"], ascending=[False, True], na_position="last")
    data["Factor Rank"] = pd.Series(
        np.where(data["Composite Factor Score"].notna(),
                 data["Composite Factor Score"].rank(method="min", ascending=False), np.nan),
        index=data.index
    )

    # Sector-relative ranks compare each company with peers in the same sector.
    # A sector with fewer than two valid observations has no comparable rank.
    if "Sector" in data.columns:
        sector_score_cols = []
        for label, (column, higher_is_better) in specifications.items():
            score_column = f"Sector Relative {label} Score"
            values = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            data[score_column] = values.groupby(data["Sector"], dropna=True).transform(
                lambda group: group.rank(pct=True, ascending=higher_is_better) * 100
                if group.notna().sum() >= 2 else pd.Series(np.nan, index=group.index)
            )
            sector_score_cols.append(score_column)
        active_sector_cols = [f"Sector Relative {name} Score"
                              for name in factor_names if normalized_weights[name] > 0]
        sector_weights = pd.Series(
            {f"Sector Relative {name} Score": normalized_weights[name]
             for name in factor_names if normalized_weights[name] > 0}
        )
        sector_weighted = data[active_sector_cols].mul(sector_weights, axis="columns")
        sector_available_weight = (
            data[active_sector_cols].notna().mul(sector_weights, axis="columns").sum(axis=1)
        )
        data["Sector Relative Composite Score"] = (
            sector_weighted.sum(axis=1, min_count=1)
            .div(sector_available_weight.where(sector_available_weight > 0))
        )
        for name in factor_names:
            contribution_column = f"Sector Relative {name} Weighted Contribution"
            factor_column = f"Sector Relative {name} Score"
            data[contribution_column] = (
                data[factor_column] * normalized_weights[name]
                / sector_available_weight.where(sector_available_weight > 0)
            )
        sector_contribution_cols = [f"Sector Relative {name} Weighted Contribution" for name in factor_names]
        data["Sector Relative Weighted Contribution Total"] = data[sector_contribution_cols].sum(axis=1, min_count=1)
        data["Sector Relative Contribution Reconciliation Difference"] = (
            data["Sector Relative Weighted Contribution Total"] - data["Sector Relative Composite Score"]
        )
        data["Sector Relative Available Factors"] = data[sector_score_cols].notna().sum(axis=1)
        data.loc[data["Sector Relative Available Factors"] < min_factors,
                 "Sector Relative Composite Score"] = np.nan
        data["Sector Relative Rank"] = data.groupby("Sector", dropna=True)[
            "Sector Relative Composite Score"
        ].rank(method="min", ascending=False)
    else:
        data["Sector Relative Composite Score"] = np.nan
        data["Sector Relative Available Factors"] = 0
        data["Sector Relative Weighted Contribution Total"] = np.nan
        data["Sector Relative Contribution Reconciliation Difference"] = np.nan
        data["Sector Relative Rank"] = np.nan
    return data.reset_index(drop=True)


def build_factor_snapshot(symbol: str, history: pd.DataFrame, info: dict | None = None) -> dict:
    info = info or {}
    if history is None or history.empty or "Close" not in history:
        raise ValueError(f"{symbol}: no closing-price history.")
    close = history["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = pd.to_numeric(close, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    close = close[close > 0].sort_index()
    if len(close) < 30:
        raise ValueError(f"{symbol}: fewer than 30 valid daily closes.")
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    wealth = (1 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    def momentum(days):
        if len(close) <= days:
            return np.nan
        return float((close.iloc[-1] / close.iloc[-days - 1] - 1) * 100)
    pe = pd.to_numeric(pd.Series([info.get("trailingPE")]), errors="coerce").iloc[0]
    pb = pd.to_numeric(pd.Series([info.get("priceToBook")]), errors="coerce").iloc[0]
    roe = pd.to_numeric(pd.Series([info.get("returnOnEquity")]), errors="coerce").iloc[0]
    margin = pd.to_numeric(pd.Series([info.get("profitMargins")]), errors="coerce").iloc[0]
    dividend = pd.to_numeric(pd.Series([info.get("dividendYield")]), errors="coerce").iloc[0]
    volume = history["Volume"] if "Volume" in history else pd.Series(dtype=float)
    volume = pd.to_numeric(volume, errors="coerce").dropna()
    avg_volume = float(volume.tail(20).mean()) if not volume.empty else np.nan
    earnings_yield = 100 / float(pe) if pd.notna(pe) and pe > 0 else np.nan
    return {
        "Ticker": symbol.upper(), "Company": info.get("shortName") or info.get("longName") or symbol.upper(),
        "Sector": info.get("sector"), "Industry": info.get("industry"),
        "Last": float(close.iloc[-1]), "1M Momentum %": momentum(21),
        "3M Momentum %": momentum(63), "6M Momentum %": momentum(126),
        "12M Momentum %": momentum(252),
        "Annualized Volatility %": float(returns.std(ddof=1) * np.sqrt(252) * 100),
        "Maximum Drawdown %": float(drawdown.min() * 100),
        "RSI 14": float(_rsi(close).iloc[-1]),
        "P/E": float(pe) if pd.notna(pe) else np.nan,
        "P/B": float(pb) if pd.notna(pb) else np.nan,
        "Earnings Yield %": earnings_yield,
        "ROE %": float(roe) * 100 if pd.notna(roe) else np.nan,
        "Profit Margin %": float(margin) * 100 if pd.notna(margin) else np.nan,
        "Dividend Yield %": float(dividend) * 100 if pd.notna(dividend) else np.nan,
        "Avg Volume 20D": avg_volume, "Observations": len(close),
    }


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_factor_universe(symbols: tuple[str, ...], period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, failures = [], []
    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period, interval="1d", auto_adjust=True, actions=False)
            rows.append(build_factor_snapshot(symbol, hist, ticker.info))
        except Exception as exc:
            failures.append({"Ticker": symbol, "Error": f"{type(exc).__name__}: {str(exc)[:180]}"})
    raw = pd.DataFrame(rows)
    scored = calculate_factor_scores(raw)
    return scored, pd.DataFrame(failures)


def advanced_factor_screener_page() -> None:
    st.title("GLOBAL ADVANCED FACTOR SCREENER")
    st.caption("Cross-sectional momentum, value, quality and low-volatility ranking for user-selected IDX / US / global tickers. Provider coverage and accounting definitions vary.")
    defaults = "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK, ASII.JK, AMRT.JK, ANTM.JK, ADRO.JK, AAPL, MSFT, NVDA, GOOGL, AMZN, META, JPM, XOM"
    raw = st.text_area("Universe · Yahoo Finance tickers", defaults, height=90, key="factor_screener_universe")
    period = st.selectbox("History window", ["1y", "2y", "5y"], index=1, key="factor_screener_period")
    minimum_factors = st.selectbox("Minimum available factor scores", [2, 3, 4], index=0, key="factor_screener_min_factors")
    symbols = tuple(dict.fromkeys(x.strip().upper() for x in raw.replace("\n", ",").split(",") if x.strip()))[:80]
    st.caption("Factor weights are normalized across the available factors for each instrument.")
    weight_cols = st.columns(4)
    factor_weights = {}
    for col, factor, default in zip(weight_cols, ("Momentum", "Value", "Quality", "Low Volatility"), (25, 25, 25, 25)):
        factor_weights[factor] = col.number_input(f"{factor} weight", min_value=0, max_value=100, value=default, step=5, key=f"factor_weight_{factor}")
    if st.button("RUN GLOBAL FACTOR SCAN", type="primary", key="run_global_factor_scan"):
        if not symbols:
            st.error("Enter at least one ticker.")
        elif sum(factor_weights.values()) <= 0:
            st.error("At least one factor weight must be greater than zero.")
        else:
            with st.spinner(f"Scanning {len(symbols)} instruments…"):
                result, failures = fetch_factor_universe(symbols, period)
            result = calculate_factor_scores(result, factor_weights, minimum_factors)
            st.session_state["ulil_factor_results"] = result
            st.session_state["ulil_factor_failures"] = failures
    data = st.session_state.get("ulil_factor_results", pd.DataFrame())
    failures = st.session_state.get("ulil_factor_failures", pd.DataFrame())
    if data.empty:
        st.info("Run the scan to calculate factor ranks. At least two comparable observations are needed for each cross-sectional factor.")
        if not failures.empty:
            st.dataframe(failures, use_container_width=True, hide_index=True)
        return
    sectors = sorted(data["Sector"].dropna().astype(str).unique())
    selected_sectors = st.multiselect("Sector filter", sectors, default=sectors, key="factor_screener_sectors")
    score_floor = st.slider("Minimum composite score", 0, 100, 0, key="factor_score_floor")
    view = data[(data["Sector"].isna() | data["Sector"].astype(str).isin(selected_sectors)) &
                (data["Available Factors"] >= minimum_factors) &
                (data["Composite Factor Score"] >= score_floor)].copy()
    view = view.sort_values("Composite Factor Score", ascending=False)
    a, b, c, d = st.columns(4)
    a.metric("UNIVERSE SCANNED", len(data))
    b.metric("RANKED", int(data["Composite Factor Score"].notna().sum()))
    c.metric("QUALIFIED", len(view))
    d.metric("TOP FACTOR SCORE", f"{view['Composite Factor Score'].max():.1f}" if not view.empty else "—")
    st.subheader("Composite factor ranking")
    st.caption("Global ranks compare the full scanned universe; sector-relative ranks compare only instruments with the same provider-reported sector.")
    total_weight = float(sum(factor_weights.values()))
    normalized_weight_text = " · ".join(
        f"{name} {weight / total_weight:.0%}" for name, weight in factor_weights.items()
    ) if total_weight > 0 else "Weights unavailable"
    st.caption(f"Active factor weighting · {normalized_weight_text}. Weights are renormalized per instrument over its available factors.")
    display_cols = ["Factor Rank", "Sector Relative Rank", "Ticker", "Company", "Sector", "Last",
                    "Composite Factor Score", "Sector Relative Composite Score",
                    "Available Factors", "Sector Relative Available Factors",
                    "Momentum Score", "Value Score", "Quality Score", "Low Volatility Score",
                    "Momentum Weighted Contribution", "Value Weighted Contribution",
                    "Quality Weighted Contribution", "Low Volatility Weighted Contribution",
                    "Weighted Contribution Total", "Contribution Reconciliation Difference"]
    st.dataframe(view[[c for c in display_cols if c in view.columns]], use_container_width=True, hide_index=True)
    st.subheader("Sector-relative factor ranking")
    sector_view = view.dropna(subset=["Sector Relative Composite Score"]).sort_values(
        ["Sector", "Sector Relative Composite Score"], ascending=[True, False]
    )
    if not sector_view.empty:
        sector_display = ["Sector", "Sector Relative Rank", "Ticker", "Company",
                          "Sector Relative Composite Score", "Sector Relative Available Factors",
                          "Sector Relative Momentum Weighted Contribution",
                          "Sector Relative Value Weighted Contribution",
                          "Sector Relative Quality Weighted Contribution",
                          "Sector Relative Low Volatility Weighted Contribution",
                          "Sector Relative Weighted Contribution Total",
                          "Sector Relative Contribution Reconciliation Difference"]
        st.dataframe(sector_view[[column for column in sector_display if column in sector_view]],
                     use_container_width=True, hide_index=True)
        sector_top = (sector_view.sort_values("Sector Relative Composite Score", ascending=False)
                      .groupby("Sector", dropna=True).head(3))
        st.plotly_chart(px.bar(sector_top.sort_values("Sector Relative Composite Score"),
                               x="Sector Relative Composite Score", y="Ticker", color="Sector",
                               orientation="h", title="Top three factor-ranked instruments per sector",
                               template="plotly_dark"), use_container_width=True)
    else:
        st.info("Sector-relative ranks require at least two valid observations per sector and the selected minimum factor coverage.")
    st.subheader("Risk-return and factor contribution analysis")
    scatter_data = view.dropna(subset=["Annualized Volatility %", "12M Momentum %", "Composite Factor Score"])
    if not scatter_data.empty:
        scatter = px.scatter(
            scatter_data, x="Annualized Volatility %", y="12M Momentum %",
            color="Sector", size="Composite Factor Score", hover_name="Ticker",
            hover_data=["Company", "Composite Factor Score", "Maximum Drawdown %"],
            title="Momentum versus realized volatility · bubble size = composite score",
            template="plotly_dark",
        )
        scatter.update_layout(height=430)
        st.plotly_chart(scatter, use_container_width=True)
    contribution_columns = [f"{name} Weighted Contribution"
                            for name in ("Momentum", "Value", "Quality", "Low Volatility")]
    if not view.empty:
        top_contributors = view.head(15)[["Ticker", *contribution_columns]].melt(
            id_vars="Ticker", var_name="Factor", value_name="Weighted Contribution"
        ).dropna(subset=["Weighted Contribution"])
        top_contributors["Factor"] = top_contributors["Factor"].str.replace(
            " Weighted Contribution", "", regex=False
        )
        if not top_contributors.empty:
            contribution_chart = px.bar(
                top_contributors, x="Ticker", y="Weighted Contribution", color="Factor",
                title="Composite score decomposition · top 15 ranked instruments",
                barmode="relative", template="plotly_dark",
            )
            contribution_chart.update_layout(height=430)
            st.plotly_chart(contribution_chart, use_container_width=True)
    st.subheader("Fundamental and risk diagnostics")
    detail_cols = ["Ticker", "1M Momentum %", "3M Momentum %", "6M Momentum %", "12M Momentum %",
                   "Annualized Volatility %", "Maximum Drawdown %", "RSI 14", "P/E", "P/B",
                   "Earnings Yield %", "ROE %", "Profit Margin %", "Dividend Yield %", "Avg Volume 20D"]
    st.dataframe(view[[c for c in detail_cols if c in view.columns]], use_container_width=True, hide_index=True)
    if not view.empty:
        fig = px.bar(view.head(25).sort_values("Composite Factor Score"),
                     x="Composite Factor Score", y="Ticker", color="Composite Factor Score",
                     orientation="h", title="Top 25 composite factor scores", template="plotly_dark")
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("EXPORT FACTOR RANKING CSV", view.to_csv(index=False).encode("utf-8"),
                       "ulil_global_factor_screener.csv", "text/csv")
    if not failures.empty:
        with st.expander(f"Unavailable instruments ({len(failures)})"):
            st.dataframe(failures, use_container_width=True, hide_index=True)
    st.warning("Composite scores are weighted averages of available cross-sectional percentile ranks, with the selected minimum factor coverage. Sector-relative scores compare only within provider-reported sectors and are unavailable when a sector has fewer than two valid observations. Scores are not forecasts, alpha models or investment recommendations. P/E is inverted through earnings yield; negative or missing P/E is excluded. Provider financials can be stale, missing or inconsistent across markets. The 12M factor requires sufficient history.")
