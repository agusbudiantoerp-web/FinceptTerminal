from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


REQUIRED_HOLDING_COLUMNS = {"Ticker", "Asset Class", "Market Value"}
REQUIRED_SHOCK_COLUMNS = {"Asset Class", "Shock %"}


def normalize_holdings(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Holdings must be supplied as a DataFrame.")
    if frame.columns.has_duplicates:
        raise ValueError("Holding input columns must be unique.")
    missing = REQUIRED_HOLDING_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError("Missing holding columns: " + ", ".join(sorted(missing)))
    out = frame[["Ticker", "Asset Class", "Market Value"]].copy()
    if out[["Ticker", "Asset Class"]].isna().any().any():
        raise ValueError("Holdings must contain ticker and asset class values.")
    out["Ticker"] = out["Ticker"].astype(str).str.strip().str.upper()
    out["Asset Class"] = out["Asset Class"].astype(str).str.strip()
    if out["Market Value"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Market values cannot contain boolean values.")
    out["Market Value"] = pd.to_numeric(out["Market Value"], errors="coerce")
    if out.empty or out["Ticker"].eq("").any() or out["Asset Class"].eq("").any():
        raise ValueError("Holdings must contain ticker and asset class values.")
    if out["Market Value"].isna().any() or not np.isfinite(out["Market Value"]).all():
        raise ValueError("Market values must be finite numbers.")
    if (out["Market Value"] < 0).any():
        raise ValueError("Negative market values are not supported in this long-only stress model.")
    if out["Ticker"].duplicated().any():
        raise ValueError("Each ticker must appear once; aggregate duplicate holdings first.")
    with np.errstate(over="ignore", invalid="ignore"):
        total_value = float(out["Market Value"].sum())
    if not np.isfinite(total_value) or total_value <= 0:
        raise ValueError("Total portfolio market value must be positive and finite.")
    return out.reset_index(drop=True)


def normalize_shocks(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Shocks must be supplied as a DataFrame.")
    if frame.columns.has_duplicates:
        raise ValueError("Shock input columns must be unique.")
    missing = REQUIRED_SHOCK_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError("Missing shock columns: " + ", ".join(sorted(missing)))
    out = frame[["Asset Class", "Shock %"]].copy()
    if out["Asset Class"].isna().any():
        raise ValueError("Each shock needs an asset class and numeric percentage.")
    out["Asset Class"] = out["Asset Class"].astype(str).str.strip()
    if out["Shock %"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Shock percentages cannot contain boolean values.")
    out["Shock %"] = pd.to_numeric(out["Shock %"], errors="coerce")
    if out["Asset Class"].eq("").any() or out["Shock %"].isna().any():
        raise ValueError("Each shock needs an asset class and numeric percentage.")
    if not np.isfinite(out["Shock %"]).all():
        raise ValueError("Shock percentages must be finite.")
    if out["Asset Class"].duplicated().any():
        raise ValueError("Define only one shock per asset class.")
    if (out["Shock %"] < -100).any():
        raise ValueError("A linear price shock cannot be below -100%.")
    if (out["Shock %"] > 500).any():
        raise ValueError("Shock above +500% is outside the supported validation range.")
    return out.reset_index(drop=True)


def calculate_portfolio_stress(holdings: pd.DataFrame, shocks: pd.DataFrame) -> dict:
    h = normalize_holdings(holdings)
    s = normalize_shocks(shocks)
    classes = set(h["Asset Class"])
    missing = classes - set(s["Asset Class"])
    if missing:
        raise ValueError("No shock supplied for asset classes: " + ", ".join(sorted(missing)))
    merged = h.merge(s, on="Asset Class", how="left", validate="many_to_one")
    merged["Base Weight %"] = merged["Market Value"] / merged["Market Value"].sum() * 100
    merged["P&L Impact"] = merged["Market Value"] * merged["Shock %"] / 100
    merged["Stressed Value"] = merged["Market Value"] + merged["P&L Impact"]
    merged["Contribution to Portfolio P&L %"] = merged["P&L Impact"] / merged["Market Value"].sum() * 100
    with np.errstate(over="ignore", invalid="ignore"):
        total = float(merged["Market Value"].sum())
        pnl = float(merged["P&L Impact"].sum())
        stressed_total = float(merged["Stressed Value"].sum())
        gross_losses = float((-merged["P&L Impact"].clip(upper=0)).sum())
        gross_gains = float(merged["P&L Impact"].clip(lower=0).sum())
    derived = merged[["Base Weight %", "P&L Impact", "Stressed Value", "Contribution to Portfolio P&L %"]].to_numpy(dtype=float)
    if not np.isfinite([total, pnl, stressed_total, gross_losses, gross_gains]).all() or not np.isfinite(derived).all():
        raise ValueError("Stress calculation produced non-finite or overflowed portfolio values.")
    if stressed_total <= 0:
        raise ValueError("Stressed portfolio value must remain positive.")
    merged["Post-Stress Weight %"] = merged["Stressed Value"] / stressed_total * 100
    merged["Allocation Drift pp"] = merged["Post-Stress Weight %"] - merged["Base Weight %"]
    merged["Share of Gross Losses %"] = np.where(
        gross_losses > 0, (-merged["P&L Impact"].clip(upper=0)) / gross_losses * 100, 0.0
    )
    merged["Share of Gross Gains %"] = np.where(
        gross_gains > 0, merged["P&L Impact"].clip(lower=0) / gross_gains * 100, 0.0
    )
    by_class = (merged.groupby("Asset Class", as_index=False)
                .agg(**{"Base Value":("Market Value","sum"),
                        "P&L Impact":("P&L Impact","sum"),
                        "Stressed Value":("Stressed Value","sum")}))
    by_class["Base Weight %"] = by_class["Base Value"] / total * 100
    by_class["Post-Stress Weight %"] = by_class["Stressed Value"] / stressed_total * 100
    by_class["Allocation Drift pp"] = by_class["Post-Stress Weight %"] - by_class["Base Weight %"]
    by_class["Contribution to Portfolio P&L %"] = by_class["P&L Impact"] / total * 100
    by_class["Class Return %"] = np.where(by_class["Base Value"] > 0,
                                            by_class["P&L Impact"] / by_class["Base Value"] * 100, 0.0)
    return {
        "positions": merged,
        "by_asset_class": by_class.sort_values("P&L Impact").reset_index(drop=True),
        "base_value": total,
        "stressed_value": stressed_total,
        "pnl": pnl,
        "return_pct": pnl / total * 100,
        "loss_pct": max(0.0, -pnl / total * 100),
        "gross_losses": gross_losses,
        "gross_gains": gross_gains,
        "loss_concentration_pct": float(merged["Share of Gross Losses %"].max()) if gross_losses > 0 else 0.0,
    }



def calculate_historical_crisis_replay(holdings: pd.DataFrame, asset_returns: pd.DataFrame) -> dict:
    """Replay supplied historical daily asset returns against current static portfolio weights."""
    base = normalize_holdings(holdings)
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("Historical asset returns must be a non-empty DataFrame.")
    frame = asset_returns.copy()
    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        if frame["Date"].isna().any() or frame["Date"].duplicated().any():
            raise ValueError("Historical replay dates must be valid and unique.")
        frame = frame.set_index("Date")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Historical replay requires a Date column or DatetimeIndex.")
    if frame.index.has_duplicates:
        raise ValueError("Historical replay dates must be unique.")
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    if frame.columns.has_duplicates:
        raise ValueError("Historical return ticker columns must be unique.")
    tickers = base["Ticker"].tolist()
    missing = set(tickers) - set(frame.columns)
    if missing:
        raise ValueError("Missing historical returns for: " + ", ".join(sorted(missing)))
    aligned = frame[tickers].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(aligned) < 2:
        raise ValueError("At least two complete historical return observations are required.")
    if (aligned <= -1).any().any():
        raise ValueError("Historical returns must be greater than -100%.")
    weights = base.set_index("Ticker").loc[tickers, "Market Value"]
    weights = weights / weights.sum()
    portfolio_returns = aligned.dot(weights)
    wealth = (1.0 + portfolio_returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    worst_date = portfolio_returns.idxmin()
    result = pd.DataFrame({
        "Portfolio Return %": portfolio_returns * 100.0,
        "Growth of 1": wealth,
        "Drawdown %": drawdown * 100.0,
    })
    return {
        "daily": result,
        "observations": int(len(result)),
        "total_return_pct": float((wealth.iloc[-1] - 1.0) * 100.0),
        "annualized_volatility_pct": float(portfolio_returns.std(ddof=1) * np.sqrt(252.0) * 100.0),
        "max_drawdown_pct": float(drawdown.min() * 100.0),
        "worst_day_pct": float(portfolio_returns.loc[worst_date] * 100.0),
        "worst_day_date": worst_date,
        "best_day_pct": float(portfolio_returns.max() * 100.0),
    }


def calculate_cross_asset_risk(holdings: pd.DataFrame, asset_returns: pd.DataFrame,
                               annualization: int = 252) -> dict:
    """Historical correlation, covariance and Euler volatility attribution for a weighted portfolio."""
    base = normalize_holdings(holdings)
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("Cross-asset returns must be a non-empty DataFrame.")
    if not isinstance(annualization, int) or annualization < 1:
        raise ValueError("Annualization must be a positive integer.")
    frame = asset_returns.copy()
    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        if frame["Date"].isna().any() or frame["Date"].duplicated().any():
            raise ValueError("Return dates must be valid and unique.")
        frame = frame.set_index("Date")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ValueError("Cross-asset returns require a unique Date column or DatetimeIndex.")
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    if frame.columns.has_duplicates:
        raise ValueError("Return ticker columns must be unique.")
    tickers = base["Ticker"].tolist()
    missing = set(tickers) - set(frame.columns)
    if missing:
        raise ValueError("Missing cross-asset returns for: " + ", ".join(sorted(missing)))
    aligned = frame[tickers].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(aligned) < 30:
        raise ValueError("At least 30 complete aligned daily observations are required.")
    if (aligned <= -1).any().any():
        raise ValueError("Returns must be greater than -100%.")
    weights = base.set_index("Ticker").loc[tickers, "Market Value"]
    weights = weights / weights.sum()
    covariance = aligned.cov().to_numpy(dtype=float) * annualization
    correlation = aligned.corr()
    w = weights.to_numpy(dtype=float)
    portfolio_variance = float(w @ covariance @ w)
    if not np.isfinite(portfolio_variance) or portfolio_variance <= 0:
        raise ValueError("Portfolio variance must be positive; check constant or invalid return series.")
    portfolio_vol = float(np.sqrt(portfolio_variance))
    covariance_weights = covariance @ w
    component_vol = w * covariance_weights / portfolio_vol
    component_pct = component_vol / portfolio_vol * 100.0
    asset_vol = aligned.std(ddof=1) * np.sqrt(annualization)
    risk = pd.DataFrame({
        "Ticker": tickers,
        "Portfolio Weight %": w * 100.0,
        "Annualized Asset Volatility %": asset_vol.to_numpy() * 100.0,
        "Component Volatility Contribution %": component_vol * 100.0,
        "Risk Contribution %": component_pct,
        "Marginal Risk (per 1.0 weight)": covariance_weights / portfolio_vol,
    }).sort_values("Risk Contribution %", ascending=False).reset_index(drop=True)
    upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool)).stack()
    highest_pair = None
    if not upper.empty:
        pair = upper.abs().idxmax()
        highest_pair = {"Ticker A": str(pair[0]), "Ticker B": str(pair[1]),
                        "Correlation": float(correlation.loc[pair[0], pair[1]])}
    diversification_ratio = float(np.dot(w, asset_vol.to_numpy()) / portfolio_vol)
    return {
        "correlation": correlation,
        "covariance_annualized": pd.DataFrame(covariance, index=tickers, columns=tickers),
        "risk_contributions": risk,
        "portfolio_volatility_pct": portfolio_vol * 100.0,
        "diversification_ratio": diversification_ratio,
        "highest_correlation_pair": highest_pair,
        "observations": int(len(aligned)),
    }



def calculate_fx_translation_stress(positions: pd.DataFrame) -> dict:
    """Translate local asset shocks and FX moves into base-currency portfolio P&L."""
    required = {"Ticker", "Currency", "Market Value", "Local Price Shock %", "FX Shock %"}
    if not isinstance(positions, pd.DataFrame) or not required.issubset(positions.columns):
        raise ValueError("FX stress requires Ticker, Currency, Market Value, Local Price Shock % and FX Shock %.")
    x = positions[list(required)].copy()
    x["Ticker"] = x["Ticker"].astype(str).str.strip().str.upper()
    x["Currency"] = x["Currency"].astype(str).str.strip().str.upper()
    for col in ["Market Value", "Local Price Shock %", "FX Shock %"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    values = x[["Market Value", "Local Price Shock %", "FX Shock %"]].to_numpy(dtype=float)
    if x.empty or x["Ticker"].eq("").any() or x["Currency"].eq("").any() or not np.isfinite(values).all():
        raise ValueError("FX stress inputs must be finite and identifiers non-empty.")
    if x["Ticker"].duplicated().any() or (x["Market Value"] < 0).any() or x["Market Value"].sum() <= 0:
        raise ValueError("FX stress requires unique tickers, non-negative values and positive total value.")
    if (x[["Local Price Shock %", "FX Shock %"]] < -100).any().any():
        raise ValueError("Local and FX shocks cannot be below -100%.")
    if (x[["Local Price Shock %", "FX Shock %"]] > 500).any().any():
        raise ValueError("Local and FX shocks cannot exceed +500%.")
    x["Local Price P&L"] = x["Market Value"] * x["Local Price Shock %"] / 100
    x["FX Translation P&L"] = x["Market Value"] * (1 + x["Local Price Shock %"] / 100) * x["FX Shock %"] / 100
    x["Combined Stressed Value"] = x["Market Value"] * (1 + x["Local Price Shock %"] / 100) * (1 + x["FX Shock %"] / 100)
    x["Total P&L"] = x["Combined Stressed Value"] - x["Market Value"]
    total = float(x["Market Value"].sum())
    pnl = float(x["Total P&L"].sum())
    return {"positions": x, "base_value": total, "stressed_value": float(x["Combined Stressed Value"].sum()),
            "pnl": pnl, "return_pct": pnl / total * 100,
            "local_price_pnl": float(x["Local Price P&L"].sum()),
            "fx_translation_pnl": float(x["FX Translation P&L"].sum())}


def calculate_liquidity_adjusted_stress(holdings: pd.DataFrame, stress_positions: pd.DataFrame,
                                         liquidity: pd.DataFrame, participation: float = 0.10,
                                         adv_haircut: float = 0.30, spread_multiplier: float = 2.0,
                                         impact_coefficient_bps: float = 25.0) -> dict:
    """Deduct estimated spread and square-root impact costs from stressed market values."""
    h = normalize_holdings(holdings)
    required = {"Ticker", "ADV Market Value", "Spread bps"}
    if not isinstance(liquidity, pd.DataFrame) or not required.issubset(liquidity.columns):
        raise ValueError("Liquidity data requires Ticker, ADV Market Value and Spread bps.")
    if not 0 < participation <= 0.50 or not 0 <= adv_haircut < 1 or spread_multiplier < 1 or impact_coefficient_bps < 0:
        raise ValueError("Invalid participation, ADV haircut, spread multiplier or impact coefficient.")
    if not np.isfinite([participation, adv_haircut, spread_multiplier, impact_coefficient_bps]).all():
        raise ValueError("Liquidity assumptions must be finite.")
    l = liquidity[list(required)].copy()
    l["Ticker"] = l["Ticker"].astype(str).str.strip().str.upper()
    l["ADV Market Value"] = pd.to_numeric(l["ADV Market Value"], errors="coerce")
    l["Spread bps"] = pd.to_numeric(l["Spread bps"], errors="coerce")
    if l.empty or l["Ticker"].eq("").any() or l["Ticker"].duplicated().any():
        raise ValueError("Liquidity tickers must be non-empty and unique.")
    vals = l[["ADV Market Value", "Spread bps"]].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (l["ADV Market Value"] <= 0).any() or (l["Spread bps"] < 0).any():
        raise ValueError("ADV must be positive and spread must be finite and non-negative.")
    if set(h["Ticker"]) - set(l["Ticker"]):
        raise ValueError("Missing liquidity inputs for: " + ", ".join(sorted(set(h["Ticker"]) - set(l["Ticker"]))))
    x = stress_positions.copy()
    if "Ticker" not in x or "Stressed Value" not in x:
        raise ValueError("Stress positions must contain Ticker and Stressed Value.")
    x["Ticker"] = x["Ticker"].astype(str).str.strip().str.upper()
    x = x.merge(l, on="Ticker", how="left", validate="one_to_one")
    if x[["Stressed Value", "ADV Market Value", "Spread bps"]].isna().any().any():
        raise ValueError("Stress positions and liquidity inputs could not be aligned.")
    x["Stressed ADV"] = x["ADV Market Value"] * (1 - adv_haircut)
    x["Days to Liquidate"] = x["Stressed Value"].clip(lower=0) / (x["Stressed ADV"] * participation)
    x["Spread Cost bps"] = x["Spread bps"] * spread_multiplier / 2
    x["Impact Cost bps"] = impact_coefficient_bps * np.sqrt(x["Stressed Value"].clip(lower=0) / x["Stressed ADV"])
    x["Estimated Cost bps"] = x["Spread Cost bps"] + x["Impact Cost bps"]
    x["Estimated Liquidation Cost"] = x["Stressed Value"].clip(lower=0) * x["Estimated Cost bps"] / 10000
    x["Liquidity-Adjusted Value"] = x["Stressed Value"] - x["Estimated Liquidation Cost"]
    return {"positions": x, "gross_stressed_value": float(x["Stressed Value"].sum()),
            "estimated_liquidation_cost": float(x["Estimated Liquidation Cost"].sum()),
            "liquidity_adjusted_value": float(x["Liquidity-Adjusted Value"].sum()),
            "max_days_to_liquidate": float(x["Days to Liquidate"].max()),
            "weighted_cost_bps": float(x["Estimated Liquidation Cost"].sum() / x["Stressed Value"].clip(lower=0).sum() * 10000) if x["Stressed Value"].clip(lower=0).sum() > 0 else 0.0}


def multi_asset_stress_page():
    st.title("MULTI-ASSET STRESS TESTING")
    st.caption("Transparent linear shock analysis by asset class. Enter your own holdings and scenario assumptions; no market shock is fabricated.")
    sample_holdings = pd.DataFrame([
        {"Ticker": "BBCA.JK", "Asset Class": "IDX Equity", "Market Value": 40000000.0},
        {"Ticker": "SPY", "Asset Class": "Global Equity", "Market Value": 30000000.0},
        {"Ticker": "TLT", "Asset Class": "Government Bonds", "Market Value": 20000000.0},
        {"Ticker": "GLD", "Asset Class": "Gold", "Market Value": 10000000.0},
    ])
    sample_shocks = pd.DataFrame([
        {"Asset Class": "IDX Equity", "Shock %": -20.0},
        {"Asset Class": "Global Equity", "Shock %": -15.0},
        {"Asset Class": "Government Bonds", "Shock %": -5.0},
        {"Asset Class": "Gold", "Shock %": 8.0},
    ])
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Portfolio holdings")
        uploaded = st.file_uploader("Upload holdings CSV", type=["csv"], key="stress_holdings_csv")
        holdings_raw = pd.read_csv(uploaded) if uploaded is not None else sample_holdings
        holdings_edit = st.data_editor(holdings_raw, num_rows="dynamic", use_container_width=True, key="stress_holdings_editor")
        st.download_button("DOWNLOAD HOLDINGS TEMPLATE", sample_holdings.to_csv(index=False).encode(), "ulil_stress_holdings_template.csv", "text/csv")
    with right:
        st.subheader("Scenario shock matrix")
        shocks_edit = st.data_editor(sample_shocks, num_rows="dynamic", use_container_width=True, key="stress_shock_editor")
        st.download_button("DOWNLOAD SHOCK TEMPLATE", sample_shocks.to_csv(index=False).encode(), "ulil_stress_shock_template.csv", "text/csv")
        st.caption("Shock % is applied directly to each asset class market value. Negative = loss; positive = gain.")
    if st.button("RUN PORTFOLIO STRESS TEST", type="primary", use_container_width=True):
        try:
            result = calculate_portfolio_stress(holdings_edit, shocks_edit)
            st.session_state["ulil_stress_result"] = result
            st.session_state["ulil_stress_error"] = None
        except (ValueError, TypeError) as exc:
            st.session_state["ulil_stress_error"] = str(exc)
            st.session_state.pop("ulil_stress_result", None)
    if st.session_state.get("ulil_stress_error"):
        st.error(st.session_state["ulil_stress_error"])
    result = st.session_state.get("ulil_stress_result")
    if result:
        a, b, c, d = st.columns(4)
        a.metric("BASE PORTFOLIO", f'{result["base_value"]:,.0f}')
        b.metric("STRESSED VALUE", f'{result["stressed_value"]:,.0f}')
        c.metric("SCENARIO P&L", f'{result["pnl"]:+,.0f}', f'{result["return_pct"]:+.2f}%')
        d.metric("DOWNSIDE LOSS", f'{result["loss_pct"]:.2f}%')
        positions = result["positions"]
        e, f, g = st.columns(3)
        e.metric("GROSS LOSSES", f'{result["gross_losses"]:,.0f}')
        f.metric("GROSS GAINS", f'{result["gross_gains"]:,.0f}')
        g.metric("TOP POSITION LOSS SHARE", f'{result["loss_concentration_pct"]:.1f}%')
        st.subheader("Asset-class risk & allocation migration")
        st.caption("Post-stress weights show how the portfolio mix changes after applying the scenario; allocation drift is measured in percentage points.")
        st.dataframe(result["by_asset_class"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT ASSET-CLASS SUMMARY", result["by_asset_class"].to_csv(index=False).encode(), "ulil_stress_asset_class_summary.csv", "text/csv")
        st.subheader("Position-level impact")
        st.dataframe(positions, use_container_width=True, hide_index=True)
        fig = px.bar(positions, x="Ticker", y="P&L Impact", color="Asset Class", title="Scenario P&L contribution by position")
        fig.update_layout(template="plotly_dark", paper_bgcolor="#080d13", plot_bgcolor="#080d13")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("EXPORT STRESS RESULTS CSV", positions.to_csv(index=False).encode(), "ulil_portfolio_stress_results.csv", "text/csv")

    st.divider()
    st.subheader("MULTI-SCENARIO PORTFOLIO COMPARISON")
    st.caption("Compare several named stress paths against the same holdings. Every scenario must specify a shock for each asset class.")
    scenario_template = pd.DataFrame([
        {"Scenario":"Risk-off", "Asset Class":"IDX Equity", "Shock %":-30.0},
        {"Scenario":"Risk-off", "Asset Class":"Global Equity", "Shock %":-25.0},
        {"Scenario":"Risk-off", "Asset Class":"Government Bonds", "Shock %":-4.0},
        {"Scenario":"Risk-off", "Asset Class":"Gold", "Shock %":5.0},
        {"Scenario":"Inflation shock", "Asset Class":"IDX Equity", "Shock %":-12.0},
        {"Scenario":"Inflation shock", "Asset Class":"Global Equity", "Shock %":-15.0},
        {"Scenario":"Inflation shock", "Asset Class":"Government Bonds", "Shock %":-18.0},
        {"Scenario":"Inflation shock", "Asset Class":"Gold", "Shock %":12.0},
    ])
    scenario_edit = st.data_editor(scenario_template, num_rows="dynamic", use_container_width=True, key="stress_scenario_matrix")
    if st.button("COMPARE ALL SCENARIOS", type="primary", key="stress_compare_scenarios"):
        try:
            comparison = compare_portfolio_scenarios(holdings_edit, scenario_edit)
            st.session_state["ulil_stress_scenario_comparison"] = comparison
            st.session_state.pop("ulil_stress_scenario_error", None)
        except (ValueError, TypeError) as exc:
            st.session_state["ulil_stress_scenario_error"] = str(exc)
            st.session_state.pop("ulil_stress_scenario_comparison", None)
    if st.session_state.get("ulil_stress_scenario_error"):
        st.error(st.session_state["ulil_stress_scenario_error"])
    comparison = st.session_state.get("ulil_stress_scenario_comparison")
    if comparison:
        worst = comparison["summary"].iloc[0]
        x1, x2, x3 = st.columns(3)
        x1.metric("SCENARIOS COMPARED", comparison["scenario_count"])
        x2.metric("WORST SCENARIO", comparison["worst_scenario"])
        x3.metric("WORST PORTFOLIO RETURN", f'{worst["Portfolio Return %"]:+.2f}%')
        st.dataframe(comparison["summary"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT SCENARIO COMPARISON", comparison["summary"].to_csv(index=False).encode(), "ulil_stress_scenario_comparison.csv", "text/csv")
        chosen = st.selectbox("Scenario detail", list(comparison["details"]), key="stress_scenario_detail")
        st.dataframe(comparison["details"][chosen]["by_asset_class"], use_container_width=True, hide_index=True)


    st.divider()
    st.subheader("HISTORICAL CRISIS REPLAY")
    st.caption("Replay actual historical daily asset returns against current portfolio weights. Upload decimal returns (0.01 = +1%) with Date and one column per holding ticker.")
    replay_file = st.file_uploader("Historical returns CSV", type=["csv"], key="ulil_crisis_replay_csv")
    if replay_file is not None and st.button("RUN HISTORICAL CRISIS REPLAY", type="primary", key="ulil_run_crisis_replay"):
        try:
            return_frame = pd.read_csv(replay_file)
            replay = calculate_historical_crisis_replay(holdings_edit, return_frame)
            cross_asset = calculate_cross_asset_risk(holdings_edit, return_frame)
            st.session_state["ulil_crisis_replay_result"] = replay
            st.session_state["ulil_cross_asset_risk_result"] = cross_asset
            st.session_state.pop("ulil_crisis_replay_error", None)
        except (ValueError, TypeError) as exc:
            st.session_state["ulil_crisis_replay_error"] = str(exc)
            st.session_state.pop("ulil_crisis_replay_result", None)
            st.session_state.pop("ulil_cross_asset_risk_result", None)
    if st.session_state.get("ulil_crisis_replay_error"):
        st.error(st.session_state["ulil_crisis_replay_error"])
    replay = st.session_state.get("ulil_crisis_replay_result")
    if replay:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("REPLAY TOTAL RETURN", f'{replay["total_return_pct"]:+.2f}%')
        q2.metric("MAX DRAWDOWN", f'{replay["max_drawdown_pct"]:.2f}%')
        q3.metric("WORST DAY", f'{replay["worst_day_pct"]:.2f}%', str(replay["worst_day_date"].date()))
        q4.metric("ANNUALIZED VOL.", f'{replay["annualized_volatility_pct"]:.2f}%')
        st.line_chart(replay["daily"][["Growth of 1"]])
        st.area_chart(replay["daily"][["Drawdown %"]])
        st.dataframe(replay["daily"], use_container_width=True)
        st.download_button("EXPORT CRISIS REPLAY", replay["daily"].to_csv(index=True).encode(), "ulil_historical_crisis_replay.csv", "text/csv")
        cross = st.session_state.get("ulil_cross_asset_risk_result")
        if cross:
            st.divider()
            st.subheader("CROSS-ASSET CORRELATION & RISK CONTAGION")
            z1, z2, z3 = st.columns(3)
            z1.metric("PORTFOLIO VOLATILITY", f'{cross["portfolio_volatility_pct"]:.2f}%')
            z2.metric("DIVERSIFICATION RATIO", f'{cross["diversification_ratio"]:.2f}x')
            z3.metric("ALIGNED OBSERVATIONS", cross["observations"])
            if cross["highest_correlation_pair"]:
                pair = cross["highest_correlation_pair"]
                st.caption(f'Highest absolute pair correlation: {pair["Ticker A"]} / {pair["Ticker B"]} = {pair["Correlation"]:+.3f}')
            st.subheader("Historical correlation matrix")
            st.dataframe(cross["correlation"].style.format("{:.3f}"), use_container_width=True)
            st.subheader("Euler volatility contribution")
            st.dataframe(cross["risk_contributions"], use_container_width=True, hide_index=True)
            st.download_button("EXPORT CROSS-ASSET RISK", cross["risk_contributions"].to_csv(index=False).encode(), "ulil_cross_asset_risk_contributions.csv", "text/csv")


    st.divider()
    st.subheader("FX TRANSLATION & LOCAL-MARKET STRESS")
    st.caption("FX Shock % is the change in base-currency value of one unit of foreign currency. A positive shock strengthens that foreign currency against the portfolio base currency.")
    fx_template = pd.DataFrame([
        {"Ticker":"BBCA.JK","Currency":"IDR","Market Value":40000000.0,"Local Price Shock %":-15.0,"FX Shock %":0.0},
        {"Ticker":"SPY","Currency":"USD","Market Value":30000000.0,"Local Price Shock %":-20.0,"FX Shock %":8.0},
    ])
    fx_upload = st.file_uploader("Upload FX stress positions CSV", type=["csv"], key="ulil_fx_stress_upload")
    fx_frame = pd.read_csv(fx_upload) if fx_upload is not None else fx_template
    fx_edit = st.data_editor(fx_frame, num_rows="dynamic", use_container_width=True, key="ulil_fx_stress_editor")
    if st.button("RUN FX TRANSLATION STRESS", key="ulil_run_fx_stress"):
        try:
            fx_result = calculate_fx_translation_stress(fx_edit)
            st.session_state["ulil_fx_stress_result"] = fx_result
            st.session_state.pop("ulil_fx_stress_error", None)
        except (ValueError, TypeError) as exc:
            st.session_state["ulil_fx_stress_error"] = str(exc)
            st.session_state.pop("ulil_fx_stress_result", None)
    if st.session_state.get("ulil_fx_stress_error"):
        st.error(st.session_state["ulil_fx_stress_error"])
    fx_result = st.session_state.get("ulil_fx_stress_result")
    if fx_result:
        fx1, fx2, fx3 = st.columns(3)
        fx1.metric("FX STRESSED VALUE", f'{fx_result["stressed_value"]:,.0f}')
        fx2.metric("TOTAL FX-ADJUSTED P&L", f'{fx_result["pnl"]:+,.0f}', f'{fx_result["return_pct"]:+.2f}%')
        fx3.metric("FX TRANSLATION P&L", f'{fx_result["fx_translation_pnl"]:+,.0f}')
        st.dataframe(fx_result["positions"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT FX STRESS", fx_result["positions"].to_csv(index=False).encode(), "ulil_fx_translation_stress.csv", "text/csv")

    st.divider()
    st.subheader("LIQUIDITY-ADJUSTED STRESS & LIQUIDATION CAPACITY")
    st.caption("Apply stressed ADV, wider spreads and square-root market impact to a prior asset-class stress result. Upload ADV market value and quoted spread in matching currency units.")
    liquidity_template = holdings_edit[["Ticker","Market Value"]].copy().rename(columns={"Market Value":"ADV Market Value"})
    liquidity_template["ADV Market Value"] = liquidity_template["ADV Market Value"] * 0.10
    liquidity_template["Spread bps"] = 20.0
    l1, l2, l3, l4 = st.columns(4)
    participation = l1.number_input("Daily ADV participation", min_value=0.01, max_value=0.50, value=0.10, step=0.01, key="ulil_liq_participation")
    adv_haircut = l2.number_input("Stressed ADV haircut %", min_value=0.0, max_value=95.0, value=30.0, step=5.0, key="ulil_liq_adv_haircut") / 100
    spread_multiplier = l3.number_input("Spread widening", min_value=1.0, max_value=10.0, value=2.0, step=0.5, key="ulil_liq_spread_multiplier")
    impact_coefficient = l4.number_input("Impact coefficient (bps)", min_value=0.0, max_value=200.0, value=25.0, step=5.0, key="ulil_liq_impact")
    liq_upload = st.file_uploader("Upload liquidity inputs CSV", type=["csv"], key="ulil_liquidity_upload")
    liq_frame = pd.read_csv(liq_upload) if liq_upload is not None else liquidity_template
    liq_edit = st.data_editor(liq_frame, num_rows="dynamic", use_container_width=True, key="ulil_liquidity_editor")
    stress_for_liquidity = st.session_state.get("ulil_stress_result")
    if stress_for_liquidity and st.button("RUN LIQUIDITY-ADJUSTED STRESS", key="ulil_run_liquidity_stress"):
        try:
            liq_result = calculate_liquidity_adjusted_stress(holdings_edit, stress_for_liquidity["positions"], liq_edit, participation, adv_haircut, spread_multiplier, impact_coefficient)
            st.session_state["ulil_liquidity_stress_result"] = liq_result
            st.session_state.pop("ulil_liquidity_stress_error", None)
        except (ValueError, TypeError) as exc:
            st.session_state["ulil_liquidity_stress_error"] = str(exc)
            st.session_state.pop("ulil_liquidity_stress_result", None)
    if st.session_state.get("ulil_liquidity_stress_error"):
        st.error(st.session_state["ulil_liquidity_stress_error"])
    liq_result = st.session_state.get("ulil_liquidity_stress_result")
    if liq_result:
        lq1, lq2, lq3 = st.columns(3)
        lq1.metric("LIQUIDITY-ADJUSTED VALUE", f'{liq_result["liquidity_adjusted_value"]:,.0f}')
        lq2.metric("EST. LIQUIDATION COST", f'{liq_result["estimated_liquidation_cost"]:,.0f}')
        lq3.metric("MAX LIQUIDATION DAYS", f'{liq_result["max_days_to_liquidate"]:.1f}')
        st.caption(f'Weighted estimated liquidation cost: {liq_result["weighted_cost_bps"]:.1f} bps')
        st.dataframe(liq_result["positions"], use_container_width=True, hide_index=True)
        st.download_button("EXPORT LIQUIDITY STRESS", liq_result["positions"].to_csv(index=False).encode(), "ulil_liquidity_adjusted_stress.csv", "text/csv")

    st.warning("Model limits: FX and liquidity outputs depend on user-supplied shocks, ADV and spreads; linear price shocks and square-root impact are simplified estimates. Correlation is historical, not a causal contagion estimate. No option convexity/Greeks, funding, taxes, leverage, short positions, dynamic rebalancing, live order-book depth or executable liquidation quotes. Illustrative default holdings are examples only; replace them with actual portfolio values.")


def compare_portfolio_scenarios(holdings: pd.DataFrame, scenarios: pd.DataFrame) -> dict:
    """Run a set of named asset-class shock scenarios against the same holdings."""
    required = {"Scenario", "Asset Class", "Shock %"}
    if not isinstance(scenarios, pd.DataFrame) or not required.issubset(scenarios.columns):
        raise ValueError("scenarios must contain Scenario, Asset Class and Shock %")
    frame = scenarios[list(required)].copy()
    frame["Scenario"] = frame["Scenario"].astype(str).str.strip()
    if frame.empty or frame["Scenario"].eq("").any():
        raise ValueError("At least one named scenario is required.")
    if frame.duplicated(["Scenario", "Asset Class"]).any():
        raise ValueError("Each scenario may define only one shock per asset class.")
    base = normalize_holdings(holdings)
    required_classes = set(base["Asset Class"])
    detail = {}
    rows = []
    for name, group in frame.groupby("Scenario", sort=False):
        shock_frame = group[["Asset Class", "Shock %"]].copy()
        missing = required_classes - set(shock_frame["Asset Class"].astype(str))
        if missing:
            raise ValueError(f"Scenario '{name}' is missing shocks for: " + ", ".join(sorted(missing)))
        result = calculate_portfolio_stress(base, shock_frame)
        detail[name] = result
        rows.append({
            "Scenario": name,
            "Portfolio P&L": result["pnl"],
            "Portfolio Return %": result["return_pct"],
            "Stressed Value": result["stressed_value"],
            "Downside Loss %": result["loss_pct"],
            "Worst Asset Class": result["by_asset_class"].iloc[0]["Asset Class"],
        })
    summary = pd.DataFrame(rows).sort_values("Portfolio Return %").reset_index(drop=True)
    return {
        "summary": summary,
        "details": detail,
        "worst_scenario": str(summary.iloc[0]["Scenario"]),
        "scenario_count": len(summary),
    }
