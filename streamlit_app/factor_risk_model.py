from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st



def _newey_west_covariance(design: np.ndarray, residuals: np.ndarray, max_lags: int) -> np.ndarray:
    """Newey-West HAC covariance for OLS coefficients with Bartlett weights."""
    n, k = design.shape
    if not isinstance(max_lags, (int, np.integer)) or isinstance(max_lags, (bool, np.bool_)) or max_lags < 0 or max_lags >= n:
        raise ValueError("HAC lags must be an integer from 0 to observations minus one.")
    scores = design * residuals[:, None]
    if not np.isfinite(scores).all():
        raise ValueError("HAC score matrix contains non-finite values.")
    meat = scores.T @ scores
    for lag in range(1, max_lags + 1):
        weight = 1.0 - lag / (max_lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
        if not np.isfinite(meat).all():
            raise ValueError("Newey-West HAC covariance aggregation overflowed.")
    try:
        bread = np.linalg.pinv(design.T @ design)
        covariance = bread @ meat @ bread
    except np.linalg.LinAlgError as exc:
        raise ValueError("Newey-West HAC covariance calculation did not converge.") from exc
    covariance *= n / max(n - k, 1)
    covariance = covariance / 2.0 + covariance.T / 2.0
    if not np.isfinite(covariance).all():
        raise ValueError("Newey-West HAC covariance is non-finite.")
    return covariance


def calculate_factor_decomposition(asset_returns: pd.DataFrame, factor_returns: pd.DataFrame, hac_lags: int | None = None) -> dict:
    """OLS factor model with covariance-based systematic/idiosyncratic risk attribution."""
    if not isinstance(asset_returns, pd.DataFrame) or not isinstance(factor_returns, pd.DataFrame):
        raise ValueError("Asset and factor returns must be DataFrames.")
    if hac_lags is not None and (not isinstance(hac_lags, (int, np.integer)) or isinstance(hac_lags, (bool, np.bool_)) or hac_lags < 0):
        raise ValueError("HAC lags must be a non-negative integer or None.")
    if asset_returns.empty or factor_returns.empty or asset_returns.shape[1] < 1 or factor_returns.shape[1] < 1:
        raise ValueError("Select at least one asset and one factor.")
    for label, frame in (("Asset", asset_returns), ("Factor", factor_returns)):
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
            raise ValueError(f"{label} return index must be a valid DatetimeIndex without NaT.")
        if frame.apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
            raise ValueError(f"{label} returns cannot contain boolean values.")
        if any(not str(column).strip() for column in frame.columns):
            raise ValueError(f"{label} names cannot be blank.")
    raw_assets = asset_returns.apply(pd.to_numeric, errors="coerce")
    raw_factors = factor_returns.apply(pd.to_numeric, errors="coerce")
    if (np.isinf(raw_assets.to_numpy(dtype=float)).any()
            or np.isinf(raw_factors.to_numpy(dtype=float)).any()):
        raise ValueError("Aligned asset and factor returns must be finite.")
    assets = raw_assets.replace([np.inf, -np.inf], np.nan)
    factors = raw_factors.replace([np.inf, -np.inf], np.nan)
    if assets.columns.has_duplicates or factors.columns.has_duplicates:
        raise ValueError("Asset and factor names must be unique.")
    if assets.index.has_duplicates or factors.index.has_duplicates:
        raise ValueError("Asset and factor return dates must be unique.")
    overlap = set(assets.columns).intersection(set(factors.columns))
    if overlap:
        raise ValueError("Asset and factor columns must have distinct names: " + ", ".join(sorted(map(str, overlap))))
    common = assets.index.intersection(factors.index)
    if len(common) == 0:
        raise ValueError("Asset and factor datasets have no matching dates.")
    joined = pd.concat([assets.loc[common], factors.loc[common]], axis=1).dropna()
    if not np.isfinite(joined.to_numpy(dtype=float)).all():
        raise ValueError("Aligned asset and factor returns must be finite.")
    if not joined.index.is_monotonic_increasing:
        joined = joined.sort_index()
    if len(joined) < max(60, 5 * (factors.shape[1] + 1)):
        raise ValueError("Insufficient aligned observations; provide at least 60 and five per model parameter.")
    y_frame = joined.loc[:, assets.columns]
    x_frame = joined.loc[:, factors.columns]
    if (joined <= -1).any().any():
        raise ValueError("Returns must be greater than -100%.")
    x = x_frame.to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    with np.errstate(over="ignore", invalid="ignore"):
        factor_cov = np.cov(x, rowvar=False, ddof=1)
    if np.ndim(factor_cov) == 0:
        factor_cov = np.array([[float(factor_cov)]])
    if not np.isfinite(factor_cov).all():
        raise ValueError("Factor covariance contains non-finite values; check return scales.")
    scaled_design = design / np.maximum(np.linalg.norm(design, axis=0), 1e-300)
    if np.linalg.matrix_rank(scaled_design) < design.shape[1]:
        raise ValueError("Factor matrix is rank deficient; remove duplicate or collinear factors.")
    rows, betas, contributions = [], [], []
    annualizer = np.sqrt(252.0)
    for asset in y_frame.columns:
        y = y_frame[asset].to_numpy(dtype=float)
        coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        fitted = design @ coef
        residual = y - fitted
        degrees_freedom = len(y) - design.shape[1]
        residual_variance = float(np.sum(residual ** 2) / degrees_freedom)
        if not np.isfinite([*coef, residual_variance]).all():
            raise ValueError(f"Regression coefficients or residual variance overflowed for {asset}.")
        if hac_lags is None:
            covariance_beta = residual_variance * np.linalg.pinv(design.T @ design)
            if not np.isfinite(covariance_beta).all():
                raise ValueError(f"OLS coefficient covariance is non-finite for {asset}.")
        else:
            covariance_beta = _newey_west_covariance(design, residual, min(hac_lags, len(y) - 1))
        beta_standard_errors = np.sqrt(np.maximum(np.diag(covariance_beta)[1:], 0.0))
        factor_beta = coef[1:]
        beta_t_statistics = np.divide(factor_beta, beta_standard_errors,
                                      out=np.full_like(factor_beta, np.nan),
                                      where=beta_standard_errors > 0)
        with np.errstate(over="ignore", invalid="ignore"):
            total_var = float(np.var(y, ddof=1))
            systematic_var = float(np.var(fitted, ddof=1))
            residual_var = float(np.var(residual, ddof=1))
        if not np.isfinite([total_var, systematic_var, residual_var]).all():
            raise ValueError(f"Variance decomposition overflowed for {asset}.")
        factor_component = factor_beta * (factor_cov @ factor_beta)
        explained_variance = float(factor_beta @ factor_cov @ factor_beta)
        if not np.isfinite(factor_component).all():
            raise ValueError(f"Factor variance contributions overflowed for {asset}.")
        if not np.isfinite(explained_variance) or explained_variance < -1e-12:
            raise ValueError(f"Factor covariance produced invalid explained variance for {asset}.")
        # With an intercept, Var(X beta) equals beta' Cov(X) beta.
        if not np.isclose(systematic_var, max(explained_variance, 0.0), rtol=1e-6, atol=1e-12):
            raise RuntimeError(f"Factor variance attribution does not reconcile for {asset}.")
        r2 = 1.0 - float(np.sum(residual**2) / np.sum((y-y.mean())**2)) if total_var > 0 else np.nan
        rows.append({
            "Asset": asset, "Observations": len(y), "Alpha (daily %)": coef[0]*100,
            "R-squared %": r2*100, "Total Volatility %": np.sqrt(total_var)*annualizer*100,
            "Systematic Volatility %": np.sqrt(max(systematic_var,0))*annualizer*100,
            "Idiosyncratic Volatility %": np.sqrt(max(residual_var,0))*annualizer*100,
            "Systematic Variance Share %": systematic_var/total_var*100 if total_var>0 else np.nan,
            "Idiosyncratic Variance Share %": residual_var/total_var*100 if total_var>0 else np.nan,
        })
        for position, (name, beta, component) in enumerate(zip(x_frame.columns, factor_beta, factor_component)):
            beta_se = float(beta_standard_errors[position])
            betas.append({"Asset":asset,"Factor":name,"Beta":float(beta),
                          "Beta Std Error":beta_se,
                          "Beta t-stat":float(beta_t_statistics[position]),
                          "Approx. 95% CI Lower":float(beta - 1.96 * beta_se),
                          "Approx. 95% CI Upper":float(beta + 1.96 * beta_se),
                          "CI Method":"Normal approximation"})
            contributions.append({"Asset":asset,"Factor":name,
                                  "Systematic Variance Contribution %":float(component/systematic_var*100) if systematic_var>0 else np.nan})
    outputs = (pd.DataFrame(rows), pd.DataFrame(betas), pd.DataFrame(contributions))
    for output in outputs:
        numeric = output.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if np.isinf(numeric).any():
            raise ValueError("Factor risk output contains infinite derived metrics.")
    return {"summary":outputs[0],"betas":outputs[1],
            "factor_contributions":outputs[2],
            "aligned_returns":joined,"factor_covariance":factor_cov}



def build_factor_returns_from_warehouse(
    asset_symbols, factor_symbols, interval: str = "1d",
    start: str | None = None, end: str | None = None,
    path: str | None = None, min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strict synchronized asset/factor returns from shared warehouse OHLCV."""
    try:
        from .market_data_warehouse import read_bars
    except ImportError:
        from market_data_warehouse import read_bars
    def normalize_symbols(values, label):
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{label} symbols must be provided as a list.")
        result = list(dict.fromkeys(str(x).strip().upper() for x in values if str(x).strip()))
        if not result:
            raise ValueError(f"Select at least one {label.lower()} instrument.")
        if len(result) > 40:
            raise ValueError(f"Select no more than 40 {label.lower()} instruments.")
        return result
    assets = normalize_symbols(asset_symbols, "Asset")
    factors = normalize_symbols(factor_symbols, "Factor")
    overlap = sorted(set(assets).intersection(factors))
    if overlap:
        raise ValueError("Asset and factor instruments must be distinct: " + ", ".join(overlap))
    if interval not in {"1d", "1wk", "1mo"}:
        raise ValueError("Factor risk warehouse interval must be 1d, 1wk or 1mo.")
    if isinstance(min_observations, bool) or not isinstance(min_observations, int) or min_observations < 60:
        raise ValueError("Minimum observations must be an integer of at least 60.")
    symbols = assets + factors
    bars = read_bars(symbols, interval=interval, path=path, start=start, end=end, limit=1_000_000)
    if bars.empty:
        raise ValueError("No matching OHLCV bars found in the warehouse. Ingest history first.")
    bars = bars.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
    bars["close"] = pd.to_numeric(bars["close"], errors="coerce")
    bars = bars.dropna(subset=["timestamp", "close"])
    if (bars["close"] <= 0).any():
        raise ValueError("Warehouse close prices must be positive.")
    prices = bars.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last")
    missing = sorted(set(symbols) - set(prices.columns))
    if missing:
        raise ValueError("No warehouse prices available for: " + ", ".join(missing))
    prices = prices.reindex(columns=symbols).sort_index()
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < min_observations:
        raise ValueError(f"Only {len(returns)} synchronized return observations; need at least {min_observations}.")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Warehouse returns contain invalid or non-finite values.")
    return returns.loc[:, assets].copy(), returns.loc[:, factors].copy()



def build_factor_returns_from_warehouse(
    asset_symbols, factor_symbols, interval: str = "1d",
    start: str | None = None, end: str | None = None,
    path: str | None = None, min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strict synchronized asset/factor returns from shared warehouse OHLCV."""
    try:
        from .market_data_warehouse import read_bars
    except ImportError:
        from market_data_warehouse import read_bars
    def normalize_symbols(values, label):
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{label} symbols must be provided as a list.")
        result = list(dict.fromkeys(str(x).strip().upper() for x in values if str(x).strip()))
        if not result:
            raise ValueError(f"Select at least one {label.lower()} instrument.")
        if len(result) > 40:
            raise ValueError(f"Select no more than 40 {label.lower()} instruments.")
        return result
    assets = normalize_symbols(asset_symbols, "Asset")
    factors = normalize_symbols(factor_symbols, "Factor")
    overlap = sorted(set(assets).intersection(factors))
    if overlap:
        raise ValueError("Asset and factor instruments must be distinct: " + ", ".join(overlap))
    if interval not in {"1d", "1wk", "1mo"}:
        raise ValueError("Factor risk warehouse interval must be 1d, 1wk or 1mo.")
    if isinstance(min_observations, bool) or not isinstance(min_observations, int) or min_observations < 60:
        raise ValueError("Minimum observations must be an integer of at least 60.")
    symbols = assets + factors
    bars = read_bars(symbols, interval=interval, path=path, start=start, end=end, limit=1_000_000)
    if bars.empty:
        raise ValueError("No matching OHLCV bars found in the warehouse. Ingest history first.")
    bars = bars.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
    bars["close"] = pd.to_numeric(bars["close"], errors="coerce")
    bars = bars.dropna(subset=["timestamp", "close"])
    if (bars["close"] <= 0).any():
        raise ValueError("Warehouse close prices must be positive.")
    prices = bars.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last")
    missing = sorted(set(symbols) - set(prices.columns))
    if missing:
        raise ValueError("No warehouse prices available for: " + ", ".join(missing))
    prices = prices.reindex(columns=symbols).sort_index()
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < min_observations:
        raise ValueError(f"Only {len(returns)} synchronized return observations; need at least {min_observations}.")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Warehouse returns contain invalid or non-finite values.")
    return returns.loc[:, assets].copy(), returns.loc[:, factors].copy()

def calculate_weighted_portfolio_factor_exposure(betas: pd.DataFrame, factor_covariance: np.ndarray, weights: pd.Series, factor_shocks: pd.Series | None = None) -> dict:
    """Aggregate asset factor betas into a fully invested long-only portfolio view.

    Weights are normalized after validation. Euler factor variance contribution
    reconciles to total systematic variance; contributions can be negative when
    factors hedge. Shock impacts are linear estimates, not nonlinear repricing.
    """
    required = {"Asset", "Factor", "Beta"}
    if not isinstance(betas, pd.DataFrame) or not required.issubset(betas.columns):
        raise ValueError("Beta table must include Asset, Factor and Beta columns.")
    if not isinstance(weights, pd.Series) or weights.empty:
        raise ValueError("Provide portfolio weights for at least one asset.")
    if weights.index.has_duplicates or weights.index.map(lambda x: not str(x).strip()).any():
        raise ValueError("Portfolio asset identifiers must be unique and nonblank.")
    w = pd.to_numeric(weights, errors="coerce").astype(float)
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any() or float(w.sum()) <= 0:
        raise ValueError("Portfolio weights must be finite, non-negative and have a positive total.")
    w = w / float(w.sum())
    beta_frame = betas.pivot(index="Asset", columns="Factor", values="Beta")
    if set(w.index) != set(beta_frame.index):
        raise ValueError("Weights must match the beta model asset universe exactly.")
    beta_frame = beta_frame.reindex(index=w.index)
    if beta_frame.empty or beta_frame.isna().any().any():
        raise ValueError("Every portfolio asset must have a beta for every modeled factor.")
    beta_values = beta_frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    covariance = np.asarray(factor_covariance, dtype=float)
    factor_count = beta_values.shape[1]
    if covariance.shape != (factor_count, factor_count) or not np.isfinite(covariance).all():
        raise ValueError("Factor covariance dimensions or values do not match the beta matrix.")
    covariance = (covariance + covariance.T) / 2.0
    if np.linalg.eigvalsh(covariance).min() < -1e-10:
        raise ValueError("Factor covariance must be positive semidefinite.")
    portfolio_beta = w.to_numpy() @ beta_values
    components = portfolio_beta * (covariance @ portfolio_beta)
    systematic_variance = float(portfolio_beta @ covariance @ portfolio_beta)
    if not np.isfinite([*portfolio_beta, *components, systematic_variance]).all() or systematic_variance < -1e-10:
        raise ValueError("Portfolio systematic factor variance is invalid.")
    factor_names = beta_frame.columns.tolist()
    exposure = pd.DataFrame({"Factor": factor_names, "Portfolio beta": portfolio_beta,
        "Systematic variance contribution %": components / systematic_variance * 100 if systematic_variance > 0 else np.nan})
    scenario = pd.DataFrame(columns=["Factor", "Shock (%)", "Estimated portfolio impact (%)"])
    if factor_shocks is not None:
        if not isinstance(factor_shocks, pd.Series) or set(factor_shocks.index) != set(factor_names):
            raise ValueError("Factor shocks must contain exactly one shock for every modeled factor.")
        shocks = pd.to_numeric(factor_shocks.reindex(factor_names), errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(shocks).all():
            raise ValueError("Factor shocks must be finite percentages.")
        scenario = pd.DataFrame({"Factor": factor_names, "Shock (%)": shocks,
                                 "Estimated portfolio impact (%)": portfolio_beta * shocks})
    summary = pd.DataFrame([{"Assets": len(w), "Weight total (%)": float(w.sum() * 100),
        "Annualized systematic volatility (%)": float(np.sqrt(max(systematic_variance, 0.0)) * np.sqrt(252) * 100),
        "Systematic factor variance": systematic_variance}])
    return {"summary": summary, "exposures": exposure, "scenario": scenario,
            "normalized_weights": w, "portfolio_betas": pd.Series(portfolio_beta, index=factor_names)}
def factor_risk_model_page():
    st.title("FACTOR RISK MODEL")
    st.caption("OLS multi-factor attribution of asset returns into systematic and residual risk. Use shared historical warehouse prices or upload aligned CSV returns; this is a historical statistical model, not a forecast or commercial risk-factor feed.")
    source_mode = st.radio("Historical return source", ["Warehouse OHLCV", "CSV returns"], horizontal=True, key="ulil_factor_source_mode")
    asset_returns = factor_returns = None
    if source_mode == "Warehouse OHLCV":
        try:
            from .market_data_warehouse import store_inventory
        except ImportError:
            from market_data_warehouse import store_inventory
        inventory, _quotes = store_inventory()
        available = sorted(inventory.loc[inventory["interval"].isin(["1d", "1wk", "1mo"]), "symbol"].dropna().unique().tolist()) if not inventory.empty else []
        if len(available) < 2:
            st.info("Warehouse membutuhkan setidaknya dua instrumen. Buka Historical Market Data Warehouse untuk ingest Yahoo Finance history atau CSV OHLCV.")
            return
        asset_symbols = st.multiselect("Asset / portfolio proxy instruments", available, default=available[:1], key="ulil_factor_warehouse_assets")
        factor_candidates = [symbol for symbol in available if symbol not in asset_symbols]
        factor_symbols = st.multiselect("Factor proxy instruments", factor_candidates, default=factor_candidates[:min(3, len(factor_candidates))], key="ulil_factor_warehouse_factors")
        interval = st.selectbox("Warehouse bar interval", ["1d", "1wk", "1mo"], key="ulil_factor_warehouse_interval")
        date1, date2 = st.columns(2)
        with date1:
            start_date = st.date_input("History start", value=pd.Timestamp("2018-01-01").date(), key="ulil_factor_warehouse_start")
        with date2:
            end_date = st.date_input("History end (inclusive)", value=pd.Timestamp.today().date(), key="ulil_factor_warehouse_end")
        if st.button("LOAD SYNCHRONIZED FACTOR RETURNS", type="primary", key="ulil_factor_load_warehouse"):
            try:
                loaded_assets, loaded_factors = build_factor_returns_from_warehouse(
                    asset_symbols, factor_symbols, interval, start_date.isoformat(), end_date.isoformat()
                )
                st.session_state["ulil_factor_warehouse_data"] = (loaded_assets, loaded_factors)
                st.session_state["ulil_factor_warehouse_signature"] = (tuple(asset_symbols), tuple(factor_symbols), interval, start_date.isoformat(), end_date.isoformat())
                st.success(f"Loaded {len(loaded_assets)} synchronized observations · {len(asset_symbols)} assets · {len(factor_symbols)} factor proxies.")
            except Exception as exc:
                st.error(f"Warehouse data load failed: {exc}")
        signature = (tuple(asset_symbols), tuple(factor_symbols), interval, start_date.isoformat(), end_date.isoformat())
        if st.session_state.get("ulil_factor_warehouse_signature") == signature:
            loaded = st.session_state.get("ulil_factor_warehouse_data")
            if loaded is not None:
                asset_returns, factor_returns = loaded
    else:
        upload = st.file_uploader("Upload CSV: Date + asset return columns + factor return columns", type=["csv"], key="ulil_factor_model_file")
        if upload is not None:
            try:
                raw = pd.read_csv(upload)
                if "Date" not in raw or raw["Date"].isna().any():
                    raise ValueError("CSV must contain a Date column.")
                raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
                if raw["Date"].isna().any() or raw["Date"].duplicated().any():
                    raise ValueError("Dates must be valid and unique.")
                data = raw.set_index("Date").sort_index()
                data.columns = [str(c).strip().upper() for c in data.columns]
                if data.columns.has_duplicates or len(data.columns) < 2:
                    raise ValueError("Return columns must have unique names; include assets and factors.")
                if st.checkbox("Input returns are percentages", key="ulil_factor_model_pct"):
                    data = data / 100
                asset_cols = st.multiselect("Asset return columns", list(data.columns), default=[data.columns[0]], key="ulil_factor_asset_cols")
                factor_options = [c for c in data.columns if c not in asset_cols]
                factor_cols = st.multiselect("Factor return columns", factor_options, default=factor_options[:min(3, len(factor_options))], key="ulil_factor_factor_cols")
                if asset_cols and factor_cols:
                    asset_returns, factor_returns = data[asset_cols], data[factor_cols]
            except (ValueError, KeyError, TypeError) as exc:
                st.error(str(exc))
                return
        else:
            example = pd.DataFrame({"Date":pd.date_range("2025-01-01",periods=80,freq="B"),"PORTFOLIO_A":np.linspace(-.01,.012,80),"PORTFOLIO_B":np.sin(np.arange(80)/5)*.009,"MARKET":np.sin(np.arange(80)/7)*.008,"VALUE":np.cos(np.arange(80)/9)*.004,"MOMENTUM":np.sin(np.arange(80)/3)*.003})
            st.download_button("DOWNLOAD CSV TEMPLATE", example.to_csv(index=False).encode(), "ulil_factor_model_template.csv", "text/csv")
    if asset_returns is None or factor_returns is None:
        st.info("Pilih minimal satu asset dan satu factor, lalu muat minimal 60 observasi sinkron dari Warehouse atau unggah CSV.")
        return
    st.caption(f"Aligned input: {len(asset_returns.index.intersection(factor_returns.index))} matching date rows · {len(asset_returns.columns)} assets · {len(factor_returns.columns)} factors.")
    use_hac = st.checkbox("Use Newey-West HAC robust beta standard errors", value=True, key="ulil_factor_hac")
    hac_lags = st.number_input("HAC lag count", min_value=0, max_value=20, value=5, step=1, key="ulil_factor_hac_lags", disabled=not use_hac)
    if st.button("RUN FACTOR RISK MODEL", type="primary", use_container_width=True):
        try:
            result = calculate_factor_decomposition(asset_returns, factor_returns, hac_lags=int(hac_lags) if use_hac else None)
            st.session_state["ulil_factor_model_result"] = result
            st.session_state["ulil_factor_model_signature"] = (tuple(asset_returns.columns), tuple(factor_returns.columns), len(asset_returns), len(factor_returns))
        except (ValueError, KeyError, TypeError) as exc:
            st.error(str(exc))
    result = st.session_state.get("ulil_factor_model_result")
    signature = (tuple(asset_returns.columns), tuple(factor_returns.columns), len(asset_returns), len(factor_returns))
    if result is not None and st.session_state.get("ulil_factor_model_signature") == signature:
        st.subheader("Systematic vs idiosyncratic risk")
        st.dataframe(result["summary"], use_container_width=True, hide_index=True)
        st.subheader("Factor exposures (OLS beta)")
        st.dataframe(result["betas"], use_container_width=True, hide_index=True)
        st.caption("Approximate 95% beta confidence intervals use Beta ± 1.96 × standard error. HAC standard errors are robust estimates; intervals are asymptotic normal approximations, not exact small-sample t intervals.")
        st.subheader("Factor contribution to systematic variance")
        st.dataframe(result["factor_contributions"], use_container_width=True, hide_index=True)
        st.subheader("Weighted portfolio factor exposure & shock analysis")
        st.caption("Set long-only asset weights; weights are normalized automatically. Shock impacts are linear beta × factor shock estimates, not nonlinear repricing or forecasts.")
        default_weights = pd.DataFrame({"Asset": result["summary"]["Asset"].tolist(), "Weight (%)": [100.0 / len(result["summary"])] * len(result["summary"])})
        edited_weights = st.data_editor(default_weights, use_container_width=True, hide_index=True, key="ulil_factor_portfolio_weights", disabled=["Asset"])
        shock_defaults = pd.DataFrame({"Factor": result["betas"]["Factor"].drop_duplicates().tolist(), "Shock (%)": [0.0] * result["betas"]["Factor"].nunique()})
        edited_shocks = st.data_editor(shock_defaults, use_container_width=True, hide_index=True, key="ulil_factor_portfolio_shocks", disabled=["Factor"])
        try:
            portfolio_result = calculate_weighted_portfolio_factor_exposure(result["betas"], result["factor_covariance"], pd.Series(pd.to_numeric(edited_weights["Weight (%)"], errors="coerce").to_numpy(), index=edited_weights["Asset"]), pd.Series(pd.to_numeric(edited_shocks["Shock (%)"], errors="coerce").to_numpy(), index=edited_shocks["Factor"]))
            st.dataframe(portfolio_result["summary"], use_container_width=True, hide_index=True)
            st.dataframe(portfolio_result["exposures"], use_container_width=True, hide_index=True)
            st.dataframe(portfolio_result["scenario"], use_container_width=True, hide_index=True)
            st.download_button("EXPORT PORTFOLIO FACTOR EXPOSURE CSV", portfolio_result["exposures"].to_csv(index=False).encode(), "ulil_weighted_portfolio_factor_exposure.csv", "text/csv")
            st.download_button("EXPORT FACTOR SHOCK SCENARIO CSV", portfolio_result["scenario"].to_csv(index=False).encode(), "ulil_factor_shock_scenario.csv", "text/csv")
        except (ValueError, TypeError, KeyError) as exc:
            st.warning(f"Portfolio aggregation unavailable: {exc}")
        fig = px.bar(result["summary"], x="Asset", y=["Systematic Volatility %", "Idiosyncratic Volatility %"], barmode="stack", title="Annualized risk decomposition")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("EXPORT RISK SUMMARY", result["summary"].to_csv(index=False).encode(), "ulil_factor_risk_summary.csv", "text/csv")
        st.download_button("EXPORT FACTOR BETAS", result["betas"].to_csv(index=False).encode(), "ulil_factor_betas.csv", "text/csv")
        st.download_button("EXPORT FACTOR CONTRIBUTIONS", result["factor_contributions"].to_csv(index=False).encode(), "ulil_factor_contributions.csv", "text/csv")
        st.caption("OLS includes an intercept. Beta standard errors use Newey-West HAC covariance when enabled (Bartlett kernel and selected lag count); disable it for classical OLS standard errors. Systematic volatility is the standard deviation of fitted returns; idiosyncratic volatility is residual standard deviation. Factor variance contributions can be negative when factors hedge one another. Results are sample- and specification-dependent; no factor timing, transaction costs, or live exposure feed.")
