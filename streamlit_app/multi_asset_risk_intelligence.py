from __future__ import annotations
from statistics import NormalDist
import numpy as np
import pandas as pd
import streamlit as st

def normalize_asset_returns(frame: pd.DataFrame, min_observations: int = 30) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or "Date" not in frame.columns or len(frame.columns) < 2:
        raise ValueError("CSV harus berisi Date dan minimal satu kolom return aset.")
    if (not isinstance(min_observations, (int, np.integer))
            or isinstance(min_observations, (bool, np.bool_)) or min_observations < 3):
        raise ValueError("Minimum observations harus berupa integer minimal 3.")
    data = frame.copy()
    if data.columns.has_duplicates:
        raise ValueError("Nama kolom return tidak boleh duplikat.")
    if data.drop(columns=["Date"]).apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
        raise ValueError("Return aset tidak boleh berisi nilai boolean.")
    assets = [str(c).strip() for c in data.columns if c != "Date"]
    if not assets or len(set(assets)) != len(assets) or any(not x for x in assets):
        raise ValueError("Nama aset harus unik dan tidak boleh kosong.")
    data = data.rename(columns={c: str(c).strip() for c in data.columns})
    if len(set(data.columns)) != len(data.columns):
        raise ValueError("Nama kolom setelah normalisasi harus unik.")
    assets = [c for c in data.columns if c != "Date"]
    data = data[["Date"] + assets]
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    if data["Date"].isna().any() or data["Date"].duplicated().any():
        raise ValueError("Tanggal harus valid dan unik.")
    data[assets] = data[assets].apply(pd.to_numeric, errors="coerce")
    values = data[assets].to_numpy(dtype=float)
    if not np.isfinite(values).all(): raise ValueError("Return aset tidak boleh kosong atau non-finite.")
    if (values <= -1).any(): raise ValueError("Return aset harus lebih besar dari -100%.")
    data = data.sort_values("Date").reset_index(drop=True)
    if len(data) < min_observations: raise ValueError(f"Minimal {min_observations} observasi return diperlukan.")
    return data[["Date"] + assets]

def _validated_weights(assets: list[str], weights: dict[str, float]) -> pd.Series:
    if not isinstance(weights, dict) or set(assets) != set(weights):
        raise ValueError("Bobot harus tersedia tepat untuk semua aset.")
    if any(isinstance(value, (bool, np.bool_)) for value in weights.values()):
        raise ValueError("Bobot tidak boleh berupa nilai boolean.")
    try:
        w = pd.Series({k: float(v) for k, v in weights.items()}, dtype=float).reindex(assets)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Bobot harus berupa angka finite.") from exc
    total = float(w.sum())
    if (not np.isfinite(w.to_numpy()).all() or (w < 0).any()
            or not np.isfinite(total) or total <= 0):
        raise ValueError("Bobot harus finite, non-negatif, dan total positif.")
    normalized = w / total
    if not np.isfinite(normalized.to_numpy()).all():
        raise ValueError("Normalisasi bobot menghasilkan nilai non-finite.")
    return normalized

def calculate_multi_asset_risk(returns_frame: pd.DataFrame, weights: dict[str, float],
                               periods_per_year: int = 252, confidence: float = 0.95,
                               benchmark: pd.Series | None = None,
                               factor_frame: pd.DataFrame | None = None) -> dict:
    data = normalize_asset_returns(returns_frame)
    assets = [c for c in data.columns if c != "Date"]
    if (not isinstance(periods_per_year, (int, np.integer))
            or isinstance(periods_per_year, (bool, np.bool_))
            or periods_per_year not in (12, 52, 252, 365)):
        raise ValueError("Periods per year harus integer 12, 52, 252, atau 365.")
    if (isinstance(confidence, (bool, np.bool_))
            or not np.isscalar(confidence) or not np.isfinite(confidence)
            or not 0.90 <= float(confidence) <= 0.999):
        raise ValueError("Confidence VaR harus antara 90% dan 99.9%.")
    w = _validated_weights(assets, weights)
    r = data[assets].astype(float)
    cov = r.cov().to_numpy(dtype=float) * periods_per_year
    wv = w.to_numpy(dtype=float)
    if not np.isfinite(cov).all():
        raise ValueError("Covariance matrix menghasilkan nilai non-finite.")
    variance = float(wv @ cov @ wv)
    if not np.isfinite(variance) or variance <= 0: raise ValueError("Portfolio variance harus positif dan finite; periksa variasi return dan bobot.")
    vol = float(np.sqrt(variance))
    marginal = cov @ wv / vol
    component = wv * (cov @ wv) / vol
    pct_component = component / vol
    portfolio_returns = r.to_numpy() @ wv
    alpha = 1.0 - float(confidence)
    hist_q = float(np.quantile(portfolio_returns, alpha, method="linear"))
    hist_var = max(0.0, -hist_q)
    tail = portfolio_returns[portfolio_returns <= hist_q]
    hist_es = max(0.0, -float(tail.mean())) if len(tail) else hist_var
    z = NormalDist().inv_cdf(float(confidence))
    daily_vol = vol / np.sqrt(periods_per_year)
    daily_mean = float(np.mean(portfolio_returns))
    param_var = max(0.0, z * daily_vol - daily_mean)
    from math import exp, sqrt, pi
    param_es = max(0.0, (exp(-0.5*z*z)/(alpha*sqrt(2*pi))*daily_vol) - daily_mean)
    if not np.isfinite(portfolio_returns).all() or (portfolio_returns <= -1).any():
        raise ValueError("Portfolio returns harus finite dan lebih besar dari -100%.")
    with np.errstate(over="ignore", invalid="ignore"):
        wealth = np.cumprod(1.0 + portfolio_returns)
    if not np.isfinite(wealth).all() or (wealth <= 0).any():
        raise ValueError("Wealth index overflowed atau menjadi non-positive; periksa skala return.")
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    asset_risk = pd.DataFrame({"Asset": assets, "Weight": wv, "Marginal Contribution to Risk": marginal,
        "Component Risk": component, "Risk Contribution %": pct_component * 100,
        "Annualized Volatility": r.std(ddof=1).to_numpy() * np.sqrt(periods_per_year)})
    factor_result = None
    if factor_frame is not None:
        if "Date" not in factor_frame.columns or len(factor_frame.columns) < 2: raise ValueError("Factor CSV harus berisi Date dan minimal satu faktor.")
        ff = factor_frame.copy()
        if ff.columns.has_duplicates:
            raise ValueError("Nama kolom faktor harus unique dan tidak boleh duplikat.")
        if ff.drop(columns=["Date"]).apply(lambda column: column.map(lambda value: isinstance(value, (bool, np.bool_))).any()).any():
            raise ValueError("Return faktor tidak boleh berisi nilai boolean.")
        if ff["Date"].duplicated().any():
            raise ValueError("Tanggal faktor harus valid dan unik.")
        ff["Date"] = pd.to_datetime(ff["Date"], errors="coerce", utc=True)
        if ff["Date"].isna().any() or ff["Date"].duplicated().any(): raise ValueError("Tanggal faktor harus valid dan unik.")
        fcols = [c for c in ff.columns if c != "Date"]
        if not fcols or len(set(map(str, fcols))) != len(fcols) or any(not str(name).strip() for name in fcols):
            raise ValueError("Factor names must be unique and non-empty.")
        ff[fcols] = ff[fcols].apply(pd.to_numeric, errors="coerce")
        factor_values = ff[fcols].to_numpy(dtype=float)
        if not np.isfinite(factor_values).all() or (factor_values <= -1).any():
            raise ValueError("Return faktor harus finite dan lebih besar dari -100%.")
        aligned = pd.DataFrame({"Date": data["Date"], "Portfolio": portfolio_returns}).merge(ff, on="Date", how="inner", validate="one_to_one").dropna()
        if len(aligned) < max(30, len(fcols) + 3): raise ValueError("Observasi tanggal bersama tidak cukup untuk regresi faktor.")
        X = np.column_stack([np.ones(len(aligned)), aligned[fcols].to_numpy(dtype=float)])
        y = aligned["Portfolio"].to_numpy(dtype=float)
        if np.linalg.matrix_rank(X) < X.shape[1]:
            raise ValueError("Factor design is rank deficient; remove duplicate or collinear factors.")
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        ss_total = float(np.sum((y-y.mean())**2))
        r2 = 1 - float(np.sum(resid**2))/ss_total if ss_total > 0 else np.nan
        factor_result = pd.DataFrame({"Factor": ["Alpha"] + fcols, "Regression Coefficient": coef,
            "Annualized Alpha / Factor Beta": np.r_[coef[0]*periods_per_year, coef[1:]]})
        factor_result.attrs["r_squared"] = r2
        factor_result.attrs["residual_volatility"] = float(np.std(resid, ddof=1)*np.sqrt(periods_per_year))
        if (not np.isfinite(factor_result[["Regression Coefficient", "Annualized Alpha / Factor Beta"]].to_numpy(dtype=float)).all()
                or not np.isfinite([r2, factor_result.attrs["residual_volatility"]]).all()):
            raise ValueError("Factor regression menghasilkan output non-finite.")
    benchmark_result = None
    if benchmark is not None:
        if not isinstance(benchmark, pd.Series):
            raise ValueError("Benchmark harus berupa pandas Series dengan DatetimeIndex.")
        b = benchmark.copy()
        if not isinstance(b.index, pd.DatetimeIndex): raise ValueError("Benchmark harus berupa Series dengan DatetimeIndex.")
        b.index = pd.to_datetime(b.index, errors="coerce", utc=True)
        b = pd.to_numeric(b, errors="coerce")
        if b.index.isna().any() or b.index.duplicated().any() or not np.isfinite(b.to_numpy(dtype=float)).all() or (b <= -1).any():
            raise ValueError("Benchmark returns harus finite, bertanggal unik, dan > -100%.")
        pseries = pd.Series(portfolio_returns, index=pd.DatetimeIndex(data["Date"]))
        paired = pd.concat([pseries.rename("Portfolio"), b.rename("Benchmark")], axis=1).dropna()
        if len(paired) < 3: raise ValueError("Minimal tiga observasi benchmark yang selaras diperlukan.")
        active = paired["Portfolio"] - paired["Benchmark"]
        bvar = float(paired["Benchmark"].var(ddof=1))
        beta = float(paired["Portfolio"].cov(paired["Benchmark"])/bvar) if bvar > 0 else np.nan
        te = float(active.std(ddof=1)*np.sqrt(periods_per_year))
        benchmark_result = {"observations": len(paired), "active_return_annualized": float(active.mean()*periods_per_year),
            "tracking_error": te, "information_ratio": float(active.mean()*periods_per_year/te) if te > 0 else np.nan,
            "beta": beta, "correlation": float(paired["Portfolio"].corr(paired["Benchmark"]))}
        numeric_benchmark = [v for k, v in benchmark_result.items() if k != "observations"]
        if not np.isfinite(np.asarray(numeric_benchmark, dtype=float)[np.isfinite(numeric_benchmark)]).all():
            raise ValueError("Benchmark risk metrics menghasilkan nilai non-finite.")
    series = pd.DataFrame({"Date": data["Date"], "Portfolio Return": portfolio_returns, "Wealth Index": wealth, "Drawdown": drawdown})
    return {"weights": w, "asset_risk": asset_risk, "covariance": pd.DataFrame(cov,index=assets,columns=assets),
        "portfolio_volatility": vol, "marginal_var": marginal, "component_risk": component,
        "risk_contribution_pct": pct_component, "historical_var": hist_var, "historical_es": hist_es,
        "parametric_var": param_var, "parametric_es": param_es, "confidence": confidence,
        "annualized_return_arithmetic": float(np.mean(portfolio_returns)*periods_per_year),
        "max_drawdown": float(drawdown.min()), "series": series, "factor": factor_result,
        "benchmark": benchmark_result, "observations": len(data)}

def multi_asset_risk_page() -> None:
    st.title("INSTITUTIONAL MULTI-ASSET RISK & PERFORMANCE INTELLIGENCE")
    st.caption("Covariance risk decomposition, VaR / expected shortfall, optional factor regression and benchmark-relative risk. Return data are user-supplied.")
    st.download_button("DOWNLOAD ASSET RETURN TEMPLATE", pd.DataFrame(columns=["Date","ASSET_A","ASSET_B"]).to_csv(index=False).encode(), "ulil_multi_asset_returns_template.csv", "text/csv")
    upload = st.file_uploader("Upload aligned asset returns CSV", type=["csv"], key="ulil_multi_asset_risk_returns")
    if upload is None:
        st.info("Gunakan return decimal, misalnya 0.012 = 1.2%. Kolom: Date dan satu kolom per aset."); return
    try:
        clean = normalize_asset_returns(pd.read_csv(upload))
        assets = [c for c in clean.columns if c != "Date"]
        defaults = pd.DataFrame({"Asset": assets, "Weight %": [100/len(assets)]*len(assets)})
        edited = st.data_editor(defaults, use_container_width=True, hide_index=True, key="ulil_multi_asset_weights")
        a,b,c = st.columns(3)
        freq = a.selectbox("Observation frequency", [("Daily",252),("Weekly",52),("Monthly",12),("Calendar daily",365)], format_func=lambda x:x[0])
        conf = b.selectbox("VaR confidence", [0.95,0.99,0.999], format_func=lambda x:f"{x:.1%}")
        benchmark_upload = c.file_uploader("Optional benchmark CSV (Date, Return)", type=["csv"], key="ulil_multi_asset_benchmark")
        factor_upload = st.file_uploader("Optional factor returns CSV", type=["csv"], key="ulil_multi_asset_factors")
        if st.button("RUN MULTI-ASSET RISK ENGINE", type="primary", use_container_width=True):
            if edited["Asset"].astype(str).tolist() != assets: raise ValueError("Jangan ubah nama atau urutan aset.")
            vals = pd.to_numeric(edited["Weight %"], errors="coerce")
            if vals.isna().any(): raise ValueError("Bobot harus numerik.")
            bench = None
            if benchmark_upload is not None:
                bf = pd.read_csv(benchmark_upload)
                if not {"Date","Return"}.issubset(bf.columns): raise ValueError("Benchmark CSV wajib memiliki Date, Return.")
                bdates = pd.to_datetime(bf["Date"], errors="coerce", utc=True)
                bench = pd.Series(pd.to_numeric(bf["Return"], errors="coerce").to_numpy(), index=pd.DatetimeIndex(bdates))
            factors = pd.read_csv(factor_upload) if factor_upload is not None else None
            result = calculate_multi_asset_risk(clean, dict(zip(assets, vals)), freq[1], conf, bench, factors)
            st.session_state["ulil_multi_asset_risk_result"] = result
        result = st.session_state.get("ulil_multi_asset_risk_result")
        if result:
            k = st.columns(4)
            k[0].metric("ANNUALIZED VOL", f'{result["portfolio_volatility"]:.2%}')
            k[1].metric("HISTORICAL VaR", f'{result["historical_var"]:.2%}')
            k[2].metric("HISTORICAL ES", f'{result["historical_es"]:.2%}')
            k[3].metric("MAX DRAWDOWN", f'{result["max_drawdown"]:.2%}')
            st.subheader("Asset risk decomposition")
            st.dataframe(result["asset_risk"], use_container_width=True, hide_index=True)
            st.caption(f'Component risk sums to {result["asset_risk"]["Component Risk"].sum():.4%}; percentage contributions sum to {result["asset_risk"]["Risk Contribution %"].sum():.2f}%.')
            st.subheader("Annualized covariance matrix")
            st.dataframe(result["covariance"], use_container_width=True)
            st.line_chart(result["series"].set_index("Date")["Wealth Index"])
            st.area_chart(result["series"].set_index("Date")["Drawdown"])
            st.write({"Parametric VaR":result["parametric_var"],"Parametric ES":result["parametric_es"],"Arithmetic annualized return":result["annualized_return_arithmetic"],"Observations":result["observations"]})
            if result["factor"] is not None:
                st.subheader("Factor regression")
                st.dataframe(result["factor"], use_container_width=True, hide_index=True)
                st.caption(f'R² {result["factor"].attrs["r_squared"]:.3f} · residual volatility {result["factor"].attrs["residual_volatility"]:.2%}')
            if result["benchmark"] is not None:
                st.subheader("Benchmark-relative risk"); st.json(result["benchmark"])
            st.download_button("EXPORT RISK DECOMPOSITION", result["asset_risk"].to_csv(index=False).encode(), "ulil_multi_asset_risk_decomposition.csv", "text/csv")
            st.download_button("EXPORT PORTFOLIO RISK SERIES", result["series"].to_csv(index=False).encode(), "ulil_multi_asset_risk_series.csv", "text/csv")
    except (ValueError, KeyError, TypeError, pd.errors.ParserError) as exc: st.error(str(exc))
    st.caption("Long-only weights normalized to 100%. Parametric VaR/ES use a normal approximation; historical VaR/ES use the empirical portfolio-return tail. Factor exposures are OLS estimates from supplied factors, not a proprietary vendor model.")

