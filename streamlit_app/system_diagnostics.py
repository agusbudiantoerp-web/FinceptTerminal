from __future__ import annotations

import importlib.util
import json
import os
import platform
from pathlib import Path
from typing import Mapping

APP_DIR = Path(__file__).resolve().parent

REQUIRED_PACKAGES = (
    "streamlit", "numpy", "pandas", "plotly", "yfinance",
    "requests", "scipy", "statsmodels", "sklearn", "openpyxl",
)
CORE_MODULES = (
    "intelligence", "parity", "market_data_hub", "market_feed_engine",
    "advanced_factor_screener", "institutional_risk", "portfolio_ledger",
    "order_management", "unified_risk_dashboard", "corporate_actions_engine",
    "institutional_nav", "quantlib_suite",
)
SECRET_NAMES = ("GROQ_API_KEY", "GEMINI_API_KEY", "FRED_API_KEY")


def summarize_catalog(payload: Mapping) -> dict:
    """Return a safe, deterministic summary of the local feature register."""
    modules = payload.get("modules", []) if isinstance(payload, Mapping) else []
    if not isinstance(modules, list):
        modules = []
    names = []
    for item in modules:
        raw_name = item.get("name") if isinstance(item, Mapping) else None
        names.append(raw_name.strip().casefold() if isinstance(raw_name, str) else "")
    statuses = {"implemented": 0, "partial": 0, "missing": 0, "invalid": 0}
    for item in modules:
        status = item.get("status") if isinstance(item, Mapping) else None
        if status in ("implemented", "partial", "missing"):
            statuses[status] += 1
        else:
            statuses["invalid"] += 1
    duplicates = sorted({name for name in names if name and names.count(name) > 1})
    unnamed = sum(not name for name in names)
    return {
        "total": len(modules),
        "statuses": statuses,
        "duplicates": duplicates,
        "unnamed": unnamed,
        "valid": bool(modules) and not duplicates and not unnamed and statuses["invalid"] == 0,
    }


def configured_secret_names(env: Mapping[str, str] | None = None) -> list[str]:
    """Return configured key names only; never read or display secret values."""
    source = os.environ if env is None else env
    return [name for name in SECRET_NAMES if bool(str(source.get(name, "")).strip())]


def inspect_runtime(app_dir: str | Path | None = None,
                    env: Mapping[str, str] | None = None) -> dict:
    """Inspect local runtime prerequisites without making network calls."""
    root = Path(app_dir) if app_dir is not None else APP_DIR
    package_checks = {}
    for package in REQUIRED_PACKAGES:
        try:
            package_checks[package] = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError, ModuleNotFoundError):
            package_checks[package] = False
    module_checks = {}
    for module in CORE_MODULES:
        try:
            module_checks[module] = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError, ModuleNotFoundError):
            module_checks[module] = False
    required_files = {
        "app.py": (root / "app.py").is_file(),
        "feature catalog": (root / "fincept_feature_catalog.json").is_file(),
        "tests directory": (root / "tests").is_dir(),
    }
    catalog_path = root / "fincept_feature_catalog.json"
    try:
        catalog_summary = summarize_catalog(json.loads(catalog_path.read_text(encoding="utf-8")))
        catalog_error = None
    except (OSError, ValueError, TypeError) as exc:
        catalog_summary = summarize_catalog({})
        catalog_error = str(exc)
    return {
        "python": platform.python_version(),
        "packages": package_checks,
        "modules": module_checks,
        "files": required_files,
        "catalog": catalog_summary,
        "catalog_error": catalog_error,
        "configured_keys": configured_secret_names(env),
    }


def system_diagnostics_page() -> None:
    """Render the ULIL Terminal runtime and integration readiness dashboard."""
    import streamlit as st
    import pandas as pd

    st.title("ULIL TERMINAL · SYSTEM DIAGNOSTICS")
    st.caption(
        "Runtime preflight, local module availability, feature-register integrity "
        "and secret-presence checks. This page never displays API-key values."
    )
    snapshot = inspect_runtime()
    package_rows = [{"Dependency": name, "Available": "OK" if ok else "MISSING"}
                    for name, ok in snapshot["packages"].items()]
    module_rows = [{"Core module": name, "Discoverable": "OK" if ok else "MISSING"}
                   for name, ok in snapshot["modules"].items()]
    file_rows = [{"Runtime asset": name, "Status": "OK" if ok else "MISSING"}
                 for name, ok in snapshot["files"].items()]
    catalog = snapshot["catalog"]
    cols = st.columns(4)
    cols[0].metric("PYTHON", snapshot["python"])
    cols[1].metric("DEPENDENCIES", f'{sum(snapshot["packages"].values())}/{len(package_rows)}')
    cols[2].metric("CORE MODULES", f'{sum(snapshot["modules"].values())}/{len(module_rows)}')
    cols[3].metric("REGISTERED FEATURES", catalog["total"])
    st.subheader("Runtime dependencies")
    st.dataframe(pd.DataFrame(package_rows), use_container_width=True, hide_index=True)
    st.subheader("Core module availability")
    st.dataframe(pd.DataFrame(module_rows), use_container_width=True, hide_index=True)
    st.subheader("Application assets")
    st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)
    st.subheader("Feature register integrity")
    status_cols = st.columns(4)
    for col, label in zip(status_cols, ("implemented", "partial", "missing", "invalid")):
        col.metric(label.upper(), catalog["statuses"][label])
    if catalog["valid"]:
        st.success("Local feature register is structurally valid.")
    else:
        st.error("Feature register has missing, duplicate, or invalid records.")
    if catalog["duplicates"]:
        st.error("Duplicate feature names: " + ", ".join(catalog["duplicates"]))
    if catalog["unnamed"]:
        st.error(f'Unnamed feature records: {catalog["unnamed"]}')
    if snapshot["catalog_error"]:
        st.error("Catalog could not be loaded: " + snapshot["catalog_error"])
    st.subheader("AI provider configuration")
    configured = set(snapshot["configured_keys"])
    key_rows = [{"Environment variable": name,
                 "Presence": "Configured" if name in configured else "Not configured"}
                for name in SECRET_NAMES]
    st.dataframe(pd.DataFrame(key_rows), use_container_width=True, hide_index=True)
    st.caption(
        "Only the presence of configuration variables is checked. Values are never read "
        "into the UI, logged, or exported. Provider credentials belong in Streamlit Secrets."
    )
    missing_packages = [name for name, ok in snapshot["packages"].items() if not ok]
    missing_modules = [name for name, ok in snapshot["modules"].items() if not ok]
    if missing_packages or missing_modules or not all(snapshot["files"].values()):
        st.warning(
            "Runtime readiness is incomplete. Resolve missing dependencies or modules, "
            "then rerun the GitHub Actions regression suite."
        )
    else:
        st.success("Local runtime prerequisites and core module discovery checks passed.")
    st.info(
        "These are local preflight checks, not proof of live market-feed quality, broker "
        "connectivity, exchange execution, or full native Fincept desktop parity."
    )
