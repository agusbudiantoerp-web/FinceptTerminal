from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "fincept-qt" / "scripts" / "Analytics" / "fixedIncome" / "cli.py"


def _invoke(args: list[str], timeout: int = 120) -> dict:
    if not CLI.is_file():
        return {"error": "Original Fincept fixed-income CLI is not present in this checkout."}
    try:
        result = subprocess.run([sys.executable, str(CLI), *args], cwd=str(ROOT),
                                text=True, capture_output=True, timeout=timeout)
        if not result.stdout.strip():
            return {"error": (result.stderr or "Native CLI returned no output")[-2000:]}
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        if result.returncode and not payload.get("error"):
            payload["error"] = (result.stderr or "Native CLI failed")[-2000:]
        return payload
    except subprocess.TimeoutExpired:
        return {"error": f"Native fixed-income calculation timed out after {timeout} seconds."}
    except (OSError, json.JSONDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def native_fixed_income_page():
    st.title("NATIVE FIXED-INCOME ANALYTICS")
    st.caption("Direct browser interface to Fincept's original fixedIncome CLI. Commands are loaded from the source engine; inputs are JSON so native parameter names and conventions remain intact.")
    catalog = _invoke(["list"])
    modules = catalog.get("modules", {}) if isinstance(catalog, dict) else {}
    commands = [item.get("command") for rows in modules.values() for item in rows if item.get("command")]
    if not commands:
        st.error(catalog.get("error", "Unable to load native command catalog."))
        return
    st.metric("NATIVE ANALYTICS COMMANDS", len(commands), "Original Fincept fixedIncome CLI")
    selected = st.selectbox("Analysis command", commands, index=commands.index("price") if "price" in commands else 0)
    examples = {
        "price": {"ytm": 0.06, "face_value": 1000, "coupon_rate": 0.05, "years_to_maturity": 5, "frequency": 2},
        "modified_duration": {"ytm": 0.06, "face_value": 1000, "coupon_rate": 0.05, "years_to_maturity": 5, "frequency": 2},
        "bootstrap": {"maturities": [0.5, 1, 2, 5, 10], "yields": [0.05, 0.049, 0.046, 0.043, 0.043]},
        "expected_loss": {"exposure": 1000000, "probability_of_default": 0.02, "recovery_rate": 0.4},
        "curve_shape": {"maturities": [0.25, 0.5, 1, 2, 5, 10], "yields": [0.052, 0.051, 0.049, 0.045, 0.043, 0.044]},
    }
    default = examples.get(selected, {})
    raw = st.text_area("Native command parameters (JSON)", json.dumps(default, indent=2), height=190)
    with st.expander("Command reference"):
        st.write("Available native commands grouped by source module")
        for module_name, rows in modules.items():
            st.markdown("**" + module_name.replace("_", " ").title() + "**")
            st.caption(", ".join(item.get("command", "") for item in rows))
        st.caption("Rates and yields are decimals unless a parameter name explicitly says bps or pct. Review each command's conventions in the source CLI before interpreting outputs.")
    if st.button("RUN ORIGINAL FINCEPT FIXED-INCOME ENGINE", type="primary", use_container_width=True):
        try:
            params = json.loads(raw)
            if not isinstance(params, dict):
                raise ValueError("Parameters must be a JSON object.")
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid parameters: {exc}")
            return
        with st.spinner(f"Running native {selected} calculation…"):
            result = _invoke([selected, json.dumps(params, allow_nan=False)])
        if result.get("error"):
            st.error(result["error"])
        else:
            st.success(f"Native calculation completed · {selected}")
            st.json(result, expanded=True)
            st.download_button("EXPORT RESULT JSON", json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8"), f"fixed_income_{selected}.json", "application/json")
    st.caption("Calculations are model outputs, not live bond quotes. Market conventions, day count, settlement date, curves and input units must match the instrument. No orders or trades are executed.")
