from __future__ import annotations

import json
import streamlit as st


DEFAULTS = {
    "display_name": "Ulil Terminal User",
    "role": "Research Analyst",
    "base_currency": "IDR",
    "home_market": "IDX",
    "risk_profile": "Moderate",
    "default_watchlist": "BBCA.JK, BBRI.JK, BMRI.JK, TLKM.JK",
    "number_format": "International (1,234.56)",
}


def build_profile_payload(values: dict) -> dict:
    if not isinstance(values, dict):
        raise ValueError("Profile settings must be an object.")
    allowed = {
        "role": {"Investor", "Research Analyst", "Portfolio Manager", "Trader", "Corporate Finance", "Student", "Other"},
        "base_currency": {"IDR", "USD", "EUR", "SGD", "AUD", "GBP", "JPY"},
        "home_market": {"IDX", "US", "Global", "Asia-Pacific"},
        "risk_profile": {"Conservative", "Moderate", "Growth", "Aggressive"},
        "number_format": {"International (1,234.56)", "European (1.234,56)"},
    }
    result = DEFAULTS.copy()
    display_name = str(values.get("display_name", DEFAULTS["display_name"])).strip()
    if len(display_name) > 80:
        raise ValueError("Display name must not exceed 80 characters.")
    result["display_name"] = display_name or DEFAULTS["display_name"]
    for key, options in allowed.items():
        value = values.get(key, DEFAULTS[key])
        if value not in options:
            raise ValueError(f"Unsupported profile value for {key}.")
        result[key] = value
    watchlist = str(values.get("default_watchlist", DEFAULTS["default_watchlist"]))
    if len(watchlist) > 1000:
        raise ValueError("Default watchlist must not exceed 1,000 characters.")
    result["default_watchlist"] = watchlist
    return result


def profile_page() -> None:
    st.title("USER PROFILE & WORKSPACE PREFERENCES")
    st.caption("Configure the display identity and research defaults for this active browser session.")
    saved = st.session_state.get("ulil_user_profile", DEFAULTS.copy())
    with st.form("ulil_profile_form"):
        display_name = st.text_input("Display name", saved.get("display_name", DEFAULTS["display_name"]))
        role = st.selectbox("Workspace role", ["Investor", "Research Analyst", "Portfolio Manager", "Trader", "Corporate Finance", "Student", "Other"],
                            index=["Investor", "Research Analyst", "Portfolio Manager", "Trader", "Corporate Finance", "Student", "Other"].index(saved.get("role", "Research Analyst")) if saved.get("role") in ["Investor", "Research Analyst", "Portfolio Manager", "Trader", "Corporate Finance", "Student", "Other"] else 1)
        a, b = st.columns(2)
        with a:
            currency_options = ["IDR", "USD", "EUR", "SGD", "AUD", "GBP", "JPY"]
            currency = st.selectbox("Base currency", currency_options, index=currency_options.index(saved.get("base_currency")) if saved.get("base_currency") in currency_options else 0)
            market_options = ["IDX", "US", "Global", "Asia-Pacific"]
            market = st.selectbox("Home market", market_options, index=market_options.index(saved.get("home_market")) if saved.get("home_market") in market_options else 0)
        with b:
            risk_options = ["Conservative", "Moderate", "Growth", "Aggressive"]
            risk = st.selectbox("Research risk profile", risk_options, index=risk_options.index(saved.get("risk_profile")) if saved.get("risk_profile") in risk_options else 1)
            format_options = ["International (1,234.56)", "European (1.234,56)"]
            number_format = st.selectbox("Number format", format_options, index=format_options.index(saved.get("number_format")) if saved.get("number_format") in format_options else 0)
        watchlist = st.text_area("Default watchlist symbols", saved.get("default_watchlist", DEFAULTS["default_watchlist"]))
        save = st.form_submit_button("SAVE SESSION PROFILE", type="primary")
    if save:
        try:
            st.session_state["ulil_user_profile"] = build_profile_payload({
                "display_name": display_name, "role": role, "base_currency": currency,
                "home_market": market, "risk_profile": risk,
                "default_watchlist": watchlist, "number_format": number_format,
            })
            st.success("Workspace profile updated for this session.")
        except ValueError as exc:
            st.error(str(exc))
    current = st.session_state.get("ulil_user_profile", saved)
    st.subheader("Active profile")
    st.json(current)
    st.download_button("EXPORT PROFILE JSON", json.dumps(current, indent=2).encode("utf-8"),
                       "ulil_terminal_profile.json", "application/json")
    st.caption("Preferences are session-scoped in this hosted build. They are not linked to a permanent identity or account database.")
