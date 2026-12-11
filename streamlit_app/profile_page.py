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
            currency = st.selectbox("Base currency", ["IDR", "USD", "EUR", "SGD", "AUD", "GBP", "JPY"])
            market = st.selectbox("Home market", ["IDX", "US", "Global", "Asia-Pacific"])
        with b:
            risk = st.selectbox("Research risk profile", ["Conservative", "Moderate", "Growth", "Aggressive"])
            number_format = st.selectbox("Number format", ["International (1,234.56)", "European (1.234,56)"])
        watchlist = st.text_area("Default watchlist symbols", saved.get("default_watchlist", DEFAULTS["default_watchlist"]))
        save = st.form_submit_button("SAVE SESSION PROFILE", type="primary")
    if save:
        st.session_state["ulil_user_profile"] = {
            "display_name": display_name.strip() or DEFAULTS["display_name"],
            "role": role, "base_currency": currency, "home_market": market,
            "risk_profile": risk, "default_watchlist": watchlist,
            "number_format": number_format,
        }
        st.success("Workspace profile updated for this session.")
    current = st.session_state.get("ulil_user_profile", saved)
    st.subheader("Active profile")
    st.json(current)
    st.download_button("EXPORT PROFILE JSON", json.dumps(current, indent=2).encode("utf-8"),
                       "ulil_terminal_profile.json", "application/json")
    st.caption("Preferences are session-scoped in this hosted build. They are not linked to a permanent identity or account database.")
