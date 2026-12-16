import os
import re
import sys
from playwright.sync_api import sync_playwright, expect

BASE_URL = os.environ.get("ULIL_TERMINAL_URL", "https://ulilabsyorterminal.streamlit.app/").rstrip("/")
TIMEOUT_MS = int(os.environ.get("E2E_TIMEOUT_MS", "90000"))

def main():
    failures = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.set_default_timeout(TIMEOUT_MS)
        response = page.goto(BASE_URL, wait_until="domcontentloaded", timeout=TIMEOUT_MS)
        if response is None or response.status >= 400:
            raise AssertionError(f"Public app returned HTTP {response.status if response else 'no response'}")
        expect(page.get_by_text("ULIL FINANCIAL INTELLIGENCE TERMINAL", exact=True)).to_be_visible(timeout=TIMEOUT_MS)
        expect(page.get_by_text("WORKSPACE NAVIGATION", exact=True)).to_be_visible(timeout=TIMEOUT_MS)
        combos = page.get_by_role("combobox")
        expect(combos).to_have_count(2, timeout=TIMEOUT_MS)
        initial = combos.nth(1).input_value()
        if initial != "Advanced Market Monitor":
            raise AssertionError(f"Unexpected initial workspace: {initial!r}")
        # Exercise the real Streamlit group and workspace controls.
        combos.nth(0).click()
        page.get_by_role("option", name="Research & Intelligence", exact=True).click()
        expect(combos.nth(1)).to_have_value("Global Market Intelligence", timeout=TIMEOUT_MS)
        combos.nth(1).click()
        page.get_by_role("option", name="Equity Research", exact=True).click()
        expect(combos.nth(1)).to_have_value("Equity Research", timeout=TIMEOUT_MS)
        page.wait_for_timeout(1800)
        body = page.locator("body").inner_text()
        if "Workspace route is not registered." in body:
            raise AssertionError("Selected workspace fell through to the unregistered route handler")
        if page.locator('[data-testid="stException"]').count():
            raise AssertionError("Streamlit rendered an uncaught exception on Equity Research")
        if re.search(r"ModuleNotFoundError|ImportError|KeyError:", body):
            raise AssertionError("Public app exposed a Python import/runtime error")
        page.screenshot(path="ulil-terminal-public-e2e.png", full_page=True)
        print(f"PASS public HTTP {response.status}; terminal shell visible; group navigation; workspace selection; no uncaught Streamlit exception. Initial={initial}; final=Equity Research")
        browser.close()

if __name__ == "__main__":
    main()
