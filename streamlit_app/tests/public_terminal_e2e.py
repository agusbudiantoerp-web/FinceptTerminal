import os
import re
from playwright.sync_api import sync_playwright, expect

BASE_URL = os.environ.get("ULIL_TERMINAL_URL", "https://ulilabsyorterminal.streamlit.app/").rstrip("/")
TIMEOUT_MS = int(os.environ.get("E2E_TIMEOUT_MS", "90000"))


def main():
    console_errors = []
    failed_requests = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.set_default_timeout(TIMEOUT_MS)
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("requestfailed", lambda req: failed_requests.append(f"{req.method} {req.url}: {req.failure}"))
        response = page.goto(BASE_URL, wait_until="domcontentloaded", timeout=TIMEOUT_MS)
        if response is None or response.status >= 400:
            raise AssertionError(f"Public app returned HTTP {response.status if response else 'no response'}")

        # Streamlit Community Cloud can host the app inside an iframe. Inspect every
        # frame instead of assuming that app widgets live in the top-level document.
        page.wait_for_timeout(5000)
        frames = []
        app_frame = None
        for frame in page.frames:
            try:
                body_text = frame.locator("body").inner_text(timeout=5000)
            except Exception as exc:
                body_text = f"<body unavailable: {exc}>"
            frames.append({"url": frame.url, "text": body_text[:1600]})
            if "ULIL FINANCIAL INTELLIGENCE TERMINAL" in body_text:
                app_frame = frame

        if app_frame is None:
            page.screenshot(path="ulil-terminal-public-e2e.png", full_page=True)
            raise AssertionError(
                "Public URL responded but the ULIL app shell was not rendered in any browser frame. "
                f"title={page.title()!r}; frames={frames!r}; "
                f"console_errors={console_errors[-20:]!r}; failed_requests={failed_requests[-20:]!r}"
            )

        root = app_frame.locator("body")
        expect(root.get_by_text("ULIL FINANCIAL INTELLIGENCE TERMINAL", exact=True)).to_be_visible(timeout=TIMEOUT_MS)
        expect(root.get_by_text("WORKSPACE NAVIGATION", exact=True)).to_be_visible(timeout=TIMEOUT_MS)

        # The active workspace itself renders additional selectboxes (for example,
        # instrument and chart range). Target the two navigation controls by their
        # accessible labels instead of assuming there are only two comboboxes.
        group_picker = app_frame.get_by_role("combobox", name="MODULE GROUP")
        workspace_picker = app_frame.get_by_role("combobox", name="SELECT WORKSPACE")
        expect(group_picker).to_be_visible(timeout=TIMEOUT_MS)
        expect(workspace_picker).to_be_visible(timeout=TIMEOUT_MS)
        initial = workspace_picker.input_value()
        if initial != "Advanced Market Monitor":
            raise AssertionError(f"Unexpected initial workspace: {initial!r}")

        try:
            group_picker.click()
            app_frame.get_by_role("option", name="Research & Intelligence", exact=True).click()
            expect(workspace_picker).to_have_value("News & Market Intelligence", timeout=TIMEOUT_MS)
            workspace_picker.click()
            app_frame.get_by_role("option", name="Equity Research", exact=True).click()
            expect(workspace_picker).to_have_value("Equity Research", timeout=TIMEOUT_MS)
            page.wait_for_timeout(1800)

            body = root.inner_text()
            if "Workspace route is not registered." in body:
                raise AssertionError("Selected workspace fell through to the unregistered route handler")
            if app_frame.locator('[data-testid="stException"]').count():
                raise AssertionError("Streamlit rendered an uncaught exception on Equity Research")
            if re.search(r"ModuleNotFoundError|ImportError|KeyError:", body):
                raise AssertionError("Public app exposed a Python import/runtime error")

            print(
                f"PASS public HTTP {response.status}; app shell in {app_frame.url}; "
                f"group navigation; workspace selection; no uncaught Streamlit exception. "
                f"Initial={initial}; final=Equity Research"
            )
        finally:
            # Preserve browser evidence even when an interaction assertion fails.
            page.screenshot(path="ulil-terminal-public-e2e.png", full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
