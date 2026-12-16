import os
import re
import time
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

        # Verify the code actually serving the public URL, not merely the CI checkout.
        expected_sha = os.environ.get("EXPECTED_BUILD_SHA", "").strip().lower()
        build_match = None
        deadline = time.monotonic() + int(os.environ.get("DEPLOYMENT_WAIT_SECONDS", "240"))
        while True:
            body_text = app_frame.locator("body").inner_text()
            build_match = re.search(r"BUILD SHA\\s+([0-9a-f]{40})", body_text, re.IGNORECASE)
            if build_match and (not expected_sha or build_match.group(1).lower() == expected_sha):
                break
            if time.monotonic() >= deadline:
                observed = build_match.group(1) if build_match else "missing"
                raise AssertionError(
                    "Public deployment build SHA mismatch: "
                    f"expected={expected_sha or 'any 40-char SHA'}, observed={observed}. "
                    "The public app may still be serving an older build or has no Git metadata."
                )
            page.wait_for_timeout(10000)
            response = page.reload(wait_until="domcontentloaded", timeout=TIMEOUT_MS)
            if response is None or response.status >= 400:
                raise AssertionError(f"Public app reload failed: HTTP {response.status if response else 'no response'}")
            page.wait_for_timeout(5000)
            app_frame = next((
                frame for frame in page.frames
                if "ULIL FINANCIAL INTELLIGENCE TERMINAL" in frame.locator("body").inner_text(timeout=5000)
            ), None)
            if app_frame is None:
                raise AssertionError("ULIL app shell disappeared while waiting for the expected deployment SHA")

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

        checked_workspaces = []
        try:
            # Exercise several independently routed feature areas through the real
            # Streamlit navigation widgets. Each change causes a server rerun.
            scenarios = [
                ("Research & Intelligence", "Equity Research"),
                ("AI & Quant Research", "Quant Research"),
                ("Portfolio & Risk", "Portfolio Analytics"),
                ("Crypto & Digital Assets", "Crypto & Digital Assets"),
                ("Data & Workspace", "Data Mapping Studio"),
            ]
            for group_name, workspace_name in scenarios:
                if group_picker.input_value() != group_name:
                    previous_workspace = workspace_picker.input_value()
                    group_picker.click()
                    app_frame.get_by_role("option", name=group_name, exact=True).click()
                    # Streamlit reruns the script and selects the first workspace
                    # in the new group. Wait for that dependent control to change;
                    # group defaults are derived from module ordering, not assumed.
                    expect(group_picker).to_have_value(group_name, timeout=TIMEOUT_MS)
                    expect(workspace_picker).not_to_have_value(previous_workspace, timeout=TIMEOUT_MS)
                workspace_picker.click()
                app_frame.get_by_role("option", name=workspace_name, exact=True).click()
                expect(workspace_picker).to_have_value(workspace_name, timeout=TIMEOUT_MS)
                page.wait_for_timeout(1400)

                body = root.inner_text()
                if "Workspace route is not registered." in body:
                    raise AssertionError(f"{workspace_name} fell through to the unregistered route handler")
                if app_frame.locator('[data-testid="stException"]').count():
                    raise AssertionError(f"Streamlit rendered an uncaught exception on {workspace_name}")
                if re.search(r"ModuleNotFoundError|ImportError|KeyError:", body):
                    raise AssertionError(f"Public app exposed a Python import/runtime error on {workspace_name}")
                checked_workspaces.append(workspace_name)

            print(
                f"PASS public HTTP {response.status}; deployed SHA={build_match.group(1)}; app shell in {app_frame.url}; "
                f"five real workspace routes interacted without uncaught Streamlit exceptions. "
                f"Initial={initial}; checked={checked_workspaces}"
            )
        finally:
            # Preserve browser evidence even when an interaction assertion fails.
            page.screenshot(path="ulil-terminal-public-e2e.png", full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
