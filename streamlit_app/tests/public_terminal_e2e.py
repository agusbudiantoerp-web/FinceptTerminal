from __future__ import annotations

import ast
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

BASE_URL = os.environ.get(
    "ULIL_TERMINAL_URL", "https://ulilabsyorterminal.streamlit.app/"
).rstrip("/")
TIMEOUT_MS = int(os.environ.get("E2E_TIMEOUT_MS", "180000"))
ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "ulil-terminal-public-e2e.json"


def load_feature_workspace_map() -> dict[str, list[str]]:
    """Load the same 48 upstream-to-web route mappings used by the parity audit."""
    source = ROOT / "streamlit_app" / "parity.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    routes = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == "WEB_ROUTES" for target in node.targets):
            routes = ast.literal_eval(node.value)
            break
    if not isinstance(routes, dict) or len(routes) != 48:
        raise AssertionError(f"Expected 48 WEB_ROUTES entries; found {len(routes) if routes else 0}")

    workspace_features: dict[str, list[str]] = defaultdict(list)
    for feature_id, route_label in routes.items():
        for workspace in (part.strip() for part in str(route_label).split("·")):
            if workspace:
                workspace_features[workspace].append(str(feature_id))
    return dict(workspace_features)


def read_open_options(frame, picker) -> list[str]:
    """Read the open Streamlit selectbox options in one DOM snapshot.

    Avoid iterating Playwright Locator objects: Streamlit can replace or
    virtualize option nodes between per-element calls, leaving stale nth()
    locators that wait until the full browser timeout.
    """
    options_locator = frame.get_by_role("option")
    # Streamlit's selectbox can be below the fold or retain focus after a
    # rerun. A click is normally sufficient; use the keyboard fallback when
    # the menu did not open instead of waiting for the full E2E timeout.
    picker.scroll_into_view_if_needed()
    picker.click()
    try:
        expect(options_locator.first).to_be_visible(timeout=min(TIMEOUT_MS, 10000))
    except Exception:
        picker.press("ArrowDown")
        expect(options_locator.first).to_be_visible(timeout=min(TIMEOUT_MS, 20000))
    # Streamlit virtualizes long selectbox menus. A single DOM snapshot only
    # returns the currently rendered window, so walk the listbox to its bottom
    # and accumulate each rendered option before closing the menu.
    options = []
    previous_signature = None
    stagnant_rounds = 0
    for _ in range(250):
        # Streamlit/BaseWeb versions differ in whether the popup exposes a
        # semantic [role=listbox]. Find the actual scrollable ancestor of the
        # rendered option instead of depending on that optional ARIA wrapper.
        snapshot = options_locator.evaluate_all(
            """nodes => {
                const visibleNodes = nodes.filter(node => node.getClientRects().length > 0);
                const visible = visibleNodes
                    .map(node => (node.innerText || node.textContent || "").trim())
                    .filter(Boolean);
                let scrollable = visibleNodes[0] || null;
                while (scrollable && scrollable !== document.body) {
                    const style = getComputedStyle(scrollable);
                    if (scrollable.scrollHeight > scrollable.clientHeight + 2 &&
                        /(auto|scroll)/.test(style.overflowY)) break;
                    scrollable = scrollable.parentElement;
                }
                if (!scrollable || scrollable === document.body) {
                    scrollable = visibleNodes[0]?.closest('[data-baseweb="menu"]') || null;
                }
                if (!scrollable) return { visible, atBottom: true, scrolled: false };
                const atBottom = scrollable.scrollTop + scrollable.clientHeight >= scrollable.scrollHeight - 2;
                if (!atBottom) {
                    scrollable.scrollTop = Math.min(
                        scrollable.scrollTop + Math.max(scrollable.clientHeight * 0.8, 200),
                        scrollable.scrollHeight
                    );
                }
                return { visible, atBottom, scrolled: !atBottom };
            }"""
        )
        options.extend(snapshot["visible"])
        signature = tuple(dict.fromkeys(options))
        if signature == previous_signature:
            stagnant_rounds += 1
        else:
            stagnant_rounds = 0
            previous_signature = signature
        if snapshot["atBottom"] and stagnant_rounds >= 2:
            break
        if not snapshot["scrolled"] and snapshot["atBottom"]:
            break
        frame.wait_for_timeout(80)
    picker.press("Escape")
    return list(dict.fromkeys(options))


def select_option_by_search(frame, picker, option_name: str) -> None:
    """Select a Streamlit option by filtering the combobox, not stale virtualized rows."""
    picker.scroll_into_view_if_needed()
    picker.click()
    # Streamlit selectboxes expose a searchable combobox. Typing the exact label
    # brings the target into the rendered option window even for long menus.
    try:
        picker.fill(option_name, timeout=10000)
    except Exception:
        picker.press_sequentially(option_name, delay=25)
    option = frame.get_by_role("option", name=option_name, exact=True)
    expect(option).to_be_visible(timeout=20000)
    option.click(timeout=20000)
    expect(picker).to_have_value(option_name, timeout=TIMEOUT_MS)


def main():
    console_errors = []
    failed_requests = []
    evidence = {
        "public_url": BASE_URL,
        "expected_build_sha": os.environ.get("EXPECTED_BUILD_SHA", "").strip().lower(),
        "deployed_build_sha": None,
        "http_status": None,
        "features_total": 48,
        "features_checked": [],
        "workspace_routes_checked": [],
        "failures": [],
    }
    workspace_features = load_feature_workspace_map()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.set_default_timeout(TIMEOUT_MS)
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("requestfailed", lambda req: failed_requests.append(f"{req.method} {req.url}: {req.failure}"))
        response = page.goto(BASE_URL, wait_until="domcontentloaded", timeout=TIMEOUT_MS)
        if response is None or response.status >= 400:
            raise AssertionError(f"Public app returned HTTP {response.status if response else 'no response'}")
        evidence["http_status"] = response.status

        def find_app_frame():
            page.wait_for_timeout(5000)
            for frame in page.frames:
                try:
                    body_text = frame.locator("body").inner_text(timeout=5000)
                except Exception:
                    continue
                if "ULIL FINANCIAL INTELLIGENCE TERMINAL" in body_text:
                    return frame
            return None

        app_frame = find_app_frame()
        if app_frame is None:
            page.screenshot(path="ulil-terminal-public-e2e.png", full_page=True)
            raise AssertionError(
                "Public URL responded but the ULIL app shell was not rendered in any browser frame. "
                f"title={page.title()!r}; console_errors={console_errors[-20:]!r}; "
                f"failed_requests={failed_requests[-20:]!r}"
            )

        # Compare the commit reported by the running app with the latest branch SHA.
        expected_sha = evidence["expected_build_sha"]
        build_match = None
        deadline = time.monotonic() + int(os.environ.get("DEPLOYMENT_WAIT_SECONDS", "240"))
        while True:
            body_text = app_frame.locator("body").inner_text()
            build_match = re.search(r"BUILD SHA\s+([0-9a-f]{40})", body_text, re.IGNORECASE)
            if build_match and (not expected_sha or build_match.group(1).lower() == expected_sha):
                break
            if time.monotonic() >= deadline:
                observed = build_match.group(1).lower() if build_match else "missing"
                evidence["deployment_sha_match"] = False
                evidence["deployment_error"] = (
                    "Public deployment build SHA mismatch: "
                    f"expected={expected_sha or 'any 40-char SHA'}, observed={observed}. "
                    "Check the Streamlit Cloud app's repository, branch, and entrypoint settings."
                )
                evidence["public_body_at_deployment_check"] = body_text[:12000]
                page.screenshot(path="ulil-terminal-public-e2e.png", full_page=True)
                break
            page.wait_for_timeout(10000)
            response = page.reload(wait_until="domcontentloaded", timeout=TIMEOUT_MS)
            if response is None or response.status >= 400:
                raise AssertionError(f"Public app reload failed: HTTP {response.status if response else 'no response'}")
            app_frame = find_app_frame()
            if app_frame is None:
                raise AssertionError("ULIL app shell disappeared while waiting for the expected deployment SHA")

        deployed_sha = build_match.group(1).lower() if build_match else None
        evidence["deployed_build_sha"] = deployed_sha
        evidence.setdefault("deployment_sha_match", bool(
            deployed_sha and (not expected_sha or deployed_sha == expected_sha)
        ))

        root = app_frame.locator("body")
        expect(root.get_by_text("ULIL FINANCIAL INTELLIGENCE TERMINAL", exact=True)).to_be_visible(timeout=TIMEOUT_MS)
        expect(root.get_by_text("WORKSPACE NAVIGATION", exact=True)).to_be_visible(timeout=TIMEOUT_MS)
        group_picker = app_frame.get_by_role("combobox", name="MODULE GROUP")
        # Streamlit can temporarily retain a previous combobox during reruns.
        # Use the last rendered SELECT WORKSPACE control to avoid strict-mode
        # failures when the DOM briefly contains both old and current inputs.
        workspace_picker = app_frame.get_by_role("combobox", name="SELECT WORKSPACE").last
        expect(group_picker).to_be_visible(timeout=TIMEOUT_MS)
        expect(workspace_picker).to_be_visible(timeout=TIMEOUT_MS)

        # Discover the actual runtime group/workspace options instead of assuming
        # a default ordering or inventing a group assignment from route labels.
        group_names = read_open_options(app_frame, group_picker)
        workspace_to_group = {}
        for group_name in group_names:
            if group_picker.input_value() != group_name:
                group_picker.click()
                select_option_by_search(app_frame, group_picker, group_name)
                page.wait_for_timeout(500)
            for workspace_name in read_open_options(app_frame, workspace_picker):
                workspace_to_group[workspace_name] = group_name

        missing_workspaces = sorted(set(workspace_features) - set(workspace_to_group))
        evidence["workspace_options_seen"] = sorted(workspace_to_group)
        evidence["missing_workspaces"] = missing_workspaces

        checked_routes = []
        checked_features = set()
        try:
            # A stale deployment can legitimately expose an older menu. Report the
            # deployment SHA as the primary failure instead of misclassifying old
            # menu labels as missing routes in the current branch.
            # Some Streamlit Cloud runtimes omit both the Git checkout metadata
            # and commit environment variables. A missing SHA is therefore
            # recorded as unverified, not treated as proof of a stale deployment.
            # An explicitly exposed, different SHA remains a hard failure.
            if deployed_sha and expected_sha and deployed_sha != expected_sha:
                raise AssertionError(evidence.get(
                    "deployment_error",
                    f"Public deployment SHA {deployed_sha} does not match expected {expected_sha}.",
                ))
            if missing_workspaces:
                raise AssertionError(
                    "Public app menu does not expose all route labels in the checked-out branch: "
                    f"{missing_workspaces}"
                )

            # Visit every unique workspace referenced by the 48-feature audit map.
            # Shared workspaces are exercised once and linked to each feature ID.
            for workspace_name, feature_ids in workspace_features.items():
                group_name = workspace_to_group[workspace_name]
                if group_picker.input_value() != group_name:
                    group_picker.click()
                    select_option_by_search(app_frame, group_picker, group_name)
                    page.wait_for_timeout(500)

                if workspace_picker.input_value() != workspace_name:
                    workspace_picker.click()
                    select_option_by_search(app_frame, workspace_picker, workspace_name)
                    page.wait_for_timeout(1000)

                body = root.inner_text()
                if "Workspace route is not registered." in body:
                    raise AssertionError(f"{workspace_name} fell through to the unregistered route handler")
                if app_frame.locator('[data-testid="stException"]').count():
                    raise AssertionError(f"Streamlit rendered an uncaught exception on {workspace_name}")
                if re.search(r"ModuleNotFoundError|ImportError|KeyError:|Traceback \(most recent call last\)", body):
                    raise AssertionError(f"Public app exposed a Python import/runtime error on {workspace_name}")
                if re.search(r"module failed to load|failed to load module", body, re.IGNORECASE):
                    raise AssertionError(f"Public app displayed a module-load failure on {workspace_name}")

                checked_routes.append({"workspace": workspace_name, "group": group_name, "feature_ids": feature_ids})
                checked_features.update(feature_ids)

            if len(checked_features) != 48:
                raise AssertionError(
                    f"Expected browser evidence for 48 feature IDs; checked {len(checked_features)}: "
                    f"{sorted(checked_features)}"
                )
            evidence["features_checked"] = sorted(checked_features)
            evidence["workspace_routes_checked"] = checked_routes
            evidence["console_errors"] = console_errors[-50:]
            evidence["failed_requests"] = failed_requests[-50:]
            print(
                f"Public HTTP {response.status}; deployed SHA={deployed_sha or 'not exposed'}; "
                f"{len(checked_routes)} workspace routes exercised; "
                f"{len(checked_features)}/48 mapped feature IDs covered."
            )
            if not deployed_sha:
                evidence["deployment_sha_verification"] = "unavailable_from_public_runtime"
            elif expected_sha and deployed_sha != expected_sha:
                raise AssertionError(
                    f"Public deployment SHA {deployed_sha} does not match expected {expected_sha}."
                )
            else:
                evidence["deployment_sha_verification"] = "matched"
        except Exception as exc:
            evidence["failures"].append(str(exc))
            evidence["console_errors"] = console_errors[-50:]
            evidence["failed_requests"] = failed_requests[-50:]
            raise
        finally:
            EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            page.screenshot(path="ulil-terminal-public-e2e.png", full_page=True)
            browser.close()


if __name__ == "__main__":
    main()
