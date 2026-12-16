from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "streamlit_app" / "feature_acceptance_matrix.json"
REPORT_DIR = ROOT / "artifacts" / "feature-acceptance"
JUNIT = REPORT_DIR / "junit.xml"
REPORT = REPORT_DIR / "report.json"


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    features = matrix.get("features", [])
    if len(features) != 48:
        raise SystemExit(f"Expected exactly 48 feature records; found {len(features)}")

    ids = [str(item.get("id", "")).strip() for item in features]
    if any(not item for item in ids) or len(set(ids)) != 48:
        raise SystemExit("Feature IDs must be 48 unique, non-empty values")

    file_to_features: dict[str, set[str]] = defaultdict(set)
    for feature in features:
        paths = feature.get("test_files") or []
        if not paths:
            raise SystemExit(f"{feature['id']}: no acceptance test files mapped")
        for raw_path in paths:
            path = Path(raw_path)
            if path.is_absolute() or ".." in path.parts:
                raise SystemExit(f"{feature['id']}: unsafe test path {raw_path!r}")
            full_path = ROOT / path
            if not full_path.is_file():
                raise SystemExit(f"{feature['id']}: mapped test file does not exist: {raw_path}")
            file_to_features[raw_path].add(feature["id"])

    test_files = sorted(file_to_features)
    command = [
        sys.executable, "-m", "pytest", "--import-mode=importlib", "-q",
        f"--junitxml={JUNIT}", *test_files,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "streamlit_app") + os.pathsep + env.get("PYTHONPATH", "")
    started = time.monotonic()
    proc = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    duration = round(time.monotonic() - started, 3)

    # pytest may write absolute runner paths into JUnit XML while the
    # acceptance matrix stores repository-relative paths. Match by exact path
    # or a complete path suffix so valid test execution is not misreported as
    # 48 empty feature results.
    mapped_paths = set(file_to_features)
    file_results: dict[str, dict] = {}
    unmapped_testcases = 0
    if JUNIT.exists():
        root = ET.parse(JUNIT).getroot()
        suites = list(root.iter("testsuite")) if root.tag != "testsuite" else [root]
        for suite in suites:
            for case in suite.findall("testcase"):
                source = case.attrib.get("file", "")
                normalized = Path(source).as_posix() if source else ""
                if normalized.startswith("./"):
                    normalized = normalized[2:]
                matches = [
                    path for path in mapped_paths
                    if normalized and (normalized == path or normalized.endswith("/" + path))
                ]
                # pytest JUnit output may omit the "file" attribute entirely.
                # In that case, classname starts with the dotted test module path.
                # Convert each mapped repository path to its module spelling and
                # use a full module-prefix match (not a basename heuristic).
                if not matches and not normalized:
                    classname = case.attrib.get("classname", "")
                    matches = [
                        path for path in mapped_paths
                        if classname == Path(path).with_suffix("").as_posix().replace("/", ".")
                        or classname.startswith(
                            Path(path).with_suffix("").as_posix().replace("/", ".") + "."
                        )
                    ]
                if len(matches) != 1:
                    unmapped_testcases += 1
                    continue
                mapped_path = matches[0]
                item = file_results.setdefault(mapped_path, {
                    "tests": 0, "failures": 0, "errors": 0, "skipped": 0,
                })
                item["tests"] += 1
                item["failures"] += int(case.find("failure") is not None)
                item["errors"] += int(case.find("error") is not None)
                item["skipped"] += int(case.find("skipped") is not None)

    records = []
    for feature in features:
        per_file = []
        for path in feature["test_files"]:
            stats = file_results.get(path, {
                "tests": 0, "failures": 0, "errors": 0, "skipped": 0,
            })
            route_only = Path(path).name == "test_feature_navigation_routes.py"
            passed = (
                stats["tests"] > 0
                and stats["skipped"] == 0
                and stats["failures"] == 0
                and stats["errors"] == 0
            )
            per_file.append({"path": path, **stats, "passed": passed, "route_only": route_only})
        functional_files = [item for item in per_file if not item["route_only"]]
        route_files = [item for item in per_file if item["route_only"]]
        has_functional_tests = any(item["tests"] > 0 for item in functional_files)
        all_passed = bool(functional_files) and all(item["passed"] for item in functional_files)
        records.append({
            "feature_id": feature["id"],
            "group": feature.get("group", "unclassified"),
            "status": "passed" if proc.returncode == 0 and all_passed else "failed",
            "test_files": per_file,
            "functional_tests_collected": sum(item["tests"] for item in functional_files),
            "route_tests_collected": sum(item["tests"] for item in route_files),
            "tests_collected": sum(item["tests"] for item in per_file),
        })

    passed_features = sum(item["status"] == "passed" for item in records)
    summary = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "commit": os.environ.get("GITHUB_SHA", "local"),
        "branch": os.environ.get("GITHUB_REF_NAME", "local"),
        "command": command,
        "duration_seconds": duration,
        "pytest_exit_code": proc.returncode,
        "feature_total": len(records),
        "feature_passed": passed_features,
        "feature_failed": len(records) - passed_features,
        "test_files_total": len(test_files),
        "junit_testcases_unmapped": unmapped_testcases,
        "test_files_with_collected_tests": sum(
            1 for path in test_files if file_results.get(path, {}).get("tests", 0) > 0
        ),
        "features": records,
        "stdout_tail": proc.stdout[-12000:],
        "stderr_tail": proc.stderr[-12000:],
        "verification_note": (
            "This report proves mapped test execution only. It does not certify production "
            "deployment, native desktop parity, or an end-to-end workflow where the mapped "
            "tests are unit-level."
        ),
    }
    REPORT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "feature_total": len(records),
        "feature_passed": passed_features,
        "feature_failed": len(records) - passed_features,
        "test_files_total": len(test_files),
        "report": str(REPORT.relative_to(ROOT)),
        "pytest_exit_code": proc.returncode,
    }, indent=2))
    if proc.stdout:
        print(proc.stdout[-12000:])
    if proc.stderr:
        print(proc.stderr[-12000:], file=sys.stderr)
    return 0 if proc.returncode == 0 and passed_features == 48 and unmapped_testcases == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
