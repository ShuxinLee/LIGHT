"""Prepare one H30 software-only audit; no traffic runner or simulation flag."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def workspace_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(ROOT):
        raise ValueError("configuration must use workspace-relative paths")
    return path


def save_new(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write("\n")


def source_guard(path: Path) -> dict[str, Any]:
    forbidden = {"setRoute", "setRouteID", "rerouteTraveltime", "rerouteEffort",
                 "changeTarget", "setSpeed", "setAcceleration", "slowDown", "changeLane"}
    failures = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in forbidden:
            failures.append({"line": node.lineno, "call": node.func.attr})
    return {"passed": not failures, "failures": failures,
            "scope": "new_software_prototype_only_not_physical_runtime"}


def prepare(settings_path: Path) -> dict[str, Any]:
    start = time.monotonic()
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    if any(cfg[key] for key in ("simulation_authorized", "long_training_authorized", "formal_authorized")):
        raise ValueError("this preparation cannot authorize traffic")
    root = workspace_path(cfg["output_root"])
    protected_path = workspace_path(cfg["protected_registration"])
    protected = json.loads(protected_path.read_text(encoding="utf-8"))
    original_checks = [{"path": path, "passed": digest(workspace_path(path)) == expected}
                       for path, expected in protected["hashes"].items()]
    library_checks = [{"path": path, "passed": digest(Path(path)) == expected}
                      for path, expected in protected["library_hashes"].items()]
    experiment = workspace_path(cfg["protocol"]).parent
    sources = [workspace_path(cfg["module"]), ROOT / "tests/test_h30_reference_pareto_dynamics.py",
               Path(__file__).resolve(), settings_path]
    sources += list(experiment.glob("*.md"))
    sources += [workspace_path(path) for path in cfg["reference_inputs"]]
    sources.append(protected_path)
    paths = sorted(set(sources))
    before = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    guard = source_guard(workspace_path(cfg["module"]))
    root.mkdir(parents=True, exist_ok=False)
    registration = {"registered_utc": stamp(), "stage": cfg["stage"], "settings": cfg,
                    "hashes": before, "protected_h29_checks": original_checks,
                    "protected_library_checks": library_checks, "source_guard": guard,
                    "scope": "SOFTWARE_ONLY_NOT_CONTROL_VALIDATION"}
    save_new(root / "registration.json", registration)
    preflight = (all(row["passed"] for row in original_checks + library_checks) and guard["passed"])
    result: dict[str, Any] = {"stage": cfg["stage"], "registered_utc": registration["registered_utc"],
                              "simulation_launched": False, "policy_training_launched": False,
                              "physical_safety_verified": False, "control_gain_verified": False,
                              "protected_original_checks": len(original_checks),
                              "protected_library_checks": len(library_checks)}
    if not preflight:
        result.update(status="FAIL_PRECONDITION", reason="source or protected hash mismatch")
    else:
        completed = subprocess.run([sys.executable, "-m", "unittest", cfg["test_module"], "-v"],
                                   cwd=ROOT, capture_output=True, text=True,
                                   timeout=cfg["runner_timeout_seconds"])
        with (root / "software_tests.log").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(completed.stdout + completed.stderr)
        after = {str(path.relative_to(ROOT)): digest(path) for path in paths}
        unchanged = before == after
        count = re.search(r"Ran (\d+) tests", completed.stdout + completed.stderr)
        result.update(status="SOFTWARE_ONLY_PASS" if completed.returncode == 0 and unchanged else "FAIL",
                      software_test_count=int(count.group(1)) if count else None,
                      software_returncode=completed.returncode, registered_hashes_unchanged=unchanged)
    result.update(finished_utc=stamp(), wall_seconds=time.monotonic() - start)
    save_new(root / "decision.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.add_argument("--settings", default="experiments/h30-reference-pareto-dynamics/settings_architecture_v1.json")
    args = parser.parse_args()
    result = prepare(workspace_path(args.settings))
    print(json.dumps(result, sort_keys=True))
    if result["status"] != "SOFTWARE_ONLY_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
