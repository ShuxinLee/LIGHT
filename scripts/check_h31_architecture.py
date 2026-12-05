"""Exclusive pre-fixture H31 registration and software-only validation."""

from __future__ import annotations

import argparse
import ast
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_h30_architecture import digest, save_new, stamp, workspace_path


def prepare(settings_path: Path) -> dict[str, Any]:
    started = time.monotonic()
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    if any(cfg[k] for k in ("simulation_authorized", "policy_training_authorized", "formal_authorized")):
        raise ValueError("architecture check does not authorize traffic")
    files = [workspace_path(cfg[k]) for k in ("model", "tests", "protocol")]
    files += [settings_path, Path(__file__).resolve(), ROOT / "scripts/check_h30_architecture.py"]
    files += list(settings_path.parent.glob("*.md"))
    files += [workspace_path(p) for p in cfg["reference_inputs"] + cfg["protected_registrations"]]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))}
    protected: dict[str, bool] = {}
    for ref in cfg["protected_registrations"]:
        old = json.loads(workspace_path(ref).read_text())
        for name, h in {**old["hashes"], **old.get("library_hashes", {})}.items():
            path = Path(name) if Path(name).is_absolute() else workspace_path(name)
            protected[f"{ref}:{name}"] = digest(path) == h
    modules = [importlib.import_module(name) for name in (
        "numpy", "torch", "scipy", "scipy.optimize._lbfgsb_py", "scipy.optimize._slsqp_py")]
    libraries = {m.__file__: digest(Path(m.__file__)) for m in modules}
    versions = {m.__name__: getattr(m, "__version__", "not_exported") for m in modules[:3]}
    forbidden = {"setRoute", "rerouteTraveltime", "rerouteEffort", "changeTarget", "setSpeed",
                 "setAcceleration", "changeLane", "saveState", "loadState", "simulationStep"}
    tree = ast.parse(workspace_path(cfg["model"]).read_text())
    forbidden_calls = [n.func.attr for n in ast.walk(tree)
                       if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and n.func.attr in forbidden]
    out = workspace_path(cfg["output_root"])
    out.mkdir(parents=True, exist_ok=False)
    reg = {"stage": cfg["stage"], "registered_utc": stamp(), "settings": cfg,
           "hashes": hashes, "library_hashes": libraries, "versions": versions,
           "protected_checks": protected, "forbidden_calls": forbidden_calls,
           "scope": "SOFTWARE_ONLY_NOT_TRAFFIC_OR_SAFETY_CERTIFICATION"}
    save_new(out / "registration.json", reg)
    result: dict[str, Any] = {"registered_utc": reg["registered_utc"], "stage": cfg["stage"],
                             "simulation_started": False, "traffic_policy_training_started": False,
                             "physical_safety_verified": False, "control_gain_verified": False,
                             "protected_hash_checks": len(protected), "versions": versions}
    if not all(protected.values()) or forbidden_calls:
        result.update(status="FAIL_PRECONDITION", reason="protected input or source guard failed")
    else:
        run = subprocess.run([sys.executable, "-m", "unittest", cfg["test_module"], "-v"],
                             cwd=ROOT, text=True, capture_output=True, timeout=cfg["runner_timeout_seconds"])
        log = run.stdout + run.stderr
        with (out / "software_tests.log").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(log)
        count = re.search(r"Ran (\d+) tests", log)
        unchanged = all(digest(workspace_path(p)) == h for p, h in hashes.items())
        libraries_unchanged = all(digest(Path(p)) == h for p, h in libraries.items())
        result.update(status="SOFTWARE_ONLY_PASS" if run.returncode == 0 and unchanged and libraries_unchanged else "FAIL",
                      software_test_count=int(count.group(1)) if count else None,
                      test_returncode=run.returncode, input_hashes_unchanged=unchanged,
                      library_hashes_unchanged=libraries_unchanged,
                      fixture_optimizer_is_not_traffic_training=True)
    result.update(finished_utc=stamp(), wall_seconds=time.monotonic() - started)
    save_new(out / "decision.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.add_argument("--settings", default="experiments/h31-reference-constrained-variational/settings_architecture_v1.json")
    args = parser.parse_args()
    result = prepare(workspace_path(args.settings))
    print(json.dumps(result, sort_keys=True))
    if result["status"] != "SOFTWARE_ONLY_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
