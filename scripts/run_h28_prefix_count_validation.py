"""Frozen H28 neutral measurement, one calibration and fresh causal count test."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h27_service_clock_collection as capture

SELF = Path(__file__).resolve()
SETTINGS = ROOT / "experiments/h28-shared-startup-prefix-count/settings_v1.json"
BASE_SETTINGS = json.loads(SETTINGS.read_text(encoding="utf-8"))
capture.SELF = SELF
capture.base.SETTINGS = SETTINGS
capture.base.name = lambda stage, method, seed: f"h28_{stage}_{method}_s{seed}"


def configure(stage: str) -> None:
    cfg = dict(BASE_SETTINGS)
    cfg["collection_seeds"] = cfg.get(stage + "_seeds", [cfg["smoke_seed"]])
    capture.base.settings = lambda: cfg


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(stage: str) -> dict[str, Any]:
    if stage in ("calibration", "holdout"):
        smoke = load(capture.base.out("smoke") / "decision.json")
        if not smoke["passed"]:
            raise RuntimeError("smoke must pass")
        capture.base.assert_hashes(load(capture.base.out("smoke") / "registration.json"))
    if stage == "holdout":
        fit = load(capture.base.out("calibration") / "fit/decision.json")
        if not fit["passed"] or not fit["independently_audited"]:
            raise RuntimeError("one frozen independent calibration audit must pass")
        profile = ROOT / BASE_SETTINGS["profile"]
        if capture.base.digest(profile) != fit["profile_file_sha256"]:
            raise RuntimeError("calibration profile changed")
    registration = capture.prepare(stage)
    paths = [ROOT / "scripts/run_h27_service_clock_collection.py",
        ROOT / "utils/traffic/shared_startup_prefix_count.py",
        ROOT / "scripts/analyze_h28_prefix_count.py", ROOT / "scripts/audit_h28_prefix_count_independent.py",
        ROOT / "tests/test_h28_prefix_count.py"]
    if stage == "holdout":
        paths += [ROOT / BASE_SETTINGS["profile"], capture.base.out("calibration") / "fit/decision.json"]
    registration["hashes"].update({p.relative_to(ROOT).as_posix(): capture.base.digest(p) for p in paths})
    registration.update(experiment="H28_SHARED_STARTUP_PREFIX_COUNT_V1",
        hypothesis="three follower-style headways improve causal initial-prefix counts over one headway",
        parameter_fitting_authorized=stage == "calibration", fit_budget=1,
        behavior_correction_authorized=False, predictions_affect_control=False)
    capture.base.save(capture.base.out(stage) / "registration.json", registration)
    return registration


def child(stage: str, alias: str) -> None:
    from utils.traffic.shared_startup_prefix_count import PrefixCountDiagnostics
    import utils.traffic.service_parameter_validation as diagnostics
    profile = (BASE_SETTINGS["smoke_fixture_profile"] if stage == "smoke" else
               load(ROOT / BASE_SETTINGS["profile"]) if stage == "holdout" else None)

    class Observation(PrefixCountDiagnostics):
        def __init__(self, live: Any, directory: Path) -> None:
            super().__init__(live, directory, profile)

    original = diagnostics.ParameterDiagnostics
    diagnostics.ParameterDiagnostics = Observation
    try:
        capture.base.child(stage, alias)
    finally:
        diagnostics.ParameterDiagnostics = original


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "calibration", "holdout"), required=True)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--child")
    parser.add_argument("--max-parallel", type=int, default=2)
    args = parser.parse_args()
    configure(args.stage)
    os.chdir(ROOT)
    if args.child:
        child(args.stage, args.child)
        return
    if not 1 <= args.max_parallel <= 2:
        parser.error("frozen maximum two workers")
    if not args.all and not args.prepare:
        parser.error("select --all or --prepare")
    import fcntl
    root = ROOT / BASE_SETTINGS["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = load(capture.base.out(args.stage) / "registration.json") if args.resume else prepare(args.stage)
        capture.base.assert_hashes(registration)
        if args.prepare:
            print(json.dumps({"prepared": len(registration["runs"])}))
            return
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            for execution in pool.map(lambda spec: capture.execute(args.stage, spec, registration), registration["runs"]):
                print(json.dumps(execution), flush=True)
                capture.base.write_status(args.stage, registration)
        decision = capture.audit(args.stage, registration)
        from scripts.analyze_h28_prefix_count import analyze_stage
        from scripts.audit_h28_prefix_count_independent import audit_stage
        if decision["passed"]:
            scientific = analyze_stage(args.stage)
            independent = audit_stage(args.stage)
            decision["checks"]["causal_prefix_audit"] = independent["passed"]
            decision["checks"]["known_green_window"] = scientific["green_interruptions"] == 0
            if args.stage == "smoke":
                decision["checks"]["at_least_one_complete_window"] = scientific["available_eligible"] >= 1
            decision["passed"] = all(decision["checks"].values())
            capture.base.save(capture.base.out(args.stage) / "decision.json", decision)
        print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
