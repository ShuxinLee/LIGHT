"""H27 adapter reuses the frozen neutral runner, with isolated measurement only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h26_service_parameter_collection as base

SELF = Path(__file__).resolve()
base.SETTINGS = ROOT / "experiments/h27-service-clock-identifiability/settings_v1.json"
base.name = lambda stage, method, seed: f"h27_{stage}_{method}_s{seed}"


def prepare(stage: str) -> dict[str, Any]:
    registration = base.prepare(stage)
    paths = [SELF, ROOT / "utils/traffic/service_clock_diagnostics.py",
             ROOT / "scripts/analyze_h27_service_clock.py", ROOT / "scripts/audit_h27_service_clock_independent.py",
             ROOT / "scripts/audit_h27_service_clock_semantics.py", ROOT / "tests/test_h27_service_clock_semantics.py",
             ROOT / "tests/test_h27_service_clock_collection.py"]
    registration["hashes"].update({p.relative_to(ROOT).as_posix(): base.digest(p) for p in paths})
    registration.update(experiment="H27_ACTUAL_CLOCK_SERVICE_IDENTIFIABILITY_V1",
        hypothesis="first queued crossing latency is distinct from the fluid service intercept",
        parameter_fitting_authorized=False, behavior_correction_authorized=False,
        reused_runner="H26 immutable engineering harness; neutral acting model unchanged")
    base.save(base.out(stage) / "registration.json", registration)
    return registration


def child(stage: str, alias: str) -> None:
    import utils.traffic.service_parameter_validation as diagnostics
    from utils.traffic.service_clock_diagnostics import ClockDiagnostics
    # Injection affects only the child-local measurement constructor, not model control.
    original = diagnostics.ParameterDiagnostics
    diagnostics.ParameterDiagnostics = ClockDiagnostics
    try:
        base.child(stage, alias)
    finally:
        diagnostics.ParameterDiagnostics = original


def execute(stage: str, spec: dict[str, Any], registration: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    directory = ROOT / spec["output_dir"]
    with (directory / "claim.lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        if old["status"] == "COMPLETED":
            return json.loads((directory / "execution.json").read_text(encoding="utf-8"))
        if old["status"] != "PENDING":
            raise RuntimeError("failed/stale run needs explicit local recovery audit")
        started = time.monotonic()
        try:
            base.assert_hashes(registration)
            if not (ROOT / spec["config"]).is_file():
                raise FileNotFoundError(spec["config"])
            with (ROOT / spec["log_path"]).open("x", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-u", str(SELF), "--stage", stage, "--child", spec["run_name"]],
                    stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, SUMO_HOME="/usr/share/sumo", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
                base.save(directory / "status.json", {"status": "RUNNING", "pid": process.pid, "start_time": base.stamp()})
                try:
                    code = process.wait(timeout=base.settings()["wall_timeout_seconds"])
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
            runtime = json.loads((directory / "runtime.json").read_text(encoding="utf-8"))
            log = (ROOT / spec["log_path"]).read_text(encoding="utf-8", errors="replace")
            expected = int(spec["seconds"] / 0.5)
            checks = {"exit_ok": code == 0, "final_metrics": "Final Travel Time is" in log,
                "no_exception": not any(v in log for v in ("Traceback (most recent", "TypeError:", "Killed", "CUDA out of memory")),
                "duration": runtime.get("world_steps") == expected,
                "network_actions": runtime.get("intersections") == 16 and runtime.get("action_counts") == [4] * 16
                    and runtime.get("phase_errors") == 0,
                "no_updates_or_fit": runtime.get("optimizer_steps") == runtime.get("behavior_parameter_fits") == 0,
                "fixed_boundary": bool(runtime.get("boundaries")) and all(runtime["boundaries"].values())
                    and runtime.get("route_mismatches") == 0 and runtime.get("reward_algebra_max_error", 1) < 1e-4,
                "physical_halting_agreement": runtime.get("halting_count_max_difference") == 0,
                "neutral_rollout_unchanged": runtime.get("neutral_limit_max_error", 1) < 1e-8,
                "forecasts_complete": runtime.get("forecast_intervals") == spec["seconds"] / 10
                    and not runtime.get("pending_forecast", True),
                "clock_complete": runtime.get("clock_ticks") == expected
                    and runtime.get("post_command_trace", {}).get("ticks") == expected,
                "measurement_only": runtime.get("clock_measurement_only") is True,
                "no_direct_green_violation": runtime.get("post_command_trace", {}).get("direct_green_to_different_green_violations") == 0}
            base.assert_hashes(registration)
            execution = {"run_name": spec["run_name"], "passed": all(checks.values()), "checks": checks,
                         "wall_seconds": time.monotonic() - started, "exit_code": code}
        except Exception as error:
            execution = {"run_name": spec["run_name"], "passed": False, "error": repr(error),
                         "wall_seconds": time.monotonic() - started}
        base.save(directory / "execution.json", execution)
        running = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        base.save(directory / "status.json", {**running, "status": "COMPLETED" if execution["passed"] else "FAILED",
            "pid": "", "end_time": base.stamp(), "notes": json.dumps(execution)})
        return execution


def audit(stage: str, registration: dict[str, Any]) -> dict[str, Any]:
    from scripts.audit_h27_service_clock_independent import audit_run
    decision = base.audit(stage, registration)
    raw = {}
    for spec in registration["runs"]:
        if json.loads((ROOT / spec["output_dir"] / "execution.json").read_text())["passed"]:
            raw[spec["run_name"]] = audit_run(ROOT / spec["output_dir"], spec["seconds"])
        else:
            raw[spec["run_name"]] = {"passed": False, "failures": ["execution failure"]}
    base.save(base.out(stage) / "independent_raw_audit.json", raw)
    decision["checks"]["independent_raw_audit"] = all(r["passed"] for r in raw.values())
    decision.update(passed=all(decision["checks"].values()), prediction_authorized=False,
                    measurement_authorized=stage == "smoke" and all(decision["checks"].values()),
                    parameter_fitting_authorized=False, behavior_correction_authorized=False)
    base.save(base.out(stage) / "decision.json", decision)
    return decision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "collection"), required=True)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--child")
    parser.add_argument("--max-parallel", type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.stage, args.child)
        return
    if not 1 <= args.max_parallel <= 2:
        parser.error("frozen max_parallel=2")
    if not args.all and not args.prepare:
        parser.error("select --all or --prepare")
    import fcntl
    parent = base.out(args.stage).parent
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = json.loads((base.out(args.stage) / "registration.json").read_text()) if args.resume else prepare(args.stage)
        base.assert_hashes(registration)
        if args.prepare:
            print(json.dumps({"prepared": len(registration["runs"])}))
            return
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            for result in pool.map(lambda spec: execute(args.stage, spec, registration), registration["runs"]):
                print(json.dumps(result), flush=True)
                base.write_status(args.stage, registration)
        print(json.dumps(audit(args.stage, registration)), flush=True)


if __name__ == "__main__":
    main()
