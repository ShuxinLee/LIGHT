"""One calibration pass followed by frozen H26 holdout applicability tests."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h26_service_parameter_collection import assert_hashes, out, settings, save
from utils.traffic.service_parameter_validation import STYLES, classify_events, fit_profiles, deserialize_state
from utils.traffic.network_predictive_control_recovery1 import NetworkTopology, PlannerSettings
from utils.traffic.prefix_behavior_network_control import PrefixPlanner


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def emit(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")


def coverage(events: list[dict[str, Any]]) -> dict[str, Any]:
    good = [r for r in events if r["eligible"]]
    counts = {metric: {style: sum(r["metric"] == metric and r["style"] == style for r in good)
        for style in STYLES} for metric in ("startup", "headway")}
    nodes = len({r["intersection"] for r in good})
    return {"counts": counts, "nodes": nodes, "passed": nodes >= 8
        and all(n >= 10 for n in counts["startup"].values())
        and all(n >= 20 for n in counts["headway"].values())}


def calibrate() -> dict[str, Any]:
    directory = out("collection")
    registration = read(directory / "registration.json")
    assert_hashes(registration)
    cfg = settings()
    events: list[dict[str, Any]] = []
    checks: dict[str, bool] = {}
    cov = {}
    for spec in registration["runs"]:
        if spec["seed"] not in cfg["calibration_seeds"]:
            continue
        rows = classify_events(ROOT / spec["output_dir"] / "service_trace", spec["seed"])
        emit(ROOT / spec["output_dir"] / "classified_calibration.jsonl", rows)
        events.extend(rows)
        cov[str(spec["seed"])] = coverage(rows)
        checks[f"coverage:{spec['seed']}"] = cov[str(spec["seed"])]["passed"]
    for metric, minimum in (("startup", 30), ("headway", 60)):
        for style in STYLES:
            checks[f"pooled_coverage:{metric}:{style}"] = sum(
                r["eligible"] and r["metric"] == metric and r["style"] == style for r in events) >= minimum
    engineering = read(directory / "decision.json")["passed"]
    checks["engineering"] = engineering
    passed = all(checks.values())
    result = {"passed": passed, "checks": checks, "coverage": cov,
        "calibration_seeds": cfg["calibration_seeds"], "holdout_used_for_fit": False,
        "profiles": fit_profiles(events) if passed else {}, "fit_count": 2 if passed else 0,
        "fitting_method": "one_deterministic_median_pass_no_order_constraints"}
    path = directory / "calibrated_profiles.json"
    if path.exists():
        raise FileExistsError("existing calibration is preserved;do not refit")
    save(path, result)
    manifest = {"profile_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "before_holdout_scoring": True, "calibration_seeds": cfg["calibration_seeds"],
        "source_hashes": {spec["output_dir"] + "/service_trace/" + file:
            hashlib.sha256((ROOT / spec["output_dir"] / "service_trace" / file).read_bytes()).hexdigest()
            for spec in registration["runs"] if spec["seed"] in cfg["calibration_seeds"]
            for file in ("signals.jsonl", "queue_observations.jsonl", "crossings.jsonl")}}
    save(directory / "calibration_manifest.json", manifest)
    return result


def reduction(baseline: float, candidate: float) -> float:
    if baseline == 0:
        return 0.0 if candidate == 0 else -100.0
    return 100 * (baseline - candidate) / baseline


def applicability_gate(event_scores: dict[str, Any], scores: list[dict[str, Any]],
                       engineering_coverage: bool) -> dict[str, Any]:
    n = sum(r["service_n"] for r in scores)
    qn = sum(r["queue_n"] for r in scores)
    errors = {method: {"service_mae": sum(r[method + "_service_error"] for r in scores) / n,
        "queue_mae": sum(r[method + "_queue_error"] for r in scores) / qn}
        for method in ("pooled", "behavior", "original")}
    service_gain = reduction(errors["pooled"]["service_mae"], errors["behavior"]["service_mae"])
    event_gain = reduction(event_scores["pooled"]["headway"]["mae"], event_scores["behavior"]["headway"]["mae"])
    checks = {"engineering_coverage": engineering_coverage,
        "two_frozen_holdout_seeds": sorted(r["seed"] for r in scores) == [1633, 1634],
        "event_headway_mae_gain_ge_5pct": event_gain >= 5,
        "event_startup_mae_not_worse": event_scores["behavior"]["startup"]["mae"] <= event_scores["pooled"]["startup"]["mae"],
        "service_count_mae_gain_ge_5pct": service_gain >= 5,
        "service_count_not_worse_each_seed": all(r["behavior_service_error"] <= r["pooled_service_error"] for r in scores),
        "physical_queue_mae_not_worse": errors["behavior"]["queue_mae"] <= errors["pooled"]["queue_mae"]}
    return {"passed": all(checks.values()), "checks": checks, "prediction_errors": errors,
        "service_count_mae_gain_pct": service_gain, "event_headway_mae_gain_pct": event_gain,
        "decision": "PASS_H26_PARAMETERS_ONLY" if all(checks.values()) else "FAIL_H26_PARAMETER_TRANSFER",
        "control_benefit_established": False, "controller_training_authorized": False,
        "new_correction_design_eligible_pending_independent_audit": all(checks.values())}


def validate() -> dict[str, Any]:
    directory = out("collection")
    registration = read(directory / "registration.json")
    assert_hashes(registration)
    profile = read(directory / "calibrated_profiles.json")
    manifest = read(directory / "calibration_manifest.json")
    if hashlib.sha256((directory / "calibrated_profiles.json").read_bytes()).hexdigest() != manifest["profile_sha256"]:
        raise RuntimeError("calibrated profile drift")
    if not profile["passed"]:
        result = {"passed": False, "decision": "INSUFFICIENT_CALIBRATION_COVERAGE", "new_module_authorized": False}
        save(directory / "applicability_decision.json", result)
        return result
    cfg = settings()
    profiles = {**profile["profiles"], "original": {key: cfg["planner"][key]
        for key in ("headway_seconds", "startup_seconds")}}
    all_events, summaries, cov = [], [], {}
    for spec in registration["runs"]:
        if spec["seed"] not in cfg["holdout_seeds"]:
            continue
        run = ROOT / spec["output_dir"]
        events = classify_events(run / "service_trace", spec["seed"])
        emit(run / "classified_holdout.jsonl", events)
        all_events.extend(events)
        cov[str(spec["seed"])] = coverage(events)
        names = read(run / "topology_names.json")
        with np.load(run / "topology.npz", allow_pickle=False) as arrays:
            topology = NetworkTopology(**{**{key: tuple(value) for key, value in names.items()},
                **{key: arrays[key].copy() for key in arrays.files}})
        total: dict[str, Any] = {"seed": spec["seed"], "service_n": 0, "queue_n": 0, "owners": set()}
        for method in profiles:
            total[method + "_service_error"] = 0.
            total[method + "_queue_error"] = 0.
        forecasts = []
        for row in records(run / "forecasts.jsonl"):
            state = deserialize_state(row["snapshot"])
            eligible = np.array(row["eligible"], dtype=bool)
            nonempty = (state.queue > 0) & (topology.owner >= 0)
            total["service_n"] += int(eligible.sum())
            total["queue_n"] += int(nonempty.sum())
            total["owners"].update(map(int, topology.owner[eligible]))
            scored: dict[str, Any] = {"time": row["time"], "eligible": row["eligible"],
                "nonempty": nonempty.tolist(), "actual_service": row["actual_service"], "actual_queue": row["actual_queue"]}
            plan = np.tile(row["action"], (cfg["planner"]["horizon_intervals"], 1))
            for method, parameters in profiles.items():
                planner = PrefixPlanner(topology, PlannerSettings(**{**cfg["planner"], **parameters}))
                planner.validate_snapshot(state)
                outcome = planner.rollout(state, plan)
                if max(outcome.conservation_error, outcome.style_mass_error, outcome.capacity_excess) >= 1e-8:
                    raise RuntimeError("offline calibrated model invariant failed")
                scored[method + "_service"] = outcome.first_served.tolist()
                scored[method + "_queue"] = outcome.first_queue.tolist()
                total[method + "_service_error"] += float(np.abs(outcome.first_served - row["actual_service"])[eligible].sum())
                total[method + "_queue_error"] += float(np.abs(outcome.first_queue - row["actual_queue"])[nonempty].sum())
            forecasts.append(scored)
        total["owner_n"] = len(total.pop("owners"))
        cov[str(spec["seed"])]["forecast_coverage"] = total["service_n"] >= 100 and total["owner_n"] >= 8
        summaries.append(total)
        emit(run / "heldout_predictions.jsonl", forecasts)
    scores = {method: {metric: {} for metric in ("startup", "headway")} for method in profiles}
    for method, parameters in profiles.items():
        for metric, key in (("startup", "startup_seconds"), ("headway", "headway_seconds")):
            eligible = [r for r in all_events if r["eligible"] and r["metric"] == metric]
            if not eligible:
                raise RuntimeError("no heldout service events;cannot score")
            error = sum(abs(r["value_seconds"] - parameters[key][r["style"]]) for r in eligible)
            scores[method][metric] = {"n": len(eligible), "absolute_error_sum": error, "mae": error / len(eligible)}
    emit(directory / "heldout_by_seed.jsonl", summaries)
    save(directory / "event_scores.json", scores)
    save(directory / "holdout_coverage.json", cov)
    passed = read(directory / "decision.json")["passed"] and all(
        v["passed"] and v["forecast_coverage"] for v in cov.values())
    result = applicability_gate(scores, summaries, passed)
    save(directory / "applicability_decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("calibrate", "validate"), required=True)
    args = parser.parse_args()
    print(json.dumps(calibrate() if args.stage == "calibrate" else validate()))
