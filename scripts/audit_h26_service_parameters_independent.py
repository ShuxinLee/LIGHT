"""Independent H26 calibration, raw label and holdout arithmetic audit; stdlib only."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "outputs/behavior_signal_summary/dbh_h26/collection_v1"


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def near(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8)


def labels(run: Path) -> dict[tuple[str, float, str], tuple[bool, float | None, str]]:
    trace = run / "service_trace"
    onset = {}
    at = {}
    for row in lines(trace / "signals.jsonl"):
        for node, state in row["states"].items():
            for index, char in enumerate(state):
                key = node, index
                onset[key] = (onset.get(key) if onset.get(key) is not None else row["time"]) if char in ("G", "g") else None
                at[row["time"], node, index] = onset[key]
    witnessed = defaultdict(list)
    for row in lines(trace / "queue_observations.jsonl"):
        witnessed[row["vehicle"], row["incoming"]].append(row["time"])
    grouped = defaultdict(list)
    for row in lines(trace / "crossings.jsonl"):
        start = at.get((row["start"], row["intersection"], row["link_index"]))
        grouped[row["intersection"], row["link_index"], row["incoming"], row["outgoing"], start].append(row)
    result = {}
    for group, rows in grouped.items():
        rows.sort(key=lambda row: row["end"])
        for index, row in enumerate(rows):
            style = row["type"].replace("behavior_", "", 1)
            green = group[-1] is not None and row["signal_before"] in ("G", "g") and row["signal_after"] in ("G", "g")
            observations = witnessed[row["vehicle"], row["incoming"]]
            for metric in ("startup", "headway"):
                value = None
                reason = "unknown_style" if style not in ("calm", "neutral", "aggressive") else "noncontinuous_green" if not green else ""
                if not reason and metric == "startup":
                    if group[-1] <= 0:
                        reason = "left_censored_initial_green"
                    elif index:
                        reason = "not_first_movement_crossing"
                    else:
                        value = row["end"] - group[-1]
                        reason = "outside_registered_range" if not .5 <= value <= 10 else "no_queued_witness_at_green" if not any(group[-1] - 5 <= t <= group[-1] for t in observations) else ""
                if not reason and metric == "headway":
                    if index == 0 or rows[index - 1]["signal_after"] not in ("G", "g"):
                        reason = "no_previous_green_crossing"
                    else:
                        value = row["end"] - rows[index - 1]["end"]
                        reason = "outside_registered_range" if not .5 <= value <= 5 else "no_recent_queued_follower" if not any(row["start"] - 5 <= t <= row["start"] for t in observations) else ""
                result[row["vehicle"], row["end"], metric] = (not reason, value, reason or "NONE")
    return result


def audit() -> dict[str, Any]:
    registration = read(DIRECTORY / "registration.json")
    profile = read(DIRECTORY / "calibrated_profiles.json")
    manifest = read(DIRECTORY / "calibration_manifest.json")
    checks = {"hash:" + path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
        for path, digest in registration["hashes"].items()}
    checks["frozen_profile_hash"] = hashlib.sha256((DIRECTORY / "calibrated_profiles.json").read_bytes()).hexdigest() == manifest["profile_sha256"]
    for path, digest in manifest["source_hashes"].items():
        checks["calibration_data:" + path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    calibration = []
    holdout = []
    summary = []
    engineering = read(DIRECTORY / "decision.json")["passed"]
    coverage = True
    for spec in registration["runs"]:
        run = ROOT / spec["output_dir"]
        classified = lines(run / ("classified_calibration.jsonl" if spec["seed"] in (1631, 1632) else "classified_holdout.jsonl"))
        reconstructed = labels(run)
        checks[f"{spec['seed']}:all_label_statuses"] = len(classified) == len(reconstructed) and all(
            reconstructed[r["vehicle"], r["end"], r["metric"]] == (r["eligible"], r["value_seconds"], r["exclusion_reason"])
            for r in classified)
        good = [r for r in classified if r["eligible"]]
        counts = {metric: {style: sum(r["metric"] == metric and r["style"] == style for r in good)
            for style in ("calm", "neutral", "aggressive")} for metric in ("startup", "headway")}
        coverage &= len({r["intersection"] for r in good}) >= 8 and all(n >= 10 for n in counts["startup"].values()) and all(n >= 20 for n in counts["headway"].values())
        if spec["seed"] in (1631, 1632):
            calibration.extend(good)
            continue
        holdout.extend(good)
        original = lines(run / "forecasts.jsonl")
        predictions = lines(run / "heldout_predictions.jsonl")
        events = lines(run / "crossings.jsonl")
        ownership = read(run / "runtime.json")["owner"]
        total = {"seed": spec["seed"], "service_n": 0, "queue_n": 0}
        for method in ("pooled", "behavior", "original"):
            total[method + "_service_error"] = total[method + "_queue_error"] = 0.
        owners = set()
        for i, (raw, scored) in enumerate(zip(original, predictions)):
            actual = [0] * len(ownership)
            for event in events:
                if raw["time"] < event["time"] <= raw["end_time"] and event["kind"] == "confirmed_crossing":
                    actual[event["source"]] += 1
            checks[f"{spec['seed']}:raw_count_label:{i}"] = actual == raw["actual_service"] == scored["actual_service"]
            checks[f"{spec['seed']}:queue_label:{i}"] = raw["actual_queue"] == scored["actual_queue"]
            for lane, owner in enumerate(ownership):
                nonempty = owner >= 0 and raw["initial_queue"][lane] > 0
                eligible = raw["eligible"][lane]
                if eligible:
                    owners.add(owner)
                    total["service_n"] += 1
                if nonempty:
                    total["queue_n"] += 1
                for method in ("pooled", "behavior", "original"):
                    if eligible:
                        total[method + "_service_error"] += abs(scored[method + "_service"][lane] - actual[lane])
                    if nonempty:
                        total[method + "_queue_error"] += abs(scored[method + "_queue"][lane] - scored["actual_queue"][lane])
        checks[f"{spec['seed']}:forecast_count"] = len(original) == len(predictions) == 180
        coverage &= total["service_n"] >= 100 and len(owners) >= 8
        summary.append(total)
    for method in ("pooled", "behavior"):
        for metric, key in (("startup", "startup_seconds"), ("headway", "headway_seconds")):
            for style in ("calm", "neutral", "aggressive"):
                values = [r["value_seconds"] for r in calibration if r["metric"] == metric and (method == "pooled" or r["style"] == style)]
                checks[f"median:{method}:{metric}:{style}"] = statistics.median(values) == profile["profiles"][method][key][style]
    published_events = read(DIRECTORY / "event_scores.json")
    original_parameters = {"headway_seconds": {"calm": 3., "neutral": 2.6, "aggressive": 2.4},
                           "startup_seconds": {"calm": 1., "neutral": .9, "aggressive": .8}}
    profiles = {**profile["profiles"], "original": original_parameters}
    event_scores = {}
    for method, params in profiles.items():
        event_scores[method] = {}
        for metric, key in (("startup", "startup_seconds"), ("headway", "headway_seconds")):
            rows = [r for r in holdout if r["metric"] == metric]
            error = sum(abs(r["value_seconds"] - params[key][r["style"]]) for r in rows)
            event_scores[method][metric] = error / len(rows)
            checks[f"event_arithmetic:{method}:{metric}"] = near(error, published_events[method][metric]["absolute_error_sum"]) and near(error / len(rows), published_events[method][metric]["mae"])
    published = read(DIRECTORY / "applicability_decision.json")
    errors = {}
    for method in profiles:
        errors[method] = {field: sum(r[method + "_" + field + "_error"] for r in summary) / sum(r[field + "_n"] for r in summary) for field in ("service", "queue")}
        for field in ("service", "queue"):
            checks[f"forecast_arithmetic:{method}:{field}"] = near(errors[method][field], published["prediction_errors"][method][field + "_mae"])
    def reduction(b: float, c: float) -> float:
        return 100 * (b - c) / b if b else 0 if c == 0 else -100
    gain = reduction(errors["pooled"]["service"], errors["behavior"]["service"])
    event_gain = reduction(event_scores["pooled"]["headway"], event_scores["behavior"]["headway"])
    gate = engineering and coverage and event_gain >= 5 and event_scores["behavior"]["startup"] <= event_scores["pooled"]["startup"] and gain >= 5 and all(r["behavior_service_error"] <= r["pooled_service_error"] for r in summary) and errors["behavior"]["queue"] <= errors["pooled"]["queue"]
    checks["gate_independently_reproduced"] = gate == published["passed"] and near(gain, published["service_count_mae_gain_pct"]) and near(event_gain, published["event_headway_mae_gain_pct"])
    result = {"passed": all(checks.values()), "checks": checks, "check_count": len(checks), "parameter_gate_passed": gate}
    temporary = DIRECTORY / "independent_audit.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(DIRECTORY / "independent_audit.json")
    return result


if __name__ == "__main__":
    result = audit()
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}))
    if not result["passed"]:
        raise SystemExit(1)
