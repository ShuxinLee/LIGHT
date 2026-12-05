"""Frozen H28 causal-label assembly, one median fit and heldout count gate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_h27_service_clock import describe_run

OUT = ROOT / "outputs/behavior_signal_summary/dbh_h28"
STYLES = ("calm", "neutral", "aggressive")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]


def save(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def table(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else ["status"]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def label_run(directory: Path, seed: int) -> list[dict[str, Any]]:
    clocks = lines(directory / "phase_clock.jsonl")
    crossings = lines(directory / "post_command_trace/crossings.jsonl")
    observations = lines(directory / "causal_prefix_predictions.jsonl")
    events: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for event in crossings:
        events[event["intersection"], event["link_index"], event["incoming"], event["outgoing"]].append(event)
    excluded: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in lines(directory / "independent_transition_exclusions.jsonl"):
        excluded[event["before"]["vehicle"]].append(event)
    result = []
    for raw in observations:
        row = dict(raw, seed=seed)
        start, end = row["time"], row["decision_end"]
        key = tuple(row[k] for k in ("intersection", "link_index", "incoming", "outgoing"))
        queue_ids = {v["vehicle"] for v in row["initial_queue"]}
        row["right_censored"] = end > clocks[-1]["end_time"]
        row["green_interrupted"] = any(c["post_command"][key[0]][key[1]] not in "Gg"
            for c in clocks[int(start * 2):int(min(end, clocks[-1]["end_time"]) * 2)])
        censoring = [v for vehicle in queue_ids for v in excluded[vehicle]
            if start <= v["start"] and v["end"] <= end and v["reason"] in ("teleport", "ambiguous", "disappeared")]
        lateral = [v for vehicle in queue_ids for v in excluded[vehicle]
            if start <= v["start"] and v["end"] <= end and v["reason"] == "lane_change_or_unknown"]
        actual = [v for v in events[key] if start <= v["start"] and v["end"] <= end
                  and v["vehicle"] in queue_ids]
        row["censoring_reasons"] = sorted({v["reason"] for v in censoring})
        if len({v["vehicle"] for v in actual}) != len(actual):
            row["censoring_reasons"].append("duplicate_vehicle_crossing")
        row["lateral_transition_count"] = len(lateral)
        row["label_available"] = row["eligible"] and not row["right_censored"] and not row["green_interrupted"] and not row["censoring_reasons"]
        row["actual_count"] = len(actual) if row["label_available"] else None
        row["label_status"] = ("INELIGIBLE_INITIAL_OBSERVATION" if not row["eligible"] else
            "RIGHT_CENSORED" if row["right_censored"] else "GREEN_INTERRUPTION_CAUSALITY_FAILURE" if row["green_interrupted"] else
            "CENSORED_PREFIX_LABEL" if row["censoring_reasons"] else "AVAILABLE")
        for model in ("pooled", "behavior"):
            prediction = row[f"{model}_count"]
            row[f"{model}_absolute_error"] = abs(prediction - row["actual_count"]) if row["label_available"] and prediction is not None else None
            row[f"{model}_overprediction"] = prediction > row["actual_count"] if row["label_available"] and prediction is not None else None
        result.append(row)
    return result


def summary_for(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r["label_available"]]
    score = [r for r in valid if r["pooled_count"] is not None and r["behavior_count"] is not None]
    eligible = sum(r["eligible"] for r in rows)
    pooled = mean(r["pooled_absolute_error"] for r in score) if score else None
    behavior = mean(r["behavior_absolute_error"] for r in score) if score else None
    return {"episodes": len(rows), "eligible": eligible, "available_eligible": len(valid),
        "availability_ratio": len(valid) / eligible if eligible else 0,
        "owner_nodes": len({r["intersection"] for r in valid}),
        "green_interruptions": sum(r["eligible"] and r["green_interrupted"] for r in rows),
        "label_status_counts": dict(Counter(r["label_status"] for r in rows)),
        "majority_counts": dict(Counter(r["majority_style"] for r in valid)),
        "scored_windows": len(score), "pooled_mae": pooled, "behavior_mae": behavior,
        "gain_pct": 100 * (pooled - behavior) / pooled if pooled is not None and pooled > 0 else None,
        "pooled_overprediction_rate": mean(r["pooled_overprediction"] for r in score) if score else None,
        "behavior_overprediction_rate": mean(r["behavior_overprediction"] for r in score) if score else None}


def analyze_stage(stage: str) -> dict[str, Any]:
    directory = OUT / f"{stage}_v1"
    registration = load(directory / "registration.json")
    rows = [v for spec in registration["runs"] for v in label_run(ROOT / spec["output_dir"], spec["seed"])]
    destination = directory / "analysis"
    destination.mkdir()
    table(destination / "prefix_count_by_episode.csv", rows)
    result = {"stage": stage, **summary_for(rows), "policy_updates": 0, "control_authorized": False,
              "parameter_fits_during_collection": 0}
    save(destination / "summary.json", result)
    return result


def calibration_events(registration: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for spec in registration["runs"]:
        for episode in describe_run(ROOT / spec["output_dir"], spec["seed"]):
            base = {k: episode[k] for k in ("seed", "intersection", "link_index", "incoming", "outgoing", "green_onset")}
            row = {**base, "metric": "first_latency", "rank": 1, "style": episode["style"],
                   "eligible": episode["first_status"] == "ELIGIBLE_FRONTMOST_FIRST_DISCHARGE",
                   "value": episode["first_latency_seconds"], "reason": episode["first_status"],
                   "vehicle": episode["leader_id"]}
            rows.append(row)
            for rank in (4, 5, 6):
                eligible = episode["sequence_status"].startswith("SAME_MOVEMENT_")
                times, styles, ids = (episode["crossing_times_first_six"], episode["crossing_styles_first_six"],
                                     episode["crossing_vehicles_first_six"])
                rows.append({**base, "metric": "follower_headway", "rank": rank,
                    "style": styles[rank - 1] if eligible else "UNAVAILABLE", "eligible": eligible,
                    "value": times[rank - 1] - times[rank - 2] if eligible else None,
                    "reason": episode["sequence_status"], "vehicle": ids[rank - 1] if eligible else None})
    return rows


def fit_once() -> dict[str, Any]:
    directory = OUT / "calibration_v1"
    registration = load(directory / "registration.json")
    if sorted(s["seed"] for s in registration["runs"]) != [1671, 1672]:
        raise RuntimeError("calibration split mismatch")
    if not load(directory / "decision.json")["passed"]:
        raise RuntimeError("calibration engineering failed")
    fit = directory / "fit"
    fit.mkdir()
    events = calibration_events(registration)
    table(fit / "all_calibration_events.csv", events)
    first = [v for v in events if v["eligible"] and v["metric"] == "first_latency"]
    gaps = [v for v in events if v["eligible"] and v["metric"] == "follower_headway"]
    checks = {"first_at_least100": len(first) >= 100,
        "first_all_styles10": all(sum(v["style"] == s for v in first) >= 10 for s in STYLES),
        "first_owner_nodes8": len({v["intersection"] for v in first}) >= 8,
        "gap_owner_nodes8": len({v["intersection"] for v in gaps}) >= 8,
        "gaps_all_styles20": all(sum(v["style"] == s for v in gaps) >= 20 for s in STYLES),
        "gap_nodes_per_style4": all(len({v["intersection"] for v in gaps if v["style"] == s}) >= 4 for s in STYLES)}
    profile = None
    if all(checks.values()):
        profile = {"tau": float(median(v["value"] for v in first)),
            "pooled_h": float(median(v["value"] for v in gaps)),
            "style_h": {s: float(median(v["value"] for v in gaps if v["style"] == s)) for s in STYLES}}
        checks["positive_finite_medians"] = all(math.isfinite(v) and v > 0 for v in
            [profile["tau"], profile["pooled_h"], *profile["style_h"].values()])
    passed = all(checks.values())
    if passed:
        save(fit / "profile.json", profile)
    files = [ROOT / spec["output_dir"] / suffix for spec in registration["runs"]
             for suffix in ("phase_clock.jsonl", "post_command_trace/crossings.jsonl", "causal_prefix_predictions.jsonl")]
    source_hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result = {"passed": passed, "checks": checks, "decision": "CALIBRATION_FROZEN" if passed else "INSUFFICIENT_CALIBRATION_COVERAGE",
        "created_utc": datetime.now(timezone.utc).isoformat(), "fit_count": 1 if passed else 0,
        "first_events": len(first), "gap_events": len(gaps),
        "gaps_by_style": {s: sum(v["style"] == s for v in gaps) for s in STYLES},
        "source_hashes": source_hashes, "independently_audited": False,
        "profile_file_sha256": hashlib.sha256((fit / "profile.json").read_bytes()).hexdigest() if passed else None,
        "policy_training_authorized": False, "control_authorized": False}
    save(fit / "decision.json", result)
    return result


def gate() -> dict[str, Any]:
    directory = OUT / "holdout_v1"
    if not load(directory / "decision.json")["passed"]:
        raise RuntimeError("heldout engineering/causality audit failed")
    registration = load(directory / "registration.json")
    rows = [v for spec in registration["runs"] for v in label_run(ROOT / spec["output_dir"], spec["seed"])]
    summaries = [{"seed": s, **summary_for([r for r in rows if r["seed"] == s])} for s in (1673, 1674)]
    overall = summary_for(rows)
    checks = {"two_fresh_seeds": sorted(r["seed"] for r in registration["runs"]) == [1673, 1674],
        "per_seed_windows100_nodes8": all(s["available_eligible"] >= 100 and s["owner_nodes"] >= 8 for s in summaries),
        "availability95": all(s["availability_ratio"] >= .95 for s in summaries),
        "majority_style_windows20": all(overall["majority_counts"].get(s, 0) >= 20 for s in STYLES),
        "pooled_error_positive": overall["pooled_mae"] is not None and overall["pooled_mae"] > 0,
        "gain_at_least5pct": overall["gain_pct"] is not None and overall["gain_pct"] >= 5,
        "each_seed_positive_gain": all(s["gain_pct"] is not None and s["gain_pct"] > 0 for s in summaries),
        "overprediction_penalty_at_most2pp": overall["behavior_overprediction_rate"] is not None and
            overall["behavior_overprediction_rate"] - overall["pooled_overprediction_rate"] <= .02}
    coverage = all(checks[k] for k in ("two_fresh_seeds", "per_seed_windows100_nodes8", "availability95", "majority_style_windows20"))
    passed = all(checks.values())
    decision = "PASS_PREFIX_COUNT_PREDICTION_ONLY" if passed else "FAIL_SHARED_STARTUP_STYLE_HEADWAY_TRANSFER" if coverage else "INSUFFICIENT_PREFIX_COUNT_COVERAGE"
    destination = directory / "gate"
    destination.mkdir()
    table(destination / "by_seed.csv", summaries)
    strata = []
    for field in ("intersection", "majority_style", "signal_character", "receiving_nonempty"):
        groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            value = row[field] if field != "receiving_nonempty" else row["receiving_vehicle_count"] > 0
            groups[value].append(row)
        for value, selected in sorted(groups.items(), key=lambda item: str(item[0])):
            strata.append({"stratum": field, "value": value, **summary_for(selected)})
    table(destination / "descriptive_strata.csv", strata)
    result = {"passed": passed, "decision": decision, "checks": checks, "overall": overall,
        "by_seed": summaries, "independently_audited": False, "control_authorized": False,
        "training_authorized": False, "dual_ten_percent_established": False}
    save(destination / "decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--stage", choices=("smoke", "calibration", "holdout"))
    args = parser.parse_args()
    if sum((bool(args.stage), args.fit, args.gate)) != 1:
        parser.error("select exactly one operation")
    import fcntl
    with (OUT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(fit_once() if args.fit else gate() if args.gate else analyze_stage(args.stage)))
