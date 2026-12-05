"""Independent raw causality/labels, calibration medians and heldout arithmetic."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h28"
STYLES = ("calm", "neutral", "aggressive")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Checks:
    def __init__(self) -> None:
        self.count = 0
        self.failures: list[str] = []

    def check(self, value: bool, label: str) -> None:
        self.count += 1
        if not value:
            self.failures.append(label)

    def result(self) -> dict[str, Any]:
        return {"passed": not self.failures, "checks": self.count, "failures": self.failures}


def write(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def hash_audit(registration: dict[str, Any], checks: Checks) -> None:
    for path, expected in registration["hashes"].items():
        checks.check(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, "source/input hash:" + path)


def independent_count(styles: list[str], window: float, profile: dict[str, Any], behavior: bool) -> int:
    return sum(profile["tau"] + sum(profile["style_h"][s] if behavior else profile["pooled_h"]
                                   for s in styles[1:rank]) <= window for rank in range(1, len(styles) + 1))


def audit_stage(stage: str) -> dict[str, Any]:
    directory = OUT / f"{stage}_v1"
    registration = load(directory / "registration.json")
    checks = Checks()
    hash_audit(registration, checks)
    settings = load(ROOT / "experiments/h28-shared-startup-prefix-count/settings_v1.json")
    profile = settings["smoke_fixture_profile"] if stage == "smoke" else load(ROOT / settings["profile"]) if stage == "holdout" else None
    with (directory / "analysis/prefix_count_by_episode.csv").open(encoding="utf-8") as handle:
        labels = list(csv.DictReader(handle))
    label_index = {(int(v["seed"]), float(v["time"]), v["intersection"], int(v["link_index"]), v["incoming"], v["outgoing"]): v for v in labels}
    checks.check(len(label_index) == len(labels), "all episode keys unique")
    total = 0
    for spec in registration["runs"]:
        run = ROOT / spec["output_dir"]
        clocks = rows(run / "phase_clock.jsonl")
        observed = rows(run / "causal_prefix_predictions.jsonl")
        links = load(run / "controlled_links.json")
        crossing_index: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for v in rows(run / "post_command_trace/crossings.jsonl"):
            crossing_index[v["intersection"], v["link_index"], v["incoming"], v["outgoing"]].append(v)
        exclusions: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for v in rows(run / "independent_transition_exclusions.jsonl"):
            exclusions[v["before"]["vehicle"]].append(v)
        clock_onsets = {(c["time"], o["intersection"], o["link_index"], o["incoming"], o["outgoing"]): (c, o)
                        for c in clocks for o in c["onsets"]}
        checks.check(len(observed) == len(clock_onsets), "all onset observations retained")
        for raw in observed:
            total += 1
            key = tuple(raw[k] for k in ("time", "intersection", "link_index", "incoming", "outgoing"))
            clock, onset = clock_onsets[key]
            checks.check(raw["initial_queue"] == onset["initial_queue"], "pre-simulation queue identity and positions")
            styles = [v["type"].removeprefix("behavior_") for v in onset["initial_queue"]]
            checks.check(raw["initial_styles"] == styles, "only observed types")
            reasons = []
            if onset["left_censored"]:
                reasons.append("LEFT_CENSORED_INITIAL_GREEN")
            if len(styles) < 3:
                reasons.append("INITIAL_QUEUE_BELOW_THREE")
            if any(s not in STYLES for s in styles):
                reasons.append("UNKNOWN_INITIAL_STYLE")
            unique = len({tuple(link) for link in links[raw["incoming"]]}) == 1
            if not unique:
                reasons.append("NONUNIQUE_STATIC_MOVEMENT")
            eligible = not reasons
            end = raw["time"] + 10 - raw["time"] % 10
            checks.check(raw["decision_end"] == end and raw["window_seconds"] == end - raw["time"], "known decision window,not outcome-selected")
            checks.check(raw["eligible"] == eligible and raw["ineligibility_reasons"] == reasons, "admission uses no outcomes")
            checks.check(raw["prediction_before_simulation"] is True, "live measurement-only prediction timestamp")
            checks.check(raw["signal_character"] == clock["post_command"][raw["intersection"]][raw["link_index"]], "post-command signal")
            checks.check(raw["receiving_vehicle_count"] == onset["receiving"]["vehicle_count"], "receiving observation,not filter")
            counts = Counter(styles)
            winners = [s for s in counts if counts[s] == max(counts.values())] if counts else []
            majority = winners[0] if len(winners) == 1 else "mixed_tie" if winners else "NONE"
            checks.check(raw["majority_style"] == majority, "majority including ties")
            for method in ("pooled", "behavior"):
                prediction = independent_count(styles, end - raw["time"], profile, method == "behavior") if profile and eligible else None
                checks.check(raw[method + "_count"] == prediction, "prediction arithmetic from observed input only")
            expected_hash = hashlib.sha256(json.dumps(profile, sort_keys=True, allow_nan=False).encode()).hexdigest() if profile else None
            checks.check(raw["profile_sha256"] == expected_hash, "live frozen profile identity")
            label = label_index[(spec["seed"], *key)]
            available_time = end <= spec["seconds"]
            interruption = any(c["post_command"][raw["intersection"]][raw["link_index"]] not in "Gg"
                               for c in clocks if raw["time"] <= c["time"] < min(end, spec["seconds"]))
            initial_ids = {v["vehicle"] for v in onset["initial_queue"]}
            censored = {v["reason"] for vehicle in initial_ids for v in exclusions[vehicle] if
                       raw["time"] <= v["start"] and v["end"] <= end and v["reason"] in ("teleport", "ambiguous", "disappeared")}
            events = [v for v in crossing_index[key[1:]] if raw["time"] <= v["start"] and v["end"] <= end and v["vehicle"] in initial_ids]
            if len({v["vehicle"] for v in events}) != len(events):
                censored.add("duplicate_vehicle_crossing")
            available = eligible and available_time and not interruption and not censored
            status = ("INELIGIBLE_INITIAL_OBSERVATION" if not eligible else "RIGHT_CENSORED" if not available_time else
                      "GREEN_INTERRUPTION_CAUSALITY_FAILURE" if interruption else "CENSORED_PREFIX_LABEL" if censored else "AVAILABLE")
            checks.check(label["label_status"] == status and (label["label_available"] == "True") == available, "all labels/censoring retained")
            checks.check(json.loads(label["censoring_reasons"]) == sorted(censored), "explicit missing label reasons")
            actual = len(events) if available else None
            checks.check((int(label["actual_count"]) if label["actual_count"] else None) == actual, "raw initial-prefix count including zero")
            for method in ("pooled", "behavior"):
                p = raw[method + "_count"]
                expected_error = abs(p - actual) if available and p is not None else None
                checks.check((float(label[method + "_absolute_error"]) if label[method + "_absolute_error"] else None) == expected_error,
                             "paired error arithmetic")
        runtime = load(run / "runtime.json")
        checks.check(runtime["prefix_predictions_shadow_only"] is True and runtime["optimizer_steps"] == 0,
                     "no acting-controller feedback or learning")
        checks.check(runtime["causal_prefix_prediction_episodes"] == len(observed), "complete live prediction episodes")
    checks.check(total == len(labels), "no dropped seed/episode")
    result = checks.result()
    write(directory / "independent_prefix_count_audit.json", result)
    return result


def event_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(row[k] for k in ("seed", "intersection", "link_index", "incoming", "outgoing", "green_onset", "metric", "rank", "style", "vehicle", "value"))


def raw_fit_events(registration: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for spec in registration["runs"]:
        run = ROOT / spec["output_dir"]
        clocks = rows(run / "phase_clock.jsonl")
        indexed: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for v in rows(run / "post_command_trace/crossings.jsonl"):
            indexed[v["intersection"], v["link_index"], v["incoming"], v["outgoing"]].append(v)
        for c in clocks:
            for onset in c["onsets"]:
                if onset["left_censored"] or not onset["initial_queue"]:
                    continue
                key = tuple(onset[k] for k in ("intersection", "link_index", "incoming", "outgoing"))
                start = c["time"]
                stop = next((v["time"] for v in clocks if v["time"] > start and v["post_command"][key[0]][key[1]] not in "Gg"), spec["seconds"])
                events = sorted((v for v in indexed[key] if start <= v["start"] < stop
                    and v["signal_before"] in "Gg" and v["signal_after"] in "Gg"), key=lambda v: (v["end"], v["vehicle"]))
                queue = onset["initial_queue"]
                base = {"seed": spec["seed"], "intersection": key[0], "link_index": key[1], "incoming": key[2], "outgoing": key[3], "green_onset": start}
                if not events or events[0]["vehicle"] != queue[0]["vehicle"]:
                    continue
                result.append({**base, "metric": "first_latency", "rank": 1,
                    "style": queue[0]["type"].removeprefix("behavior_"), "vehicle": queue[0]["vehicle"], "value": events[0]["end"] - start})
                if len(queue) < 6 or len(events) < 6 or [v["vehicle"] for v in events[:6]] != [v["vehicle"] for v in queue[:6]] or len({v["end"] for v in events[:6]}) < 6:
                    continue
                for rank in (4, 5, 6):
                    event = events[rank - 1]
                    result.append({**base, "metric": "follower_headway", "rank": rank,
                        "style": event["type"].removeprefix("behavior_"), "vehicle": event["vehicle"],
                        "value": event["end"] - events[rank - 2]["end"]})
    return result


def raw_median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def audit_fit() -> dict[str, Any]:
    directory = OUT / "calibration_v1"
    registration = load(directory / "registration.json")
    fit = directory / "fit"
    decision = load(fit / "decision.json")
    checks = Checks()
    hash_audit(registration, checks)
    checks.check(sorted(s["seed"] for s in registration["runs"]) == [1671, 1672], "only calibration seeds")
    expected = raw_fit_events(registration)
    with (fit / "all_calibration_events.csv").open(encoding="utf-8") as handle:
        emitted = list(csv.DictReader(handle))
    converted = [{**v, "seed": int(v["seed"]), "link_index": int(v["link_index"]), "green_onset": float(v["green_onset"]),
                  "rank": int(v["rank"]), "value": float(v["value"])} for v in emitted if v["eligible"] == "True"]
    checks.check(Counter(map(event_signature, expected)) == Counter(map(event_signature, converted)), "every eligible raw median event reproduced")
    first = [v for v in expected if v["metric"] == "first_latency"]
    gaps = [v for v in expected if v["metric"] == "follower_headway"]
    coverage = {"first_at_least100": len(first) >= 100,
        "first_all_styles10": all(sum(v["style"] == s for v in first) >= 10 for s in STYLES),
        "first_owner_nodes8": len({v["intersection"] for v in first}) >= 8,
        "gap_owner_nodes8": len({v["intersection"] for v in gaps}) >= 8,
        "gaps_all_styles20": all(sum(v["style"] == s for v in gaps) >= 20 for s in STYLES),
        "gap_nodes_per_style4": all(len({v["intersection"] for v in gaps if v["style"] == s}) >= 4 for s in STYLES)}
    for field, value in coverage.items():
        checks.check(decision["checks"][field] == value, "calibration coverage:" + field)
    if decision["passed"]:
        profile = load(fit / "profile.json")
        expected_profile = {"tau": raw_median([v["value"] for v in first]), "pooled_h": raw_median([v["value"] for v in gaps]),
                            "style_h": {s: raw_median([v["value"] for v in gaps if v["style"] == s]) for s in STYLES}}
        checks.check(profile == expected_profile, "one deterministic pooled/style median fit")
        checks.check(all(coverage.values()) and all(math.isfinite(v) and v > 0 for v in
                    [profile["tau"], profile["pooled_h"], *profile["style_h"].values()]), "registered fit coverage and positivity")
        checks.check(hashlib.sha256((fit / "profile.json").read_bytes()).hexdigest() == decision["profile_file_sha256"], "frozen profile file hash")
        checks.check(decision["fit_count"] == 1, "exactly one fit")
    else:
        checks.check(not (fit / "profile.json").exists() and decision["fit_count"] == 0, "no fallback calibration")
    for path, value in decision["source_hashes"].items():
        checks.check(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == value, "calibration raw provenance hash")
    checks.check(decision["first_events"] == len(first) and decision["gap_events"] == len(gaps), "full fit event counts")
    checks.check(decision["gaps_by_style"] == {s: sum(v["style"] == s for v in gaps) for s in STYLES}, "follower headway event counts")
    result = checks.result()
    write(fit / "independent_audit.json", result)
    decision["independently_audited"] = result["passed"]
    temp = fit / "decision.json.tmp"
    temp.write_text(json.dumps(decision, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(fit / "decision.json")
    return result


def audit_gate() -> dict[str, Any]:
    directory = OUT / "holdout_v1"
    registration = load(directory / "registration.json")
    decision = load(directory / "gate/decision.json")
    checks = Checks()
    hash_audit(registration, checks)
    fit = load(OUT / "calibration_v1/fit/decision.json")
    checks.check(registration["created_utc"] >= fit["created_utc"], "profile frozen before holdout preparation")
    checks.check(fit["independently_audited"] is True, "calibration independently audited before holdouts")
    with (directory / "analysis/prefix_count_by_episode.csv").open(encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    valid = [r for r in all_rows if r["label_available"] == "True"]
    majority = Counter(r["majority_style"] for r in valid)
    summaries = []
    for seed in (1673, 1674, None):
        selected = [r for r in valid if seed is None or int(r["seed"]) == seed]
        denom = len(selected)
        errors = {m: sum(abs(int(r[m + "_count"]) - int(r["actual_count"])) for r in selected) / denom if denom else None for m in ("pooled", "behavior")}
        over = {m: sum(int(r[m + "_count"]) > int(r["actual_count"]) for r in selected) / denom if denom else None for m in ("pooled", "behavior")}
        actual = decision["overall"] if seed is None else next(s for s in decision["by_seed"] if s["seed"] == seed)
        gain = (errors["pooled"] - errors["behavior"]) / errors["pooled"] * 100 if errors["pooled"] else None
        for method in ("pooled", "behavior"):
            checks.check(actual[method + "_mae"] == errors[method] or (errors[method] is not None and actual[method + "_mae"] is not None and abs(actual[method + "_mae"] - errors[method]) < 1e-12), "independent heldout count MAE")
            checks.check(actual[method + "_overprediction_rate"] == over[method] or (over[method] is not None and actual[method + "_overprediction_rate"] is not None and abs(actual[method + "_overprediction_rate"] - over[method]) < 1e-12), "independent overprediction frequency")
        checks.check(actual["gain_pct"] == gain or (gain is not None and abs(actual["gain_pct"] - gain) < 1e-10), "gain arithmetic")
        eligible = sum(r["eligible"] == "True" for r in all_rows if seed is None or int(r["seed"]) == seed)
        summaries.append({"seed": seed, "n": denom, "nodes": len({r["intersection"] for r in selected}),
            "availability": denom / eligible if eligible else 0, "gain": gain, "error": errors, "over": over})
    overall = summaries[-1]
    expected = {"two_fresh_seeds": sorted(s["seed"] for s in registration["runs"]) == [1673, 1674],
        "per_seed_windows100_nodes8": all(s["n"] >= 100 and s["nodes"] >= 8 for s in summaries[:2]),
        "availability95": all(s["availability"] >= .95 for s in summaries[:2]),
        "majority_style_windows20": all(majority[s] >= 20 for s in STYLES),
        "pooled_error_positive": overall["error"]["pooled"] is not None and overall["error"]["pooled"] > 0,
        "gain_at_least5pct": overall["gain"] is not None and overall["gain"] >= 5,
        "each_seed_positive_gain": all(s["gain"] is not None and s["gain"] > 0 for s in summaries[:2]),
        "overprediction_penalty_at_most2pp": overall["over"]["behavior"] is not None and overall["over"]["behavior"] - overall["over"]["pooled"] <= .02}
    checks.check(decision["checks"] == expected and decision["passed"] == all(expected.values()), "unchanged frozen decision gates")
    checks.check(decision["control_authorized"] is False and decision["training_authorized"] is False, "prediction not control benefit")
    result = checks.result()
    write(directory / "gate/independent_audit.json", result)
    decision["independently_audited"] = result["passed"]
    temp = directory / "gate/decision.json.tmp"
    temp.write_text(json.dumps(decision, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(directory / "gate/decision.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "calibration", "holdout"))
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    if sum((bool(args.stage), args.fit, args.gate)) != 1:
        parser.error("select exactly one operation")
    print(json.dumps(audit_fit() if args.fit else audit_gate() if args.gate else audit_stage(args.stage)))
