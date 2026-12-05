"""Audit H22 raw traces against the frozen availability and mechanism gates."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_v1_recovery1"
SEEDS = (1401, 1402)
STEP = 0.1


def normalize_type(value: str) -> str:
    suffix = value.lower().replace("behavior_", "")
    if suffix not in ("calm", "neutral", "aggressive"):
        raise ValueError("unknown behavior type: {}".format(value))
    return suffix


def has_observation(times: Sequence[float], lower: float, upper: float) -> bool:
    return any(lower - 1e-9 <= value <= upper + 1e-9 for value in times)


def median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("median requires observations")
    return float(statistics.median(values))


def reduction(calm: float, aggressive: float) -> float:
    return (calm - aggressive) / calm if calm else 0.0


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def signal_episodes(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[float, str, int], Optional[float]]:
    result: Dict[Tuple[float, str, int], Optional[float]] = {}
    onsets: Dict[Tuple[str, int], Optional[float]] = {}
    for row in rows:
        current_time = float(row["time"])
        for intersection, state in row["states"].items():
            for index, character in enumerate(state):
                key = (str(intersection), index)
                if character in ("G", "g"):
                    if onsets.get(key) is None:
                        onsets[key] = current_time
                    result[(current_time, key[0], key[1])] = onsets[key]
                else:
                    onsets[key] = None
                    result[(current_time, key[0], key[1])] = None
    return result


def yellow_durations(rows: Sequence[Mapping[str, Any]]) -> List[float]:
    elapsed: Dict[str, float] = defaultdict(float)
    durations: List[float] = []
    for row in rows:
        for intersection, state in row["states"].items():
            if "y" in str(state).lower():
                elapsed[str(intersection)] += STEP
            elif elapsed[str(intersection)] > 0:
                durations.append(elapsed[str(intersection)])
                elapsed[str(intersection)] = 0.0
    return durations


def classify_seed(seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    directory = SOURCE / str(seed)
    signals = load_jsonl(directory / "signals.jsonl")
    queues = load_jsonl(directory / "queue_observations.jsonl")
    crossings = load_jsonl(directory / "crossings.jsonl")
    episodes = signal_episodes(signals)
    queued: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for row in queues:
        queued[(str(row["vehicle"]), str(row["incoming"]))].append(float(row["time"]))

    eligible: List[Dict[str, Any]] = []
    by_episode: Dict[Tuple[str, int, str, str, float], List[Dict[str, Any]]] = defaultdict(list)
    for crossing in crossings:
        start = round(float(crossing["start"]), 10)
        intersection = str(crossing["intersection"])
        index = int(crossing["link_index"])
        onset = episodes.get((start, intersection, index))
        if onset is None:
            continue
        if crossing["signal_before"] not in ("G", "g"):
            continue
        item = dict(crossing)
        item["green_onset"] = float(onset)
        key = (intersection, index, str(crossing["incoming"]),
               str(crossing["outgoing"]), float(onset))
        by_episode[key].append(item)

    for episode, rows in by_episode.items():
        rows.sort(key=lambda row: float(row["end"]))
        onset = episode[-1]
        first = rows[0]
        first_times = queued.get((str(first["vehicle"]), str(first["incoming"])), ())
        startup = float(first["end"]) - onset
        if 0.1 - 1e-9 <= startup <= 10.0 + 1e-9 and has_observation(
            first_times, onset - 5.0, onset
        ):
            eligible.append({
                "seed": seed, "metric": "startup", "value_seconds": startup,
                "type": normalize_type(str(first["type"])),
                "intersection": episode[0], "link_index": episode[1],
                "incoming": episode[2], "outgoing": episode[3],
                "green_onset": onset, "vehicle": first["vehicle"],
            })
        for previous, current in zip(rows, rows[1:]):
            headway = float(current["end"]) - float(previous["end"])
            current_times = queued.get(
                (str(current["vehicle"]), str(current["incoming"])), ()
            )
            if 0.1 - 1e-9 <= headway <= 5.0 + 1e-9 and has_observation(
                current_times, float(current["start"]) - 5.0, float(current["start"])
            ):
                eligible.append({
                    "seed": seed, "metric": "headway", "value_seconds": headway,
                    "type": normalize_type(str(current["type"])),
                    "intersection": episode[0], "link_index": episode[1],
                    "incoming": episode[2], "outgoing": episode[3],
                    "green_onset": onset, "vehicle": current["vehicle"],
                })

    trace = json.loads((directory / "trace_audit.json").read_text(encoding="utf-8"))
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    yellows = yellow_durations(signals)
    engineering = {
        "status_completed": status["status"] == "COMPLETED",
        "ticks": trace["ticks"],
        "physical_seconds": trace["end_time"] - trace["start_time"],
        "intersections": len(trace["intersections"]),
        "incoming_lanes": len(trace["incoming_lanes"]),
        "collision_ids": trace["collision_ids"],
        "teleport_fraction": (
            trace["teleport_ids"] / trace["departed_ids"] if trace["departed_ids"] else None
        ),
        "direct_green_violations": trace["direct_green_to_different_green_violations"],
        "yellow_runs": len(yellows),
        "yellow_min": min(yellows) if yellows else None,
        "yellow_max": max(yellows) if yellows else None,
        "copied_checkpoints_match": status["copied_checkpoints_match"],
        "registered_hashes_unchanged": status["registered_hashes_unchanged"],
        "harmful_error_count": status["harmful_error_count"],
    }
    engineering["passed"] = bool(
        engineering["status_completed"]
        and engineering["ticks"] == 18000
        and abs(engineering["physical_seconds"] - 1800.0) <= 1e-6
        and engineering["intersections"] == 16
        and engineering["collision_ids"] == 0
        and engineering["teleport_fraction"] is not None
        and engineering["teleport_fraction"] < 0.01
        and engineering["direct_green_violations"] == 0
        and engineering["yellow_runs"] > 0
        and abs(engineering["yellow_min"] - 3.0) <= 0.05
        and abs(engineering["yellow_max"] - 3.0) <= 0.05
        and engineering["copied_checkpoints_match"]
        and engineering["registered_hashes_unchanged"]
        and engineering["harmful_error_count"] == 0
    )
    return eligible, engineering


def summarize(seed: int, events: Sequence[Mapping[str, Any]], engineering: Mapping[str, Any]) -> Dict[str, Any]:
    values: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    strata: Dict[Tuple[str, str, int, str, str], Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    intersections = set()
    for row in events:
        metric, behavior = str(row["metric"]), str(row["type"])
        value = float(row["value_seconds"])
        values[(metric, behavior)].append(value)
        strata[(metric, str(row["intersection"]), int(row["link_index"]),
                str(row["incoming"]), str(row["outgoing"]))][behavior].append(value)
        intersections.add(str(row["intersection"]))

    counts = {
        metric: {behavior: len(values[(metric, behavior)])
                 for behavior in ("calm", "neutral", "aggressive")}
        for metric in ("startup", "headway")
    }
    medians = {
        metric: {behavior: median(values[(metric, behavior)])
                 if values[(metric, behavior)] else None
                 for behavior in ("calm", "neutral", "aggressive")}
        for metric in ("startup", "headway")
    }
    eligible_strata: Dict[str, List[bool]] = {"startup": [], "headway": []}
    for (metric, *_), grouped in strata.items():
        if len(grouped["calm"]) >= 3 and len(grouped["aggressive"]) >= 3:
            eligible_strata[metric].append(
                median(grouped["aggressive"]) < median(grouped["calm"])
            )
    direction_share = {
        metric: (sum(items) / len(items) if items else 0.0)
        for metric, items in eligible_strata.items()
    }
    availability = bool(
        all(counts["startup"][behavior] >= 30 for behavior in counts["startup"])
        and all(counts["headway"][behavior] >= 60 for behavior in counts["headway"])
        and len(intersections) == 16
        and len(eligible_strata["startup"]) >= 16
        and len(eligible_strata["headway"]) >= 16
    )
    mechanism = bool(
        medians["startup"]["calm"] is not None
        and medians["startup"]["aggressive"] is not None
        and medians["headway"]["calm"] is not None
        and medians["headway"]["aggressive"] is not None
        and reduction(medians["startup"]["calm"], medians["startup"]["aggressive"]) >= 0.05
        and reduction(medians["headway"]["calm"], medians["headway"]["aggressive"]) >= 0.05
        and direction_share["startup"] >= 0.60
        and direction_share["headway"] >= 0.60
    )
    return {
        "seed": seed,
        "engineering": dict(engineering),
        "event_count": len(events),
        "intersections_with_events": len(intersections),
        "counts": counts,
        "medians": medians,
        "eligible_strata": {key: len(value) for key, value in eligible_strata.items()},
        "aggressive_lower_share": direction_share,
        "availability_pass": availability,
        "mechanism_pass": mechanism,
        "passed": bool(engineering["passed"] and availability and mechanism),
    }


def main() -> None:
    output = SOURCE / "audit"
    if output.exists():
        raise FileExistsError("H22 audit output exists; preserve it")
    collection = json.loads((SOURCE / "status.json").read_text(encoding="utf-8"))
    if collection["status"] != "COMPLETED" or collection["failed"] != 0:
        raise RuntimeError("H22 collection is not complete")
    output.mkdir()
    all_events: List[Dict[str, Any]] = []
    summaries = []
    for seed in SEEDS:
        events, engineering = classify_seed(seed)
        all_events.extend(events)
        summaries.append(summarize(seed, events, engineering))
    with (output / "events.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["seed", "metric", "value_seconds", "type", "intersection",
                  "link_index", "incoming", "outgoing", "green_onset", "vehicle"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in all_events)
    passed = all(row["passed"] for row in summaries)
    decision = (
        "PASS_AUTHORIZE_UNTOUCHED_SEED_1403_REPLICATION"
        if passed else "FAIL_CLOSE_H22_FINE_GRAINED_SYNTHETIC_SERVICE_MEASUREMENT"
    )
    result = {
        "decision": decision,
        "passed": passed,
        "seeds": summaries,
        "held_out_seed_1403_read": False,
        "simulations": 2,
        "model_fits": 0,
        "policy_updates": 0,
        "controller_authorized": False,
        "training_authorized": False,
    }
    (output / "decision.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    lines = [
        "# H22 high-resolution service measurement result", "",
        "Decision: `{}`.".format(decision), "",
        "Seed 1403 was not read or simulated. No model was fitted and no policy was updated.", "",
    ]
    for row in summaries:
        lines.extend([
            "## Seed {}".format(row["seed"]), "",
            "- Engineering gate: `{}`".format(row["engineering"]["passed"]),
            "- Availability gate: `{}`".format(row["availability_pass"]),
            "- Mechanism gate: `{}`".format(row["mechanism_pass"]),
            "- Startup counts: `{}`".format(row["counts"]["startup"]),
            "- Headway counts: `{}`".format(row["counts"]["headway"]),
            "- Startup medians: `{}`".format(row["medians"]["startup"]),
            "- Headway medians: `{}`".format(row["medians"]["headway"]),
            "- Eligible strata: `{}`".format(row["eligible_strata"]),
            "- Aggressive-lower shares: `{}`".format(row["aggressive_lower_share"]),
            "",
        ])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"decision": decision, "events": len(all_events)}, sort_keys=True))


if __name__ == "__main__":
    main()
