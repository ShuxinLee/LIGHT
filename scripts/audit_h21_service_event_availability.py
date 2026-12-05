#!/usr/bin/env python3
"""Audit causal startup/headway availability on H21 training traces only."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_h21/residual_trace_v1"
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_h21/service_event_availability_v1"
PROTOCOL = ROOT / "experiments/h21-network-service-control/protocol_service_event_availability_v1.md"
NETWORK = ROOT / "data/raw_data/changsha4x4/changsha4x4.net.xml"
ROUTE = ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml"
SEEDS: Tuple[int, ...] = (907, 908)
TYPES: Tuple[str, ...] = ("behavior_calm", "behavior_neutral", "behavior_aggressive")
STEP = 0.5
QUEUE_WINDOW_SECONDS = 5.0
DISTANCE_METERS = 80.0
STOPPED_SPEED = 0.1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def is_green(state: str, link_index: int) -> bool:
    return 0 <= link_index < len(state) and state[link_index] in "Gg"


def green_onset(
    signal_by_time: Mapping[float, Mapping[str, str]],
    time_value: float,
    intersection: str,
    link_index: int,
) -> float | None:
    current = round(float(time_value), 3)
    state = signal_by_time.get(current, {}).get(intersection)
    if state is None or not is_green(state, link_index):
        return None
    onset = current
    while True:
        previous = round(onset - STEP, 3)
        previous_state = signal_by_time.get(previous, {}).get(intersection)
        if previous_state is None or not is_green(previous_state, link_index):
            return onset
        onset = previous


def has_queued_observation(
    observations: Sequence[float], start: float, end: float
) -> bool:
    return any(start - 1e-9 <= value <= end + 1e-9 for value in observations)


def network_lane_lengths(path: Path) -> Dict[str, float]:
    root = ET.parse(path).getroot()
    result: Dict[str, float] = {}
    for lane in root.iter("lane"):
        lane_id = lane.attrib.get("id")
        length = lane.attrib.get("length")
        if lane_id is not None and length is not None:
            result[str(lane_id)] = float(length)
    return result


def route_types(path: Path) -> Dict[str, str]:
    root = ET.parse(path).getroot()
    result: Dict[str, str] = {}
    for vehicle in root.findall("vehicle"):
        vehicle_id = str(vehicle.attrib["id"])
        if vehicle_id in result:
            raise ValueError(f"duplicate route vehicle {vehicle_id}")
        result[vehicle_id] = str(vehicle.attrib["type"])
    return result


def movement_key(event: Mapping[str, Any]) -> Tuple[str, int, str, str]:
    return (
        str(event["intersection"]),
        int(event["link_index"]),
        str(event["incoming"]),
        str(event["outgoing"]),
    )


def load_events(directory: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    with (directory / "movement_trace.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row["start"] = float(row["start"])
            row["end"] = float(row["end"])
            row["link_index"] = int(row["link_index"])
            events.append(row)
    return sorted(events, key=lambda item: (item["start"], item["end"], item["vehicle"]))


def load_causal_trace(
    directory: Path,
    incoming_by_vehicle: Mapping[str, set[str]],
    lane_lengths: Mapping[str, float],
) -> Tuple[Dict[float, Dict[str, str]], Dict[Tuple[str, str], List[float]], int]:
    signal_by_time: Dict[float, Dict[str, str]] = {}
    queued: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    rows = 0
    with (directory / "capture.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            state = row["state"]
            current_time = round(float(state["time"]), 3)
            signal_by_time[current_time] = {
                str(intersection): str(value["state"])
                for intersection, value in state["signals"].items()
            }
            for vehicle_id, lanes in incoming_by_vehicle.items():
                observation = state["vehicles"].get(vehicle_id)
                if observation is None:
                    continue
                lane = str(observation["lane"])
                if lane not in lanes or lane not in lane_lengths:
                    continue
                distance = lane_lengths[lane] - float(observation["position"])
                if -1e-6 <= distance <= DISTANCE_METERS and float(observation["speed"]) <= STOPPED_SPEED:
                    queued[(vehicle_id, lane)].append(current_time)
            rows += 1
    return signal_by_time, queued, rows


def classify_events(
    events: Sequence[Dict[str, Any]],
    signal_by_time: Mapping[float, Mapping[str, str]],
    queued: Mapping[Tuple[str, str], Sequence[float]],
    types: Mapping[str, str],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    enriched: List[Dict[str, Any]] = []
    for event in events:
        label = types.get(str(event["vehicle"]))
        if label not in TYPES:
            errors.append(f"unknown type for {event['vehicle']}")
            continue
        onset = green_onset(
            signal_by_time,
            float(event["start"]),
            str(event["intersection"]),
            int(event["link_index"]),
        )
        if onset is None or event["signal_before"] not in "Gg" or event["signal_after"] not in "Gg":
            continue
        item = dict(event)
        item["vehicle_type"] = label
        item["green_onset"] = onset
        item["movement"] = "|".join(map(str, movement_key(event)))
        enriched.append(item)

    by_episode: Dict[Tuple[Tuple[str, int, str, str], float], List[Dict[str, Any]]] = defaultdict(list)
    for event in enriched:
        by_episode[(movement_key(event), float(event["green_onset"]))].append(event)

    retained: List[Dict[str, Any]] = []
    for (movement, onset), episode in sorted(by_episode.items()):
        ordered = sorted(episode, key=lambda item: (item["end"], item["vehicle"]))
        for index, event in enumerate(ordered):
            observation_times = queued.get((str(event["vehicle"]), str(event["incoming"])), ())
            if index == 0:
                startup = float(event["end"]) - onset
                eligible = has_queued_observation(
                    observation_times, onset - QUEUE_WINDOW_SECONDS, onset
                )
                if eligible and 0.5 - 1e-9 <= startup <= 10.0 + 1e-9:
                    retained.append(
                        {
                            "event_kind": "startup",
                            "vehicle": event["vehicle"],
                            "vehicle_type": event["vehicle_type"],
                            "intersection": event["intersection"],
                            "movement": event["movement"],
                            "green_onset": onset,
                            "crossing_start": event["start"],
                            "crossing_end": event["end"],
                            "value_seconds": startup,
                            "causal_latest_time": max(
                                [value for value in observation_times if value <= onset + 1e-9],
                                default=onset,
                            ),
                        }
                    )
            if index > 0:
                previous = ordered[index - 1]
                headway = float(event["end"]) - float(previous["end"])
                eligible = has_queued_observation(
                    observation_times,
                    float(event["start"]) - QUEUE_WINDOW_SECONDS,
                    float(event["start"]),
                )
                if eligible and 0.5 - 1e-9 <= headway <= 5.0 + 1e-9:
                    retained.append(
                        {
                            "event_kind": "headway",
                            "vehicle": event["vehicle"],
                            "vehicle_type": event["vehicle_type"],
                            "intersection": event["intersection"],
                            "movement": event["movement"],
                            "green_onset": onset,
                            "crossing_start": event["start"],
                            "crossing_end": event["end"],
                            "value_seconds": headway,
                            "causal_latest_time": max(
                                [value for value in observation_times if value <= float(event["start"]) + 1e-9],
                                default=float(event["start"]),
                            ),
                        }
                    )
    return retained, errors


def reduction_percent(calm: float, aggressive: float) -> float:
    return (calm - aggressive) / calm * 100.0 if calm > 0 else float("-inf")


def summarize_seed(seed: int, events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, Dict[str, int]] = {}
    medians: Dict[str, Dict[str, float | None]] = {}
    strata: Dict[str, Dict[str, Any]] = {}
    intersections = sorted({str(event["intersection"]) for event in events})
    checks: Dict[str, bool] = {"all_intersections": len(intersections) == 16}
    for kind, minimum, minimum_strata in (("startup", 15, 8), ("headway", 30, 16)):
        kind_events = [event for event in events if event["event_kind"] == kind]
        counts[kind] = {}
        medians[kind] = {}
        for label in TYPES:
            values = [float(event["value_seconds"]) for event in kind_events if event["vehicle_type"] == label]
            counts[kind][label] = len(values)
            medians[kind][label] = statistics.median(values) if values else None
            checks[f"{kind}_{label}_count"] = len(values) >= minimum
        eligible: List[Dict[str, Any]] = []
        for movement in sorted({event["movement"] for event in kind_events}):
            calm = [float(event["value_seconds"]) for event in kind_events if event["movement"] == movement and event["vehicle_type"] == "behavior_calm"]
            aggressive = [float(event["value_seconds"]) for event in kind_events if event["movement"] == movement and event["vehicle_type"] == "behavior_aggressive"]
            if len(calm) >= 3 and len(aggressive) >= 3:
                eligible.append({
                    "movement": movement,
                    "calm_n": len(calm),
                    "aggressive_n": len(aggressive),
                    "calm_median": statistics.median(calm),
                    "aggressive_median": statistics.median(aggressive),
                    "aggressive_lower": statistics.median(aggressive) < statistics.median(calm),
                })
        sign_share = (
            sum(item["aggressive_lower"] for item in eligible) / len(eligible)
            if eligible
            else 0.0
        )
        strata[kind] = {"eligible_count": len(eligible), "aggressive_lower_share": sign_share, "rows": eligible}
        checks[f"{kind}_strata_count"] = len(eligible) >= minimum_strata
        calm_median = medians[kind]["behavior_calm"]
        aggressive_median = medians[kind]["behavior_aggressive"]
        checks[f"{kind}_pooled_reduction"] = bool(
            calm_median is not None
            and aggressive_median is not None
            and reduction_percent(float(calm_median), float(aggressive_median)) >= 5.0
        )
        checks[f"{kind}_strata_direction"] = sign_share >= 0.55
    return {
        "seed": seed,
        "retained_events": len(events),
        "intersections": intersections,
        "counts": counts,
        "medians": medians,
        "strata": strata,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    started = time.monotonic()
    if OUTPUT.exists():
        raise FileExistsError(f"preserving existing output: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    atomic_json(OUTPUT / "status.json", {"status": "RUNNING"})
    source_paths = [PROTOCOL, Path(__file__), NETWORK, ROUTE, SOURCE / "decision.json"]
    for seed in SEEDS:
        source_paths.extend(
            SOURCE / str(seed) / filename
            for filename in ("capture.jsonl", "movement_trace.jsonl", "trace_audit.json")
        )
    hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in source_paths}
    atomic_json(OUTPUT / "source_hashes.json", hashes)
    if not json.loads((SOURCE / "decision.json").read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("source trace gate failed")

    lane_lengths = network_lane_lengths(NETWORK)
    types = route_types(ROUTE)
    all_rows: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    integrity_errors: List[str] = []
    for seed in SEEDS:
        directory = SOURCE / str(seed)
        raw_events = load_events(directory)
        incoming_by_vehicle: Dict[str, set[str]] = defaultdict(set)
        for event in raw_events:
            incoming_by_vehicle[str(event["vehicle"])].add(str(event["incoming"]))
        signals, queued, capture_rows = load_causal_trace(directory, incoming_by_vehicle, lane_lengths)
        events, errors = classify_events(raw_events, signals, queued, types)
        for event in events:
            event["seed"] = seed
            if float(event["causal_latest_time"]) > float(event["crossing_start"]) + 1e-9:
                errors.append(f"future eligibility timestamp {event['vehicle']}")
        integrity_errors.extend(f"seed {seed}: {error}" for error in errors)
        summary = summarize_seed(seed, events)
        summary["capture_rows"] = capture_rows
        summary["raw_crossings"] = len(raw_events)
        summaries.append(summary)
        all_rows.extend(events)

    event_fields = [
        "seed", "event_kind", "vehicle", "vehicle_type", "intersection", "movement",
        "green_onset", "crossing_start", "crossing_end", "value_seconds", "causal_latest_time",
    ]
    with (OUTPUT / "events.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in event_fields} for row in all_rows)

    hashes_unchanged = all(sha256(ROOT / relative) == expected for relative, expected in hashes.items())
    passed = not integrity_errors and hashes_unchanged and all(summary["passed"] for summary in summaries)
    result = {
        "audit": "H21_CONTROLLED_BEHAVIOR_SERVICE_EVENT_AVAILABILITY_V1",
        "decision": (
            "PASS_AUTHORIZE_FRESH_SERVICE_CONTROLLER_ACTION_RELEVANCE_AUDIT"
            if passed
            else "FAIL_CLOSE_H21_OBSERVATION_HISTORY_SERVICE_EVENT_FAMILY"
        ),
        "passed": passed,
        "seeds": list(SEEDS),
        "evaluation_seed_909_read": False,
        "simulations": 0,
        "model_fits": 0,
        "policy_updates": 0,
        "source_hashes_unchanged": hashes_unchanged,
        "integrity_errors": integrity_errors,
        "summaries": summaries,
        "seconds": time.monotonic() - started,
        "control_benefit": "UNTESTED",
    }
    atomic_json(OUTPUT / "decision.json", result)
    atomic_json(OUTPUT / "status.json", {"status": "COMPLETED", "passed": passed})
    lines = [
        "# H21 controlled behavior service-event availability audit",
        "",
        f"Decision: `{result['decision']}`.",
        "",
        "This read-only audit used training traces 907/908 only. It performed no simulation, model fit or policy update and did not read evaluation seed 909.",
        "",
    ]
    for summary in summaries:
        lines.extend([
            f"## Seed {summary['seed']}",
            "",
            f"Retained events: {summary['retained_events']}; contributing intersections: {len(summary['intersections'])}/16.",
            "",
            "| Event | Calm n/median | Neutral n/median | Aggressive n/median | Eligible strata | Aggressive-lower share |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for kind in ("startup", "headway"):
            values = summary["medians"][kind]
            counts = summary["counts"][kind]
            strata = summary["strata"][kind]
            lines.append(
                f"| {kind} | {counts['behavior_calm']}/{values['behavior_calm']} | "
                f"{counts['behavior_neutral']}/{values['behavior_neutral']} | "
                f"{counts['behavior_aggressive']}/{values['behavior_aggressive']} | "
                f"{strata['eligible_count']} | {strata['aggressive_lower_share']:.3f} |"
            )
        failed = [name for name, value in summary["checks"].items() if not value]
        lines.extend(["", f"Failed checks: {failed if failed else 'none'}.", ""])
    lines.extend([
        "## Scope",
        "",
        "A pass would authorize only a new fresh-seed action-relevance protocol. A failure closes this H21 family. This audit does not establish traffic-control improvement or satisfy the dual 10% acceptance criterion.",
    ])
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
