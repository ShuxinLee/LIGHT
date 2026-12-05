"""Offline event-level audit for B22 final-test teleport starts."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
import statistics
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs/behavior_signal_summary/b22_baselines/screen_v1"
OUT = SCREEN / "safety_congestion_audit_v1"


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def load_vehicle_map(path: Path) -> dict[str, dict[str, Any]]:
    root = ET.parse(path).getroot()
    result: dict[str, dict[str, Any]] = {}
    for vehicle in root.findall("vehicle"):
        route = vehicle.find("route")
        edges = route.attrib.get("edges", "").split() if route is not None else []
        result[vehicle.attrib["id"]] = {
            "depart": float(vehicle.attrib["depart"]),
            "vehicle_type": vehicle.attrib.get("type", ""),
            "route_edges": " ".join(edges),
            "route_edge_count": len(edges),
            "origin_edge": edges[0] if edges else "",
            "destination_edge": edges[-1] if edges else "",
        }
    return result


def nonempty_array(line: str, key: str) -> bool:
    marker = f'"{key}": []'
    return f'"{key}":' in line and marker not in line


def main() -> None:
    registration = json.loads((SCREEN / "registration.json").read_text())
    route_maps: dict[Path, dict[str, dict[str, Any]]] = {}
    events: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for spec in registration["runs"]:
        directory = SCREEN / spec["run_name"]
        decision = json.loads((directory / "decision.json").read_text())
        runtime = json.loads((directory / "runtime.json").read_text())
        sim = json.loads((ROOT / spec["sim_config"]).read_text())
        route_path = ROOT / sim["dir"] / sim["flowFile"]
        if route_path not in route_maps:
            route_maps[route_path] = load_vehicle_map(route_path)
        vehicles = route_maps[route_path]
        step_path = ROOT / runtime["final_test_step_log"]
        departed: set[str] = set()
        teleported: set[str] = set()
        teleport_start_count = 0
        event_times: list[float] = []
        event_steps = 0
        line_count = 0
        with step_path.open(errors="replace") as stream:
            for line in stream:
                line_count += 1
                has_departures = nonempty_array(line, "departed_ids")
                has_teleports = nonempty_array(line, "teleport_start_ids")
                if not has_departures and not has_teleports:
                    continue
                record = json.loads(line)
                safety = record["signal_safety"]
                departed.update(map(str, safety.get("departed_ids", [])))
                current = list(map(str, safety.get("teleport_start_ids", [])))
                if not current:
                    continue
                teleport_start_count += len(current)
                event_steps += 1
                event_times.append(float(record["t"]))
                densities = [float(value) for value in record.get("lane_density_veh_per_km", {}).values()]
                for vehicle_id in current:
                    teleported.add(vehicle_id)
                    vehicle = vehicles.get(vehicle_id, {})
                    events.append({
                        "run_name": spec["run_name"],
                        "method": spec["method"],
                        "seed": spec["seed"],
                        "time_seconds": float(record["t"]),
                        "vehicle_id": vehicle_id,
                        "vehicle_type": vehicle.get("vehicle_type", "UNMAPPED"),
                        "depart_seconds": vehicle.get("depart", ""),
                        "elapsed_since_depart_seconds": (
                            float(record["t"]) - float(vehicle["depart"])
                            if vehicle else ""
                        ),
                        "origin_edge": vehicle.get("origin_edge", ""),
                        "destination_edge": vehicle.get("destination_edge", ""),
                        "route_edge_count": vehicle.get("route_edge_count", ""),
                        "route_edges": vehicle.get("route_edges", ""),
                        "stopped_vehicle_count": record.get("stopped_vehicle_count", ""),
                        "max_lane_density_veh_per_km": max(densities) if densities else "",
                        "mean_lane_density_veh_per_km": statistics.mean(densities) if densities else "",
                        "explicit_reason": "UNAVAILABLE_IN_EXISTING_LOG",
                    })
        if teleport_start_count != int(decision["final_test_teleports"]):
            raise RuntimeError(
                f"Teleport count mismatch for {spec['run_name']}: "
                f"{teleport_start_count} != {decision['final_test_teleports']}"
            )
        summaries.append({
            "run_name": spec["run_name"],
            "method": spec["method"],
            "seed": spec["seed"],
            "final_test_records": line_count,
            "departed_unique": len(departed),
            "teleport_start_count": teleport_start_count,
            "teleport_unique": len(teleported),
            "teleport_fraction_departed_pct": (
                len(teleported) / len(departed) * 100 if departed else 0.0
            ),
            "event_steps": event_steps,
            "first_event_seconds": min(event_times) if event_times else "",
            "last_event_seconds": max(event_times) if event_times else "",
            "decision_teleport_count": decision["final_test_teleports"],
            "safety_eligible": decision["safety_eligible"],
            "queue": decision["metrics"]["queue"],
            "delay": decision["metrics"]["delay"],
            "travel_time": decision["travel_time"],
            "throughput": decision["throughput"],
        })
    event_fields = [
        "run_name", "method", "seed", "time_seconds", "vehicle_id", "vehicle_type",
        "depart_seconds", "elapsed_since_depart_seconds", "origin_edge",
        "destination_edge", "route_edge_count", "route_edges", "stopped_vehicle_count",
        "max_lane_density_veh_per_km", "mean_lane_density_veh_per_km", "explicit_reason",
    ]
    write_csv(OUT / "teleport_events.csv", events, event_fields)
    write_csv(OUT / "run_summary.csv", summaries, list(summaries[0]))
    method_rows: list[dict[str, Any]] = []
    for method in sorted({row["method"] for row in summaries}):
        subset = [row for row in summaries if row["method"] == method]
        method_events = [row for row in events if row["method"] == method]
        type_counts = Counter(str(row["vehicle_type"]) for row in method_events)
        method_rows.append({
            "method": method,
            "runs": len(subset),
            "teleport_starts_total": sum(int(row["teleport_start_count"]) for row in subset),
            "teleport_unique_total": sum(int(row["teleport_unique"]) for row in subset),
            "teleport_fraction_departed_mean_pct": statistics.mean(
                float(row["teleport_fraction_departed_pct"]) for row in subset
            ),
            "teleport_fraction_departed_max_pct": max(
                float(row["teleport_fraction_departed_pct"]) for row in subset
            ),
            "zero_teleport_runs": sum(int(row["teleport_unique"]) == 0 for row in subset),
            "calm_teleports": type_counts["behavior_calm"],
            "neutral_teleports": type_counts["behavior_neutral"],
            "aggressive_teleports": type_counts["behavior_aggressive"],
            "explicit_reason_available": False,
        })
    write_csv(OUT / "method_summary.csv", method_rows, list(method_rows[0]))
    decision = {
        "status": "COMPLETED",
        "runs_audited": len(summaries),
        "events_audited": len(events),
        "event_counts_match_decisions": True,
        "explicit_teleport_reason_available": False,
        "screen_gate_unchanged": "ZERO_FINAL_TEST_TELEPORTS",
        "strongest_baseline_confirmed": False,
        "next": "freeze_checkpoint_only_diagnostic_replay",
    }
    write_json(OUT / "decision.json", decision)
    leading = next(row for row in method_rows if row["method"] == "shared_ppo_lc")
    report = [
        "# B22 safety and congestion audit",
        "",
        f"Audited {len(summaries)} runs and {len(events)} final-test teleport starts.",
        "Every event count matches its frozen run decision. No seed was removed.",
        "",
        "## Key finding",
        "",
        f"Shared-PPO-LC recorded {leading['teleport_starts_total']} starts involving "
        f"{leading['teleport_unique_total']} per-run unique vehicles across three tests; "
        f"its maximum per-seed fraction of departed vehicles was "
        f"{leading['teleport_fraction_departed_max_pct']:.4f}%. This is much smaller "
        "than several other learned methods but still fails the preregistered zero-event gate.",
        "",
        "The step logs identify event time and vehicle ID but do not contain SUMO's explicit",
        "teleport reason. Counts and congestion correlations cannot distinguish a jam from a",
        "wrong-lane or yield cause. The reason is therefore marked UNAVAILABLE_IN_EXISTING_LOG.",
        "",
        "## Decision",
        "",
        "Do not promote or retrain a candidate yet. Freeze a checkpoint-only diagnostic replay",
        "with SUMO warnings enabled for Shared-PPO-LC, PPO, MaxPressure and FixedTime, retaining",
        "the same OD, departures, route paths, actions, rewards and final-test duration.",
    ]
    (OUT / "summary_report.md").write_text("\n".join(report) + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
