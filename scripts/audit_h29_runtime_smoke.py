"""Independent raw arithmetic audit; does not call the feature/reward reducers."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_h29/intended_movement_smoke_v1"


def main() -> None:
    import numpy as np
    checks: dict[str, bool] = {}
    counts: dict[str, Any] = {}
    registration = json.loads((OUTPUT / "registration.json").read_text(encoding="utf-8"))
    lane_edges = {lane.attrib["id"]: edge.attrib["id"]
                  for edge in ET.parse(ROOT / registration["settings"]["network_file"]).getroot().findall("edge")
                  for lane in edge.findall("lane")}
    for name, expected in registration["hashes"].items():
        checks[f"hash:{name}"] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
    for name, expected in registration["library_hashes"].items():
        checks[f"library_hash:{name}"] = hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
    runtimes = []
    initial_snapshots = []
    for run in registration["runs"]:
        directory = ROOT / run["output_dir"]
        prefix = run["run_name"] + ":"
        path = directory / "runtime.json"
        if not path.exists():
            checks[prefix + "runtime_available"] = False
            continue
        runtime = json.loads(path.read_text(encoding="utf-8"))
        runtimes.append(runtime)
        for field in ("phase_errors", "collisions", "teleports", "route_mismatches", "type_mismatches",
                      "short_yellow", "direct_green_change", "halting_count_max_difference"):
            checks[prefix + field] = runtime[field] == 0
        checks[prefix + "signal_boundaries"] = all(runtime["boundaries"].values())
        checks[prefix + "budget"] = runtime["transitions"] == 480 and runtime["optimizer_steps"] == 27 and runtime["replay_size"] == 480
        checks[prefix + "capacity"] = runtime["parameter_count"] == 2222
        checks[prefix + "real_train_updates"] = runtime["train"]["updates"] == 27 and runtime["train"]["weights_start"] != runtime["train"]["weights_end"]
        checks[prefix + "evaluation_frozen"] = runtime["test"]["updates"] == 0 and runtime["test"]["weights_start"] == runtime["test"]["weights_end"]
        checks[prefix + "behavior_gradient"] = runtime["behavior_columns_changed"] == (run["arm"] == "bh_apc_ddqn")
        checks[prefix + "loss_finite"] = len(runtime["loss"]) == 27 and all(math.isfinite(value) for value in runtime["loss"])
        for mode in ("train", "test"):
            mapping = json.loads((directory / f"mapping_{mode}.json").read_text(encoding="utf-8"))
            valid = len(mapping) == 16
            for node in mapping:
                rebuilt = []
                for state in node["green_states"]:
                    pairs = {tuple(node["controlled_links"][index][0][:2])
                             for index, signal in enumerate(state)
                             if signal in ("G", "s") and node["controlled_links"][index]}
                    rebuilt.append([tuple(pair) in pairs for pair in node["movements"]])
                valid &= len(rebuilt) == 4 and rebuilt == node["phase_mask"] and all(any(row) for row in rebuilt)
            checks[prefix + mode + "_native_mapping"] = valid
        native_pairs = {node["intersection_id"]: node["movements"] for node in mapping}
        snapshots = [json.loads((directory / f"initial_snapshot_{i}.json").read_text(encoding="utf-8")) for i in (0, 1)]
        initial_snapshots.append(snapshots)
        rows = [json.loads(line) for line in (directory / "observations.jsonl").open(encoding="utf-8")]
        checks[prefix + "decision_count"] = len(rows) == 60
        feature_error, reward_error, mass_error = 0.0, 0.0, 0.0
        assigned_mass, exact_mass, known_mass, nonzero_b = 0.0, 0.0, 0.0, 0
        exclusions = 0
        disagreement_mass = 0.0
        node_ids = set()
        for row in rows:
            checks[prefix + f"clock_{row['mode']}_{row['decision']}"] = all(abs(node["time"] - row["decision"] * 10) < 1e-8 for node in row["raw"])
            for node in row["raw"]:
                node_ids.add(node["intersection_id"])
                mass = 0.0
                vehicle_mass: dict[str, float] = {}
                exclusions += len(node["excluded"])
                for index, movement in enumerate(node["movements"]):
                    records = movement["records"]
                    total = sum(record["weight"] for record in records)
                    mass += total
                    assigned_mass += total
                    for record in records:
                        vehicle_mass[record["vehicle"]] = vehicle_mass.get(record["vehicle"], 0.0) + record["weight"]
                        exact_mass += record["weight"] * (record["attribution"] == "current_tls_intent")
                        known_mass += record["weight"] * (record["style"] in (0, 1, 2))
                        disagreement_mass += record["weight"] * (record["attribution"] == "current_lane_link_disagreement_fallback")
                        if record["attribution"] == "current_tls_intent":
                            observed = record["observed_next_tls_pair"]
                            valid_intent = (record["first_tls_id"] == node["intersection_id"] and
                                            observed == native_pairs[node["intersection_id"]][index] and
                                            lane_edges[observed[0]] == lane_edges[record["lane"]] == record["incoming_edge"])
                            checks[prefix + "exact_first_tls_intent_identity"] = checks.get(prefix + "exact_first_tls_intent_identity", True) and valid_intent
                    def mean(field: str, group: list[dict[str, Any]]) -> float:
                        data = [(value["weight"], value[field]) for value in group if value[field] is not None]
                        return sum(w * v for w, v in data) / sum(w for w, _ in data) if data else 0.0
                    pooled = [mean("speed_ratio", records), max(-1, min(1, mean("accel", records) / 3)),
                              max(0, min(1, mean("gap", records) / 50))]
                    expected = [min(10, sum(r["weight"] for r in records if r["speed"] < 0.1) / 20),
                                min(10, movement["receiving"]["stopped"] / 20), min(10, total / 20),
                                min(10, movement["receiving"]["count"] / 20),
                                min(10, sum(r["weight"] for r in records if r["speed"] >= 0.1 and r["distance"] <= 10 * r["speed"]) / 20),
                                *pooled, float(movement["served"]), min(1, movement["phase_age"] / 60)]
                    feature_error = max(feature_error, max(abs(a - b) for a, b in zip(expected, node["traffic"][index])))
                    block = [0.0] * 15
                    known = [r for r in records if r["style"] in (0, 1, 2)]
                    n = sum(r["weight"] for r in known)
                    for style in range(3):
                        group = [r for r in known if r["style"] == style]
                        if not group:
                            continue
                        block[style] = sum(r["weight"] for r in group) / n
                        block[3 + style] = mean("speed_ratio", group) - pooled[0]
                        block[6 + style] = max(-1, min(1, mean("accel", group) / 3)) - pooled[1]
                        if any(r["gap"] is not None for r in group):
                            block[9 + style] = min(1, mean("gap", group) / 50) - pooled[2]
                        block[12 + style] = 1
                    feature_error = max(feature_error, max(abs(a - b) for a, b in zip(block, node["behavior"][index])))
                    nonzero_b += any(block)
                mass_error = max(mass_error, abs(mass - node["seen"] + len(node["excluded"])),
                                 max([abs(value - 1) for value in vehicle_mass.values()] or [0]))
            for reward in row["reward_raw"]:
                means = [sum(road) / len(road) for road in reward["incoming_detector_queue"]]
                pressure = sum(reward["incoming_counts"]) - sum(reward["outgoing_counts"])
                lanes = len(reward["incoming_counts"]) + len(reward["outgoing_counts"])
                expected_reward = float(np.float32(max(-200, min(200, -sum(means) / len(means) - abs(pressure) / max(1, lanes)))))
                reward_error = max(reward_error, abs(expected_reward - reward["actual_reward"]))
        checks[prefix + "features_rebuilt"] = feature_error < 1e-5
        checks[prefix + "reward_rebuilt"] = reward_error < 1e-5
        checks[prefix + "mass_conserved"] = mass_error < 1e-7
        checks[prefix + "full_node_coverage"] = len(node_ids) == 16
        checks[prefix + "exact_observable_intent_availability"] = assigned_mass > 0 and exact_mass / assigned_mass >= 0.95
        checks[prefix + "known_labels"] = assigned_mass > 0 and known_mass / assigned_mass >= 0.9
        checks[prefix + "behavior_present"] = nonzero_b > 0
        by_mode: dict[str, list[tuple[float, float]]] = {"train": [], "test": []}
        metric_error = 0.0
        previous_states: dict[tuple[str, str], str] = {}
        yellow_start: dict[tuple[str, str], float] = {}
        safety_errors = 0
        for line in (directory / "ticks.jsonl").open(encoding="utf-8"):
            tick = json.loads(line)
            mode = tick["mode"]
            expected_time = (len(by_mode[mode]) + 1) * 0.5
            if abs(tick["time"] - expected_time) > 1e-8:
                safety_errors += 1
            queues, delays = [], []
            for node, value in tick["nodes"].items():
                queue = 0
                road_delays = []
                for road in value["roads"]:
                    lane_delays = []
                    for lane in road:
                        record = tick["lanes"][lane]
                        halted = sum(speed < 0.1 for speed in record["speeds"])
                        safety_errors += halted != record["halting"]
                        queue += halted
                        speeds = record["speeds"]
                        lane_delays.append(1 - sum(speeds) / len(speeds) / record["limit"] if speeds else 0)
                    road_delays.append(sum(lane_delays) / len(lane_delays))
                delay = sum(road_delays) / len(road_delays)
                metric_error = max(metric_error, abs(queue - value["queue"]), abs(delay - value["delay"]))
                queues.append(queue)
                delays.append(delay)
                key = (mode, node)
                state = tick["states_before"][node]
                old = previous_states.get(key, state)
                if "y" in state and "y" not in old:
                    yellow_start[key] = tick["time"] - 0.5
                if "y" not in state and "y" in old:
                    safety_errors += abs(tick["time"] - 0.5 - yellow_start.pop(key) - 3) > 1e-8
                if state != old and "y" not in state and "y" not in old:
                    safety_errors += 1
                previous_states[key] = state
            q, d = sum(queues) / 16, sum(delays) / 16
            metric_error = max(metric_error, abs(q - tick["queue"]), abs(d - tick["delay"]))
            by_mode[mode].append((q, d))
        for mode, ticks in by_mode.items():
            checks[prefix + mode + "_ticks"] = len(ticks) == 600
            for index, field in enumerate(("queue", "delay")):
                metric_error = max(metric_error, abs(sum(value[index] for value in ticks) / len(ticks) - runtime[mode][field]))
        checks[prefix + "metric_arithmetic"] = metric_error < 1e-7
        checks[prefix + "raw_safety_and_clock"] = safety_errors == 0
        counts[run["run_name"]] = {"feature_max_error": feature_error, "reward_max_error": reward_error,
                                   "metric_max_error": metric_error, "assigned_mass": assigned_mass,
                                   "exact_attribution_ratio": exact_mass / assigned_mass,
                                   "known_label_ratio": known_mass / assigned_mass,
                                   "lane_link_disagreement_fallback_mass": disagreement_mass,
                                   "excluded_current_link_records": exclusions, "nonzero_behavior_movements": nonzero_b}
    checks["both_runtimes"] = len(runtimes) == 2
    if len(runtimes) == 2:
        checks["same_initial_tensors"] = runtimes[0]["initial_weight_hash"] == runtimes[1]["initial_weight_hash"]
        checks["same_initial_raw_traffic_and_Q"] = initial_snapshots[0] == initial_snapshots[1]
    decision = {"passed": all(checks.values()), "checks": checks, "counts": counts,
                "screen_authorized": False, "formal_authorized": False, "control_benefit_established": False,
                "next": "separate_bounded_baseline_ablation_preregistration" if all(checks.values()) else "stop_and_classify_engineering_failures"}
    path = OUTPUT / "independent_audit.json"
    if path.exists():
        raise RuntimeError("independent audit exists; preserve it, do not overwrite")
    path.write_text(json.dumps(decision, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"passed": decision["passed"], "checks": len(checks),
                      "failures": [key for key, value in checks.items() if not value], "counts": counts}))
    if not decision["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
