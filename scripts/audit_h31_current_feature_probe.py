"""Independent reconstruction of H31B1 raw current features and native metrics."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp


def rebuild_features(raw: dict, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, bs, ms = [], [], []
    for index, phase in enumerate(raw["phases"]):
        links = [tuple(p) for p in phase["links"]]
        ins, outs = {p[0] for p in links}, {p[1] for p in links}
        ci = sum(raw["lanes"][p]["length"] for p in ins) / scale
        co = sum(raw["lanes"][p]["length"] for p in outs) / scale
        masses = np.array([sum(a["weight"] for a in v["assignment"] if tuple(a["pair"]) in links) for v in raw["vehicles"]])
        total = float(masses.sum())
        slow = sum(m * (v["speed"] < .1) for m, v in zip(masses, raw["vehicles"]))
        ratio = sum(m * v["speed_ratio"] for m, v in zip(masses, raw["vehicles"]))
        distance = sum(m * v["distance_ratio"] for m, v in zip(masses, raw["vehicles"]))
        receive = sum(len(raw["lanes"][p]["speeds"]) for p in outs)
        receive_slow = sum(sum(speed < .1 for speed in raw["lanes"][p]["speeds"]) for p in outs)
        xs.append([slow / ci, total / ci, ratio / total if total else 0, receive / co,
                   receive_slow / co, 1 - slow / total if total else 0,
                   distance / total if total else 0, (total - receive) / ci,
                   int(not raw["in_yellow"] and index == raw["current_green"]), min(1, raw["phase_age"] / 60)])
        available = total > 0 and all(v["style"] in (0, 1, 2) for m, v in zip(masses, raw["vehicles"]) if m > 0)
        bs.append([sum(m for m, v in zip(masses, raw["vehicles"]) if v["style"] == k) / total - 1 / 3 for k in range(3)] if available else [0, 0, 0])
        ms.append(available)
    return np.array(xs), np.array(bs), np.array(ms)


def rebuild_tick(row: dict) -> tuple[float, float, list[float]]:
    queues, delays, rewards = [], [], []
    for node in row["nodes"].values():
        queues.append(sum(sum(v < .1 for v in row["lanes"][lane]["speeds"]) for road in node["roads"] for lane in road))
        road_means = []
        for road in node["roads"]:
            lane_means = []
            for lane in road:
                record = row["lanes"][lane]
                lane_means.append(1 - sum(record["speeds"]) / len(record["speeds"]) / record["limit"] if record["speeds"] else 0.)
            road_means.append(sum(lane_means) / len(lane_means))
        delays.append(sum(road_means) / len(road_means))
    for raw in row["reward_raw"]:
        road_queue = [sum(road) / len(road) for road in raw["incoming_detector_queue"]]
        q = sum(road_queue) / len(road_queue)
        pressure = sum(raw["incoming_counts"]) - sum(raw["outgoing_counts"])
        reward = -q - abs(pressure) / max(1, len(raw["incoming_counts"]) + len(raw["outgoing_counts"]))
        rewards.append(float(np.float32(min(200, max(-200, reward)))))
    return sum(queues) / len(queues), sum(delays) / len(delays), rewards


def main() -> None:
    cfg = json.loads((ROOT / "experiments/h31-reference-constrained-variational/current_feature_probe_settings_v1.json").read_text())
    out = ROOT / cfg["output_root"]; reg = json.loads((out / "registration.json").read_text())
    receipt = out / "runtime_receipts"
    checks: dict[str, bool] = {}
    for p, h in reg["hashes"].items(): checks["source_hash:" + p] = digest(ROOT / p) == h
    for p, h in {**reg["runtime_hashes"], **reg["library_hashes"]}.items(): checks["runtime_library:" + p] = digest(Path(p)) == h
    sync = json.loads((out / "sync_manifest.json").read_text())
    for p, h in sync["hashes"].items(): checks["output_hash:" + p] = digest(ROOT / p) == h
    checks["protected_checks"] = all(reg["protected_checks"].values())
    result_path = receipt / "result.json"
    complete = result_path.exists()
    result = json.loads((result_path if complete else receipt / "partial_result.json").read_text())
    checks["complete_raw"] = complete
    ticks = [json.loads(line) for line in (receipt / "ticks.jsonl").read_text().splitlines()]
    obs = [json.loads(line) for line in (receipt / "observations.jsonl").read_text().splitlines()]
    cases = re.search(r"Ran (\d+) tests", (out / "software_tests.log").read_text())
    checks["fixture_accounting"] = bool(cases and int(cases[1]) == 72 and (out / "software_tests.log").read_text().rstrip().endswith("OK"))
    checks["600_ticks"] = len(ticks) == result["actual_ticks"] == 600
    checks["30_decisions"] = len(obs) == result["complete_intervals"] == 30
    checks["all_models_frozen"] = result.get("initial_weight_hashes") == result.get("final_weight_hashes")
    static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
              for v in ET.parse(receipt / "inputs/traffic.rou.xml").getroot().findall("vehicle")}
    metric_error, feature_error, known_intent, mass, exclusions = 0., 0., 0., 0., 0
    signed = []; negative_node_delays = 0; rebuilt_rewards = []
    yellow_ticks: dict[str, int] = {}; previous: dict = {}; clock_errors = 0
    route_errors = collisions = teleports = 0
    for index, row in enumerate(ticks):
        checks[f"tick_clock:{index}"] = abs(row["time"] - (index + 1) * .5) <= 1e-9
        q, d, r = rebuild_tick(row); rebuilt_rewards.append(r); signed.append(d)
        metric_error = max(metric_error, abs(q - row["queue"]), abs(d - row["delay"]),
                           max(abs(a - b["actual_reward"]) for a, b in zip(r, row["reward_raw"])))
        checks[f"nodes:{index}"] = len(row["nodes"]) == 16
        for lane, item in row["lanes"].items():
            checks[f"halting:{index}:{lane}"] = item["halting"] == sum(speed < .1 for speed in item["speeds"])
        negative_node_delays += sum(v["delay"] < 0 for v in row["nodes"].values())
        for v, guard in row["route_type_guards"].items():
            route_errors += int(v not in static or guard["edges"] != static[v][0] or guard["type"] != static[v][1])
        collisions += len(row["collisions"]); teleports += len(row["teleports"])
        for node, state in row["phases_after"].items():
            yellow = "y" in state["state"].lower()
            checks[f"yellow_flag:{index}:{node}"] = yellow == (state["target"] is not None)
            if yellow: yellow_ticks[node] = yellow_ticks.get(node, 0) + 1
            elif yellow_ticks.get(node, 0):
                checks[f"yellow_duration:{index}:{node}"] = yellow_ticks.pop(node) * .5 >= 3 - 1e-9
            if not yellow and complete:
                checks[f"native_state:{index}:{node}"] = state["state"] == result["native_phase_states"][node][state["green"]]
            if node in previous:
                old = previous[node]
                if old["state"] == state["state"]:
                    clock_errors += abs(state["age"] - old["age"] - .5) > 1e-9
                else:
                    clock_errors += abs(state["age"] - .5) > 1e-9
                    if old["target"] is None and state["target"] is None and old["green"] != state["green"]:
                        clock_errors += 1
            previous[node] = state
    for row in obs:
        decision = row["decision"]
        checks[f"interval_actions:{decision}"] = len(row["actions"]) == 16 and all(isinstance(a, int) and 0 <= a < 4 for a in row["actions"])
        interval = np.array(rebuilt_rewards[decision * 20:(decision + 1) * 20]).mean(0)
        metric_error = max(metric_error, float(np.max(abs(interval - row["interval_mean_reward"]))))
        checks[f"initial_equal_and_no_updates:{decision}"] = row["initial_outputs_identical"] and row["learning_updates"] == 0 and row["weight_hashes"] == result["initial_weight_hashes"]
        for raw in row["raw"]:
            node = raw["intersection_id"]
            checks[f"feature_clock:{decision}:{node}"] = abs(raw["time"] - decision * 10) < 1e-9
            x, b, m = rebuild_features(raw, cfg["storage_vehicle_metres"])
            feature_error = max(feature_error, float(np.max(abs(x - raw["common"]))), float(np.max(abs(b - raw["style"]))))
            checks[f"label_mask:{decision}:{node}"] = np.array_equal(m, raw["label_available"])
            union = {tuple(pair) for phase in raw["phases"] for pair in phase["links"]}
            for phase in raw["phases"]:
                actual = {tuple(raw["controlled_links"][i][0][:2]) for i, state in enumerate(phase["state"])
                          if state in ("G", "s") and i < len(raw["controlled_links"]) and raw["controlled_links"][i]}
                checks[f"phase_mask:{decision}:{node}:{phase['action']}"] = actual == {tuple(pair) for pair in phase["links"]}
            exclusions += len(raw["excluded"])
            ins = {pair[0] for pair in union}
            checks[f"vehicle_accounting:{decision}:{node}"] = len(raw["vehicles"]) + len(raw["excluded"]) == sum(len(raw["lanes"][p]["speeds"]) for p in ins)
            for v in raw["vehicles"]:
                key = f"{decision}:{node}:{v['vehicle']}"
                weights = [a["weight"] for a in v["assignment"]]
                checks["assignment_mass:" + key] = bool(weights) and abs(sum(weights) - 1) <= 1e-10 and all(w > 0 for w in weights)
                checks["assignment_union:" + key] = all(tuple(a["pair"]) in union for a in v["assignment"])
                checks["style_source:" + key] = v["style"] == cfg["style_types"].get(v["type_id"]) and v["label_source"] == "PRIVILEGED_CONTROLLED_INPUT"
                lane = raw["lanes"][v["lane"]]
                feature_error = max(feature_error, abs(v["speed_ratio"] - v["speed"] / lane["limit"]),
                    abs(v["distance_ratio"] - max(0, lane["length"] - v["position"]) / lane["length"]))
                if v["attribution"] == "current_first_tls_intent":
                    first = v["first_tls"]
                    pair = raw["controlled_links"][int(first[1])][0][:2]
                    checks["first_tls_intent:" + key] = first[0] == node and len(v["assignment"]) == 1 and v["assignment"][0]["pair"] == pair
                    known_intent += 1
                mass += 1
    checks["feature_error"] = feature_error <= cfg["feature_tolerance"]
    checks["metric_reward_error"] = metric_error <= cfg["metric_tolerance"]
    checks["phase_clock"] = clock_errors == 0
    checks["zero_safety_route_type"] = route_errors == collisions == teleports == 0
    checks["reported_safety_rebuilt"] = (route_errors, collisions, teleports) == (result["route_type_errors"], result["colliding_vehicle_ids"], result["teleport_start_ids"])
    checks["intent_coverage"] = mass > 0 and known_intent / mass >= cfg["intent_coverage_minimum"]
    checks["native_boundary"] = all(result.get("boundaries", {}).values()) and bool(result.get("boundaries"))
    summary = {"status": "REFERENCE_ENGINEERING_PASS" if all(checks.values()) else "ENGINEERING_FAIL",
       "checks": checks, "checks_passed": sum(checks.values()), "checks_failed": sum(not v for v in checks.values()),
       "feature_max_error": feature_error, "metric_max_error": metric_error, "actual_ticks": len(ticks), "intervals": len(obs),
       "intent_mass": known_intent, "included_mass": mass, "excluded_current_observations": exclusions,
       "intent_coverage": known_intent / mass if mass else None, "negative_tick_node_delays": negative_node_delays,
       "network_delay_min": min(signed) if signed else None, "network_delay_max": max(signed) if signed else None,
       "signed_cost_domain_resolved": False, "remaining_yellow_segments": yellow_ticks,
       "policy_training_started": False, "student_safety_verified": False, "control_gain_verified": False,
       "finished_utc": stamp()}
    save_new(out / "independent_audit.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "checks"}, sort_keys=True))
    if not all(checks.values()): raise SystemExit(1)


if __name__ == "__main__": main()
