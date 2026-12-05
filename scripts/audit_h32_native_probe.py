"""Read-only independent reconstruction of the NEW H32B2 raw probe only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h32_architecture import digest, save_new, stamp
from scripts.audit_h31_current_feature_probe import rebuild_tick
from utils.traffic.h32_on_policy_interface import NativeDimensionNetwork


def audit() -> None:
    cfg = json.loads((ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_native_probe_v1.json").read_text())
    out = ROOT / cfg["output_root"]; receipt = out / "runtime_receipts"
    reg = json.loads((out / "registration.json").read_text())
    checks: dict[str, bool] = {}
    for path, h in {**reg["hashes"], **reg["protected_hashes"], **reg["library_hashes"], **reg["runtime_hashes"]}.items():
        p = Path(path); checks["input:" + path] = digest(p if p.is_absolute() else ROOT / p) == h
    sync = json.loads((out / "sync_manifest.json").read_text())
    for p, h in sync["hashes"].items(): checks["output:" + p] = digest(ROOT / p) == h
    complete = (receipt / "result.json").exists()
    checks["raw_complete"] = complete
    result_path = receipt / ("result.json" if complete else "partial_result.json")
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    def records(name: str) -> list[dict]:
        p = receipt / name
        if not p.exists(): return []
        return [json.loads(line) for line in p.read_text().splitlines()]
    ticks, frames, intervals = records("ticks.jsonl"), records("frames.jsonl"), records("intervals.jsonl")
    checks["600_ticks"] = len(ticks) == result.get("actual_ticks") == 600
    checks["31_actual_frames"] = len(frames) == 31
    checks["30_complete_intervals"] = len(intervals) == result.get("complete_intervals") == 30
    checks["source9tests_passed"] = "Ran 9 tests" in (out / "configuration_tests.log").read_text() and (out / "configuration_tests.log").read_text().rstrip().endswith("OK")
    checks["zero_updates_empty_buffer_optimizer"] = result.get("traffic_updates") == result.get("buffer_rows") == 0 and result.get("optimizer_state_entries") == [0, 0]
    checks["weights_frozen_all_three"] = complete and result.get("initial_weight_hashes") == result.get("final_weight_hashes")
    checks["boundary_flags"] = bool(result.get("boundaries")) and all(result.get("boundaries", {}).values())
    static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
              for v in ET.parse(receipt / "inputs/traffic.rou.xml").getroot().findall("vehicle")}
    metric_error = 0.; rebuilt = []; clock_errors = 0; previous = {}; yellow = {}
    collisions = teleports = route_errors = negative_local = 0
    for index, row in enumerate(ticks):
        checks[f"clock:{index}"] = abs(row["time"] - (index + 1) * .5) < 1e-9
        q, d, rewards = rebuild_tick(row); rebuilt.append((q, d, rewards))
        metric_error = max(metric_error, abs(row["queue"] - q), abs(row["delay"] - d),
            max(abs(a - r["actual_reward"]) for a, r in zip(rewards, row["reward_raw"])),
            max(abs(a - b) for a, b in zip(rewards, row["native_agent_rewards"])))
        checks[f"all16:{index}"] = len(row["nodes"]) == len(row["native_agent_rewards"]) == 16
        for lane, item in row["lanes"].items():
            checks[f"stopped:{index}:{lane}"] = sum(s < .1 for s in item["speeds"]) == item["halting"]
        collisions += len(row["collisions"]); teleports += len(row["teleports"])
        route_errors += sum(v not in static or (g["edges"], g["type"]) != static[v] for v, g in row["route_type_guards"].items())
        negative_local += sum(v["delay"] < 0 for v in row["nodes"].values())
        for node, state in row["phases_after"].items():
            is_yellow = "y" in state["state"].lower()
            checks[f"yellow_flag:{index}:{node}"] = is_yellow == (state["target"] is not None)
            if is_yellow: yellow[node] = yellow.get(node, 0) + 1
            elif yellow.get(node): checks[f"yellow_duration:{index}:{node}"] = yellow.pop(node) * .5 >= 3 - 1e-9
            if complete and not is_yellow:
                checks[f"original_phase:{index}:{node}"] = state["state"] == result["native_phase_states"][node][state["green"]]
            if node in previous:
                old = previous[node]
                clock_errors += abs(state["age"] - (old["age"] + .5 if old["state"] == state["state"] else .5)) > 1e-9
                clock_errors += old["target"] is None and state["target"] is None and old["green"] != state["green"]
            previous[node] = state
    model = None
    if complete:
        torch.set_num_threads(1)
        model = NativeDimensionNetwork(result["dimensions"], behavior_enabled=True)
        state = torch.load(receipt / "initial_candidate.pt", map_location="cpu", weights_only=True); model.load_state_dict(state)
        h = hashlib.sha256()
        for name, value in sorted(state.items()): h.update(name.encode()); h.update(value.numpy().tobytes())
        checks["checkpoint_initial_sha"] = result["initial_weight_hashes"] == [h.hexdigest()] * 3
        native = torch.load(receipt / "initial_native.pt", map_location="cpu", weights_only=True)
        for i, node in enumerate(model.nodes):
            for dst, src in (("0", "fc1"), ("2", "fc2"), ("4", "out")):
                checks[f"native_actor_copy:{i}:{dst}"] = all(torch.equal(node.actor.state_dict()[dst + "." + k], native[i]["actor"][src + "." + k]) for k in ("weight", "bias"))
    included = known_intent = exclusions = 0; feature_error = 0.
    for t, frame in enumerate(frames):
        checks[f"frame_clock:{t}"] = abs(frame["time"] - t * 10) < 1e-9
        manifests = { (r["node"], r["vehicle"]): r for r in frame["permutation_manifest"] }
        checks[f"label_multiset:{t}"] = sorted(r["original"] for r in manifests.values() if r["available"]) == sorted(r["applied"] for r in manifests.values() if r["available"])
        checks[f"label_missing:{t}"] = all(r["applied"] == -1 for r in manifests.values() if not r["available"])
        for i, (raw, native) in enumerate(zip(frame["raw_behavior"], frame["raw_native"])):
            node = raw["intersection_id"]
            values = [frame["detector_counts"][l] for road in frame["native_lane_order"][i] for l in road]
            if len(values) in (2, 3): values += [0] * (4 - len(values))
            one_hot = [0] * 4; one_hot[int(native["phase"][0])] = 1
            checks[f"physical_native_order:{t}:{node}"] = values == native["ob"][0] and [values + one_hot] == frame["physical"][i] == native["feature"]
            union = {tuple(p) for phase in raw["phases"] for p in phase["links"]}
            checks[f"raw_clock:{t}:{node}"] = abs(raw["time"] - frame["time"]) < 1e-9
            for phase in raw["phases"]:
                k = phase["action"]
                actual = {tuple(raw["controlled_links"][j][0][:2]) for j, symbol in enumerate(phase["state"])
                          if symbol in ("G", "s") and j < len(raw["controlled_links"]) and raw["controlled_links"][j]}
                checks[f"phase_links:{t}:{node}:{k}"] = actual == {tuple(p) for p in phase["links"]}
                for permuted in (False, True):
                    counts = [0., 0., 0.]; mass = known = 0.
                    for v in raw["vehicles"]:
                        w = sum(a["weight"] for a in v["assignment"] if tuple(a["pair"]) in actual); mass += w
                        label = manifests[(node, v["vehicle"])]["applied"] if permuted else v["style"]
                        if label in (0, 1, 2): counts[label] += w; known += w
                    available = mass > 0 and abs(known - mass) <= 1e-10
                    shares = [c / mass for c in counts] if available else [0., 0., 0.]
                    prefix = "permutation_" if permuted else ""
                    feature_error = max(feature_error, max(abs(a - b) for a, b in zip(shares, frame[prefix + "shares"][0][i][k])))
                    checks[f"label_mask:{t}:{node}:{k}:{permuted}"] = available == frame[prefix + "available"][0][i][k]
            exclusions += len(raw["excluded"])
            for v in raw["vehicles"]:
                included += 1
                key = f"{t}:{node}:{v['vehicle']}"
                checks["current_source:" + key] = v["style"] == cfg["style_types"].get(v["type_id"]) and v["label_source"] == "PRIVILEGED_CONTROLLED_INPUT" and v["type_id"] == static[v["vehicle"]][1]
                checks["assignment:" + key] = abs(sum(a["weight"] for a in v["assignment"]) - 1) < 1e-10 and all(tuple(a["pair"]) in union and a["weight"] > 0 for a in v["assignment"])
                if v["attribution"] == "current_first_tls_intent":
                    first = v["first_tls"]; known_intent += 1
                    checks["intent:" + key] = first[0] == node and v["assignment"] == [{"pair": raw["controlled_links"][int(first[1])][0][:2], "weight": 1.}]
        if model is not None:
            with torch.no_grad():
                logits, values = model([torch.tensor(p) for p in frame["physical"]], torch.tensor(frame["shares"]), torch.tensor(frame["available"]))
            checks[f"frozen_logits:{t}"] = np.allclose(logits.numpy(), frame["logits"], atol=1e-6, rtol=0)
            checks[f"frozen_values:{t}"] = np.allclose(values.numpy(), frame["values"], atol=1e-6, rtol=0)
    for row in intervals:
        t = row["decision"]; block = rebuilt[t*20:(t+1)*20]
        checks[f"actions:{t}"] = len(row["actions"]) == 16 and row["actions"] == row["native_actions"] == np.argmax(frames[t]["logits"][0], -1).tolist()
        checks[f"eval_no_update:{t}"] = row["receipt"]["update"] is None and row["receipt"]["training"] is False
        checks[f"actual_next_value:{t}"] = row["next_values"] == frames[t+1]["values"]
        if len(block) == 20:
            q = sum(r[0] for r in block) / 20; d = sum(r[1] for r in block) / 20
            expected = [[sum(r[2][i] for r in block) / 20, q, d] for i in range(16)]
            checks[f"native_interval_targets:{t}"] = np.allclose(row["receipt"]["signals"], expected, atol=1e-6, rtol=0)
    checks.update(metric_error=metric_error <= cfg["metric_tolerance"], feature_error=feature_error <= cfg["feature_tolerance"],
        zero_safety=(collisions == teleports == route_errors == clock_errors == 0),
        intent_coverage=included > 0 and known_intent / included >= cfg["intent_coverage_minimum"])
    failures = sum(not v for v in checks.values())
    audit_result = {"status": "NATIVE_EVAL_INTERFACE_PASS" if not failures else "ENGINEERING_FAIL",
        "checks": checks, "checks_passed": len(checks)-failures, "checks_failed": failures,
        "actual_ticks": len(ticks), "intervals": len(intervals), "frames": len(frames), "dimensions": result.get("dimensions"),
        "metric_max_error": metric_error, "feature_max_error": feature_error,
        "collision_ids": collisions, "teleport_ids": teleports, "route_type_errors": route_errors, "phase_clock_errors": clock_errors,
        "included_current_vehicles": included, "exclusions": exclusions, "intent_coverage": known_intent / included if included else None,
        "negative_tick_node_delays": negative_local, "unfinished_vehicle_count": len(result.get("unfinished_vehicle_ids", [])),
        "traffic_updates": 0, "control_gain_verified": False, "next_traffic_authorized": False, "finished_utc": stamp()}
    save_new(out / "independent_audit.json", audit_result)
    print(json.dumps({k: v for k, v in audit_result.items() if k != "checks"}))
    if failures: raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--audit", action="store_true", required=True)
    parser.parse_args(); audit()
