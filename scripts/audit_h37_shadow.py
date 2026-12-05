"""Independent streaming current-bound and protected-discharge shadow audit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_h33_live_gate import Review, digest, physical_metrics, scheme_a
from scripts.audit_h36_live_smoke import expected_phase
from scripts.run_h33_live_gate import save_new, stamp


def independent_window(raw: dict[str, Any], meta: dict[str, Any], actions: list[int],
                       seed: int, decision: int) -> dict[str, Any]:
    edge_node = {m["incoming_edge"]: m["tls"] for m in meta["layout"]}
    current = {v: r for v, r in raw["vehicles"].items() if r["edge"] in edge_node}
    groups = defaultdict(list)
    for v, r in sorted(current.items()):
        if r.get("response") is not None:
            groups[(edge_node[r["edge"]], raw["lanes"][r["lane"]]["speed_limit"])].append(v)
    perm = {}
    for (node, limit), ids in groups.items():
        ordered = sorted(ids, key=lambda v: hashlib.sha256(f"37104:{seed}:{decision}:{node}:{limit}:{v}".encode()).digest())
        perm.update({v: current[source]["response"] for v, source in zip(ids, ordered)})
    samples = []
    for v, r in sorted(current.items()):
        node = edge_node[r["edge"]]
        phases = sorted({a for a in range(4) for m in meta["layout"] if m["incoming_edge"] == r["edge"]
                         and meta["greens"][node][a][m["index"]] == "G"})
        distance = raw["lanes"][r["lane"]]["length"] - r["position"]
        bounds = []
        for profile in ({"accel": 3., "max_speed": 25.}, r.get("response"), perm.get(v)):
            p = profile or {"accel": 3., "max_speed": 25.}
            bounds.append(.5 * sum(min(max(r["speed"], p["max_speed"]), r["speed"] + j * .5 * p["accel"]) for j in range(1, 21)))
        samples.append({"vehicle": v, "node": node, "edge": r["edge"], "distance": distance,
            "protected_phases": phases, "bounds": bounds, "possible": [distance <= b + 1e-7 for b in bounds],
            "response": r.get("response"), "permuted_response": perm.get(v)})
    certs = []
    for i, node in enumerate(meta["node_order"]):
        p = raw["phases"][node]
        eligible = p["yellow_target"] is None and actions[i] == p["green"]
        rows = [r for r in samples if r["node"] == node and p["green"] in r["protected_phases"]]
        counts = [sum(r["possible"][a] for r in rows) for a in range(3)]
        certs.append({"node": node, "phase": p["green"], "eligible": eligible, "initial_current_count": len(rows),
                      "possible_counts": counts, "no_protected_discharge": [eligible and c == 0 for c in counts]})
    return {"decision": decision, "time": raw["time"], "actions": actions, "samples": samples, "certificates": certs}


def audit(stage: str, seed: int) -> None:
    cfg = json.loads((ROOT / f"experiments/h37-individual-response-exclusion/settings_{stage}_v1.json").read_text())
    output, runtime = ROOT / cfg["output_root"], ROOT / cfg["output_root"] / "runtime_receipts" / str(seed)
    reg = json.loads((output / "registration.json").read_text())
    result, meta = [json.loads((runtime / name).read_text()) for name in ("result.json", "metadata.json")]
    review, started = Review(), time.monotonic()
    for group in ("hashes", "protected_hashes", "library_hashes", "runtime_hashes"):
        for name, sha in reg[group].items():
            review.check("frozen_sha", digest(Path(name) if name.startswith("/") else ROOT / name) == sha, name)
    for name, sha in json.loads((output / f"sync_manifest_{seed}.json").read_text())["hashes"].items():
        review.check("output_sync_sha", digest(ROOT / name) == sha, name)
    net = ET.parse(runtime / "inputs/network.net.xml").getroot()
    source = {(c.attrib["tl"], int(c.attrib["linkIndex"])): c.attrib for c in net.findall("connection") if "tl" in c.attrib}
    greens = {l.attrib["id"]: [p.attrib["state"] for p in l.findall("phase") if "y" not in p.attrib["state"]
                              and any(c in p.attrib["state"] for c in "Gg")] for l in net.findall("tlLogic")}
    review.close("source_native_four_phases", meta["greens"], greens)
    review.check("all16_192connections", len(meta["node_order"]) == 16 and len(meta["layout"]) == 192)
    for m in meta["layout"]:
        c = source[(m["tls"], m["index"])]
        review.close("runtime_source_mapping", [m["incoming"], m["receiver"], m["via"], m["incoming_edge"]],
                     [f"{c['from']}_{c['fromLane']}", f"{c['to']}_{c['toLane']}", c["via"], c["from"]])
    demand = ET.parse(runtime / "inputs/traffic.rou.xml").getroot()
    static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type")) for v in demand.findall("vehicle")}
    types = {t.attrib["id"]: t.attrib for t in demand.findall("vType")}
    via = {m["via"]: m for m in meta["layout"]}
    keys = {f"{m['tls']}:{m['index']}": m for m in meta["layout"]}
    edges = {m["incoming_edge"] for m in meta["layout"]}
    prior = json.loads((runtime / "initial_tick.json").read_text())
    departed, trips, unique_profiles = {}, {}, {}
    counts = Counter()
    by_node = Counter()
    additional_nodes = set()
    queue_sum = delay_sum = 0.
    with gzip.open(runtime / "raw.jsonl.gz", "rt") as raw_file, gzip.open(runtime / "windows.jsonl.gz", "rt") as windows, \
            gzip.open(runtime / "window_results.jsonl.gz", "rt") as labels:
        frozen, events, rewards = None, [], []
        for line in raw_file:
            raw = json.loads(line)
            tick = counts["ticks"]
            if tick % 20 == 0:
                actions = [p["green"] if p["phase_age"] < 30. else (p["green"] + 1) % 4
                           for p in (prior["phases"][n] for n in meta["node_order"])]
                frozen = json.loads(windows.readline())
                expected = independent_window(prior, meta, actions, seed, tick // 20)
                review.close("current_window_all_samples_permutation_bounds", frozen, expected)
                initial = {r["vehicle"]: r for r in frozen["samples"]}
                events, rewards = [], []
            review.close("clock", raw["time"], prior["time"] + .5)
            review.close("native_action_receipt", [raw["decision"], raw["interval_tick"], raw["actions"]], [tick // 20, tick % 20, actions])
            metric = physical_metrics(raw, meta["roads"])
            review.close("actual_stopped_sum_and_signed_delay", raw["metrics"], metric)
            queue_sum += metric["queue"]
            delay_sum += metric["delay"]
            counts["negative_local_delay"] += sum(r["delay"] < 0 for r in metric["nodes"].values())
            reward = [scheme_a(raw, meta["roads"][n], meta["out_roads"][n]) for n in meta["node_order"]]
            review.close("native_reward_pertick", raw["rewards"], reward)
            rewards.append(reward)
            for i, node in enumerate(meta["node_order"]):
                review.close("native_clock_phase_yellow", raw["phases"][node], expected_phase(prior["phases"][node], actions[i], greens[node]))
            actual = []
            for v, r in raw["vehicles"].items():
                unique_profiles.setdefault(v, {"type": r["type"], "factor": r["speed_factor"]})
                t = types[r["type"]]
                review.close("actual_current_profile_source", r["response"], {"accel": float(t["accel"]), "max_speed": float(t["maxSpeed"])})
                review.check("finite_positive_current_speedfactor", np.isfinite(r["speed_factor"]) and r["speed_factor"] > 0)
                review.check("source_global_speed_ceiling", r["speed"] <= 25. + 1e-7)
                review.check("source_type_label", r["style"] == cfg["style_types"].get(r["type"]))
                guard = raw["route_type"][v]
                review.check("immutable_route_type", v in static and (guard["route"], guard["type"]) == static[v])
                old = prior["vehicles"].get(v)
                if old:
                    review.check("actual_acceleration_upper_bound", r["speed"] <= old["speed"] + old["response"]["accel"] * .5 + 1e-7,
                                 {"vehicle": v, "time": raw["time"]})
                if r["edge"] in edges and (old is None or old["edge"] != r["edge"]):
                    review.check("source_new_entry_position_bound", r["position"] <= 12.5 + 1e-7, {"vehicle": v, "position": r["position"]})
                if not old:
                    continue
                m, direct = via.get(r["lane"]), False
                if m is None and old["first_tls"]:
                    it = old["first_tls"]
                    candidate = keys.get(f"{it[0]}:{int(it[1])}")
                    if candidate and r["lane"] == candidate["receiver"]:
                        m, direct = candidate, True
                if m and old["edge"] == m["incoming_edge"]:
                    actual.append({"vehicle": v, "node": m["tls"], "index": m["index"], "incoming_edge": m["incoming_edge"], "direct_receiver": direct})
                elif old["edge"] in edges and r["edge"] != old["edge"]:
                    review.check("no_unmapped_outgoing_crossing", r["lane"] in via, {"vehicle": v, "old": old["lane"], "now": r["lane"]})
            review.close("actual_discharge_not_disappearance", raw["crossings"], actual)
            events.extend(dict(e, time=raw["time"]) for e in actual)
            counts["collisions"] += len(raw["collisions"])
            counts["teleports"] += len(raw["teleports"])
            for v in raw["departed"]:
                departed[v] = raw["time"]
            for v in raw["arrived"]:
                review.check("arrived_has_recorded_departure", v in departed)
                if v in departed:
                    trips[v] = raw["time"] - departed[v]
            counts["ticks"] += 1
            if counts["ticks"] % 20 == 0:
                record = json.loads(labels.readline())
                review.close("all_window_crossings", record["crossings"], events)
                review.close("all_native20tick_targets", record["native20tick_rewards"], np.asarray(rewards, np.float32).mean(axis=0).tolist())
                review.close("window_end_clock", [record["decision"], record["time"]], [tick // 20, frozen["time"] + 10.])
                for c in frozen["certificates"]:
                    if not c["eligible"]:
                        continue
                    counts["eligible_node_windows"] += 1
                    by_node[c["node"]] += 1
                    protected = [e for e in events if e["node"] == c["node"] and greens[e["node"]][c["phase"]][e["index"]] == "G"]
                    for e in protected:
                        review.check("initial_cohort_covers_protected_crossing", e["vehicle"] in initial,
                                     {"vehicle": e["vehicle"], "start": frozen["time"]})
                    for arm, name in enumerate(("physical", "individual", "permutation")):
                        certificate = c["no_protected_discharge"][arm]
                        counts[name + "_certificates"] += certificate
                        counts[name + "_false"] += certificate and bool(protected)
                        if arm < 2:
                            review.check(name + "_no_false_certificate", not certificate or not protected,
                                         {"node": c["node"], "start": frozen["time"]})
                    for arm, name in ((1, "individual"), (2, "permutation")):
                        additional = c["no_protected_discharge"][arm] and not c["no_protected_discharge"][0] and not protected
                        counts[name + "_additional_correct"] += additional
                        if arm == 1 and additional:
                            additional_nodes.add(c["node"])
                counts["windows"] += 1
            prior = raw
        review.check("no_unconsumed_rows", not windows.readline() and not labels.readline())
    review.close("complete_tick_window_budget", [result["ticks"], result["complete_windows"], counts["ticks"], counts["windows"]],
                 [cfg["seconds"] * 2, cfg["seconds"] // 10, cfg["seconds"] * 2, cfg["seconds"] // 10])
    review.check("actual_zero_updates_and_weights_frozen", result["rl_updates"] == result["fit_updates"] == 0
                 and result["reward_observer_weights_unchanged"] and result["optimizer_entries"] == [0] * 16 and result["buffer_rows"] == [0] * 16)
    review.check("completed_status", result["status"] == "RAW_COMPLETED_AUDIT_PENDING")
    review.close("retained_unfinished", sorted(result["unfinished_ids"]), sorted(prior["vehicles"]))
    review.close("retained_completed_trips", result["completed_trips"], len(trips))
    if trips:
        review.close("completed_only_tt", result["completed_only_travel_time"], float(np.mean(list(trips.values()))))
    review.check("zero_native_collision_teleport", counts["collisions"] == counts["teleports"] == 0)
    factors = defaultdict(list)
    for p in unique_profiles.values():
        factors[p["type"]].append(p["factor"])
    factor_summary = {t: {"unique_vehicles": len(v), "min": min(v), "max": max(v), "distinct": len(set(v))} for t, v in factors.items()}
    report = {"status": "PASS" if not review.fail_counts else "FAIL", "seed": seed,
        "checks_passed": sum(review.pass_counts.values()), "checks_failed": sum(review.fail_counts.values()),
        "fail_categories": review.fail_counts, "failures": review.failures, "counts": counts, "eligible_by_node": by_node,
        "individual_additional_correct": counts["individual_additional_correct"],
        "permutation_additional_correct": counts["permutation_additional_correct"], "additional_nodes": len(additional_nodes),
        "speed_factor_descriptive_not_bound": factor_summary, "mean_queue": queue_sum / max(1, counts["ticks"]),
        "mean_signed_delay": delay_sum / max(1, counts["ticks"]), "completed_trips": len(trips),
        "unfinished_trips": len(prior["vehicles"]), "wall_seconds": time.monotonic() - started,
        "finished_utc": stamp(), "control_gain_established": False}
    save_new(output / f"independent_audit_{seed}.json", report)
    print(json.dumps({k: report[k] for k in ("status", "seed", "checks_passed", "checks_failed", "individual_additional_correct", "permutation_additional_correct", "additional_nodes")}))
    raise SystemExit(bool(review.fail_counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("live_smoke", "validation"), default="live_smoke")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    audit(args.stage, args.seed)
