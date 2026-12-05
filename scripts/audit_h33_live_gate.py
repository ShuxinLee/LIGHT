"""Streaming independent H33B2 arithmetic, frozen-input and necessary-gate review."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical_metrics(tick: dict[str, Any], roads: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for node, groups in roads.items():
        stopped, road_loss = 0, []
        for lanes in groups:
            losses = []
            for lane in lanes:
                row = tick["lanes"][lane]
                speeds = [tick["vehicles"][v]["speed"] for v in row["ids"]]
                stopped += sum(s < .1 for s in speeds)
                losses.append(1 - sum(speeds) / len(speeds) / row["speed_limit"] if speeds else 0.)
            road_loss.append(sum(losses) / len(losses))
        result[node] = {"queue": stopped, "delay": sum(road_loss) / len(road_loss)}
    return {"nodes": result, "queue": sum(n["queue"] for n in result.values()) / len(result),
            "delay": sum(n["delay"] for n in result.values()) / len(result)}


def scheme_a(tick: dict[str, Any], incoming: list[list[str]], outgoing: list[list[str]]) -> float:
    queue = sum(sum(tick["detector_queue"][lane] for lane in lanes) / len(lanes) for lanes in incoming) / len(incoming)
    pressure = sum(tick["detector_count"][lane] for group in incoming for lane in group)
    pressure -= sum(tick["detector_count"][lane] for group in outgoing for lane in group)
    denominator = sum(map(len, incoming)) + sum(map(len, outgoing))
    return float(np.float32(max(-200., min(200., -queue - abs(pressure) / denominator))))


def allowed_support(statuses: list[dict[str, Any]], phase: dict[str, Any], cfg: dict[str, Any]) -> tuple[list[bool], str, str | None]:
    allowed = [True] * 4
    for row in statuses:
        if row["stopped_count"] and row["receiver_occupancy"] >= cfg["receiver_block_threshold"]:
            for action in row["service_actions"]:
                allowed[action] = False
    target = phase["yellow_target"]
    if target is not None:
        if not allowed[target]:
            return [], "YELLOW_TARGET_RECEIVER_CONFLICT", None
        return [a == target for a in range(4)], "IN_PROGRESS_YELLOW", None
    if not any(allowed):
        return [], "ALL_RECEIVERS_EXCLUDED", None
    if phase["phase_age"] < cfg["minimum_green_seconds"]:
        if not allowed[phase["green"]]:
            return [], "DWELL_RECEIVER_CONFLICT", None
        return [a == phase["green"] for a in range(4)], "MINIMUM_ACTUAL_GREEN", None
    urgent = sorted((s for s in statuses if s["stopped_count"] and s["no_discharge_seconds"] >= cfg["service_deadline_seconds"]),
                    key=lambda s: (-s["no_discharge_seconds"], s["movement"]))
    if urgent:
        oldest = urgent[0]
        key = oldest["movement"]
        if not oldest["protected_actions"]:
            return [], "OVERDUE_MOVEMENT_HAS_NO_PROTECTED_ACTION:" + key, key
        selected = [allowed[a] and a in oldest["protected_actions"] for a in range(4)]
        if not any(selected):
            return [], "OVERDUE_MOVEMENT_NOT_RECEIVABLE:" + key, key
        return selected, "OVERDUE_ACTUAL_SERVICE", key
    return allowed, "RECEIVING_ADMISSIBILITY", None


class Review:
    def __init__(self) -> None:
        self.pass_counts: Counter[str] = Counter()
        self.fail_counts: Counter[str] = Counter()
        self.failures: list[dict[str, Any]] = []

    def check(self, category: str, valid: bool, context: Any = None) -> None:
        (self.pass_counts if valid else self.fail_counts)[category] += 1
        if not valid and len(self.failures) < 64:
            self.failures.append({"category": category, "context": context})

    def close(self, category: str, observed: Any, expected: Any, context: Any = None) -> None:
        if isinstance(expected, dict):
            self.check(category, set(observed) == set(expected), context)
            for key in expected:
                if key in observed:
                    self.close(category, observed[key], expected[key], [context, key])
        elif isinstance(expected, (list, tuple)):
            self.check(category, len(observed) == len(expected), context)
            for index, (a, b) in enumerate(zip(observed, expected)):
                self.close(category, a, b, [context, index])
        elif isinstance(expected, float):
            self.check(category, bool(np.isfinite(observed) and abs(observed - expected) <= 1e-6), context)
        else:
            self.check(category, observed == expected, context)


class Rebuild:
    """Reference arithmetic uses raw rows, not the production telemetry/helpers."""

    def __init__(self, layout: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.links = {f"{r['tls']}:{r['index']}": r for r in layout}
        self.vias = {r["via"]: k for k, r in self.links.items()}
        self.edges = {r["incoming_edge"] for r in layout}
        self.previous: dict[str, Any] | None = None
        self.previous_intent: dict[str, str] = {}
        self.duration: dict[str, float] = {}
        self.origin: dict[str, float | None] = dict.fromkeys(self.links)

    def tick(self, raw: dict[str, Any]) -> dict[str, Any]:
        now, cars = raw["time"], raw["vehicles"]
        old = self.previous
        dt = 0 if old is None else now - old["time"]
        events, discharged = [], dict.fromkeys(self.links, 0)
        if old is not None:
            for vehicle, row in cars.items():
                before = old["vehicles"].get(vehicle)
                if before is None:
                    continue
                via_key = self.vias.get(row["lane"])
                intent_key = self.previous_intent.get(vehicle)
                if via_key and before["edge"] == self.links[via_key]["incoming_edge"]:
                    key, source, agreement = via_key, "ACTUAL_INCOMING_TO_VIA", intent_key == via_key
                elif intent_key and before["edge"] == self.links[intent_key]["incoming_edge"] and row["lane"] == self.links[intent_key]["receiver"]:
                    key, source, agreement = intent_key, "OBSERVED_DIRECT_RECEIVER_WITH_PRIOR_INTENT", True
                else:
                    continue
                events.append({"vehicle": vehicle, "movement": key, "source": source, "intent_agreement": agreement})
                discharged[key] += 1
        intent, unknown = {}, []
        for vehicle, row in cars.items():
            before = None if old is None else old["vehicles"].get(vehicle)
            elapsed = self.duration.get(vehicle, 0.)
            if before is not None and row["speed"] < .1 and before["speed"] < .1:
                elapsed += dt
            self.duration[vehicle] = elapsed
            if row["edge"] in self.edges:
                first = row["first_tls"]
                key = f"{first[0]}:{int(first[1])}" if first else ""
                if key in self.links and self.links[key]["incoming_edge"] == row["edge"]:
                    intent[vehicle] = key
                else:
                    unknown.append(vehicle)
        queue, oldest = dict.fromkeys(self.links, 0), dict.fromkeys(self.links, 0.)
        queued = {r["tls"]: [] for r in self.links.values()}
        for vehicle, key in intent.items():
            if cars[vehicle]["speed"] < .1:
                queue[key] += 1
                oldest[key] = max(oldest[key], self.duration[vehicle])
                queued[self.links[key]["tls"]].append({"vehicle": vehicle, "service_actions": self.links[key]["service"],
                    "stopped_seconds_observed": self.duration[vehicle], "style": cars[vehicle]["style"]})
        ages, statuses = {}, {r["tls"]: [] for r in self.links.values()}
        for key, row in self.links.items():
            if not queue[key]:
                self.origin[key] = None
            elif self.origin[key] is None or discharged[key]:
                self.origin[key] = now
            ages[key] = 0. if self.origin[key] is None else now - self.origin[key]
            statuses[row["tls"]].append({"movement": key, "service_actions": row["service"], "protected_actions": row["protected"],
                "stopped_count": queue[key], "no_discharge_seconds": ages[key], "oldest_stopped_seconds": oldest[key],
                "receiver_occupancy": raw["lanes"][row["receiver"]]["occupancy_percent"] / 100.})
        common, behavior = {}, {}
        for node, rows in statuses.items():
            features, labels = [], []
            for action in range(4):
                group = [r for r in rows if action in r["service_actions"] and r["stopped_count"]]
                features += [min(max((r["no_discharge_seconds"] for r in group), default=0) / 120., 1),
                             min(max((r["oldest_stopped_seconds"] for r in group), default=0) / 120., 1),
                             min(max((r["receiver_occupancy"] for r in group), default=0), 1)]
                members = [v for v in queued[node] if action in v["service_actions"]]
                for style in range(3):
                    total = sum(min(v["stopped_seconds_observed"] / 120., 1) * ((v["style"] == style) - 1 / 3)
                                for v in members if v["style"] is not None)
                    labels.append(total / max(1, len(members)))
            common[node], behavior[node] = np.asarray(features, np.float32).tolist(), np.asarray(labels, np.float32).tolist()
        self.previous, self.previous_intent = raw, intent
        return {"events": events, "intent": intent, "unknown": unknown, "queue": queue, "discharged": discharged,
                "service_ages": ages, "observed_stopped_seconds": {v: self.duration[v] for v in cars},
                "status": statuses, "queued_vehicles": queued, "common": common, "behavior": behavior}


def audit() -> None:
    started = time.monotonic()
    cfg = json.loads((ROOT / "experiments/h33-service-deficit-ppo/settings_live_gate_v1.json").read_text())
    output = ROOT / cfg["output_root"]
    reg = json.loads((output / "registration.json").read_text())
    runtime = output / "runtime_receipts"
    review, necessary = Review(), []
    for group in ("hashes", "protected_hashes", "library_hashes", "runtime_hashes"):
        for name, expected in reg[group].items():
            path = Path(name) if name.startswith("/") else ROOT / name
            review.check("frozen_sha", path.is_file() and digest(path) == expected, name)
    for name, expected in json.loads((output / "sync_manifest.json").read_text())["hashes"].items():
        review.check("output_sync_sha", digest(ROOT / name) == expected, name)
    result = json.loads((runtime / "result.json").read_text())
    metadata = json.loads((runtime / "metadata.json").read_text())
    nodes, layout = metadata["node_order"], metadata["layout"]
    review.check("all16_fourphase", len(nodes) == 16 and len(set(nodes)) == 16 and all(len(metadata["greens"][n]) == 4 for n in nodes))
    network = ET.parse(runtime / "inputs/network.net.xml").getroot()
    native_links = {(c.attrib["tl"], int(c.attrib["linkIndex"])): c.attrib for c in network.findall("connection") if "tl" in c.attrib}
    for row in layout:
        original = native_links[(row["tls"], row["index"])]
        review.check("runtime_source_mapping", row["incoming"] == f"{original['from']}_{original['fromLane']}" and row["receiver"] == f"{original['to']}_{original['toLane']}" and row["via"] == original["via"] and row["incoming_edge"] == original["from"])
        review.close("runtime_phase_mapping", row["protected"], [a for a, p in enumerate(metadata["greens"][row["tls"]]) if p[row["index"]] == "G"])
        review.close("runtime_phase_mapping", row["service"], [a for a, p in enumerate(metadata["greens"][row["tls"]]) if p[row["index"]] in "Ggs"])
    static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
              for v in ET.parse(runtime / "inputs/traffic.rou.xml").getroot().findall("vehicle")}
    previous = json.loads((runtime / "initial_tick.json").read_text())
    rebuild = Rebuild(layout, cfg)
    expected = rebuild.tick(previous)
    review.close("initial_causal_telemetry", json.loads((runtime / "initial_telemetry.json").read_text()), expected)
    decisions = [json.loads(s) for s in (runtime / "decisions.jsonl").read_text().splitlines()]
    intervals = [json.loads(s) for s in (runtime / "intervals.jsonl").read_text().splitlines()]
    review.check("decision_ids", [d["decision"] for d in decisions] == list(range(len(decisions))))
    review.check("interval_ids", [d["decision"] for d in intervals] == list(range(len(intervals))))
    # Explicit linear/ReLU evaluation from frozen tensors, not model.forward.
    import torch
    state = torch.load(runtime / "initial_model.pt", map_location="cpu", weights_only=True)
    state = {k: v.numpy() for k, v in state.items()}
    initial_digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        initial_digest.update(name.encode())
        initial_digest.update(tensor.tobytes())
    review.check("initial_model_sha", initial_digest.hexdigest() == reg["initial_model_sha"])
    review.check("zero_style_initialization", all(not np.any(v) for k, v in state.items() if "behavior_in" in k))
    rows, encoded_rows, events_count, via_count, direct_count, negative_nodes = 0, 0, 0, 0, 0, 0
    rewards: list[list[float]] = []
    queue_sum = delay_sum = 0.
    collision_count = teleport_count = disagreement_count = unknown_count = 0
    singleton_masks, all_masks = 0, 0
    yellow_elapsed = dict.fromkeys(nodes, 0.)
    with gzip.open(runtime / "raw_ticks.jsonl.gz", "rt") as raw_stream, gzip.open(runtime / "telemetry.jsonl.gz", "rt") as encoded_stream:
        for line in raw_stream:
            raw = json.loads(line)
            if rows % 20 == 0:
                decision = decisions[rows // 20]
                review.close("decision_clock", decision["time"], previous["time"])
                review.check("all16_actions", len(decision["actions"]) == 16 and all(type(a) is int and a in range(4) for a in decision["actions"]))
                for index, node in enumerate(nodes):
                    receipt, shadow = decision["receipts"][index], decision["shadow"][index]
                    mask, reason, urgent = allowed_support(expected["status"][node], previous["phases"][node], cfg)
                    review.close("causal_mask", receipt["mask"], mask, [rows, node])
                    review.check("causal_mask_reason", shadow["mask_reason"] == reason and shadow["urgent_movement"] == urgent)
                    review.close("behavior_receipt", receipt["behavior"], expected["behavior"][node])
                    physical = [previous["detector_count"][lane] for road in metadata["native_ob_order"][index] for lane in road]
                    green = previous["phases"][node]["green"]
                    review.close("native_phase", shadow["native_phase"], [green])
                    physical += [float(a == green) for a in range(4)]
                    common = np.asarray(physical + expected["common"][node], np.float32)
                    review.close("common_receipt", receipt["common"], common.tolist())
                    def linear(value: np.ndarray, layer: str) -> np.ndarray:
                        return state[f"{index}.{layer}.weight"] @ value + state[f"{index}.{layer}.bias"]
                    h1 = np.maximum(linear(common, "fc1"), 0)
                    logits = linear(np.maximum(linear(h1, "fc2"), 0), "out")
                    review.check("explicit_actor_logits", np.allclose(logits, shadow["logits"], atol=2e-5, rtol=1e-5))
                    critic = linear(np.maximum(linear(np.maximum(linear(common, "critic.0"), 0), "critic.2"), 0), "critic.4")
                    review.check("explicit_critic_value", np.allclose(critic[0], shadow["value"], atol=2e-5, rtol=1e-5))
                    permitted = np.flatnonzero(mask)
                    action = int(permitted[np.argmax(logits[permitted])])
                    review.check("greedy_masked_action", receipt["action"] == action == decision["actions"][index])
                    valid_logits = np.asarray(shadow["logits"])[permitted]
                    maximum = max(valid_logits)
                    logp = shadow["logits"][action] - (maximum + np.log(np.exp(valid_logits - maximum).sum()))
                    review.close("masked_logp", receipt["old_masked_logp"], float(logp))
                    original, shuffled = expected["queued_vehicles"][node], shadow["permutation"]
                    review.check("current_label_permutation", len(original) == len(shuffled) and sorted(v["style"] for v in original if v["style"] is not None) == sorted(v["style"] for v in shuffled if v["style"] is not None))
                    for a, b in zip(original, shuffled):
                        review.check("permutation_missing_physics", (a["vehicle"], a["service_actions"], a["stopped_seconds_observed"], a["style"] is None) == (b["vehicle"], b["service_actions"], b["stopped_seconds_observed"], b["style"] is None))
                    all_masks += 1
                    singleton_masks += sum(mask) == 1
            decision = decisions[rows // 20]
            review.close("tick_clock", raw["time"], previous["time"] + .5)
            review.check("decision_tick_alignment", raw["decision"] == rows // 20 and raw["interval_tick"] == rows % 20 and raw["actions"] == decision["actions"])
            metrics = physical_metrics(raw, metadata["roads"])
            review.close("physical_queue_signed_delay", raw["metrics"], metrics)
            queue_sum += metrics["queue"]
            delay_sum += metrics["delay"]
            negative_nodes += sum(n["delay"] < 0 for n in metrics["nodes"].values())
            tick_rewards = [scheme_a(raw, metadata["roads"][n], metadata["out_roads"][n]) for n in nodes]
            review.close("native_tick_scheme_a", raw["rewards"], tick_rewards)
            rewards.append(tick_rewards)
            for index, node in enumerate(nodes):
                before, after, action = previous["phases"][node], raw["phases"][node], raw["actions"][index]
                target = before["yellow_target"]
                if target is not None:
                    review.check("yellow_target_unchanged", action == target)
                    if yellow_elapsed[node] < 3 - 1e-9:
                        predicted = {"green": before["green"], "yellow_target": target, "phase_age": before["phase_age"] + .5, "state": before["state"]}
                        yellow_elapsed[node] += .5
                    else:
                        predicted = {"green": target, "yellow_target": None, "phase_age": .5, "state": metadata["greens"][node][target]}
                        review.close("yellow_duration", yellow_elapsed[node], 3.)
                        yellow_elapsed[node] = 0.
                elif action == before["green"]:
                    predicted = {"green": action, "yellow_target": None, "phase_age": before["phase_age"] + .5, "state": metadata["greens"][node][action]}
                else:
                    start, finish = metadata["greens"][node][before["green"]], metadata["greens"][node][action]
                    yellow = "".join("y" if a in "Gg" and b not in "Gg" else a for a, b in zip(start, finish))
                    predicted = {"green": before["green"], "yellow_target": action, "phase_age": .5, "state": yellow}
                    yellow_elapsed[node] = .5
                review.close("native_phase_clock", after, predicted, [raw["time"], node])
            collision_count += len(raw["collisions"])
            teleport_count += len(raw["teleports"])
            for vehicle, row in raw["vehicles"].items():
                review.check("current_type_label", row["style"] == cfg["style_types"].get(row["type"]))
                guard = raw["route_type"][vehicle]
                review.check("fixed_route_type", vehicle in static and (guard["route"], guard["type"]) == static[vehicle])
            expected = rebuild.tick(raw)
            unknown_count += len(expected["unknown"])
            disagreement_count += sum(not e["intent_agreement"] for e in expected["events"])
            events_count += len(expected["events"])
            via_count += sum(e["source"] == "ACTUAL_INCOMING_TO_VIA" for e in expected["events"])
            direct_count += sum(e["source"] == "OBSERVED_DIRECT_RECEIVER_WITH_PRIOR_INTENT" for e in expected["events"])
            encoded_line = encoded_stream.readline()
            if encoded_line:
                encoded = json.loads(encoded_line)
                review.close("encoded_clock", encoded["time"], raw["time"])
                review.close("causal_telemetry_rebuild", encoded["encoded"], expected, raw["time"])
                encoded_rows += 1
            else:
                review.check("missing_encoded_failure_accounting", result["status"] == "FAILED" and rows + 1 == result["actual_ticks"])
            rows += 1
            if rows % 20 == 0 and len(intervals) >= rows // 20:
                interval = intervals[rows // 20 - 1]
                review.close("native20tick_scheme_a", interval["native20tick_rewards"], np.asarray(rewards, np.float32).mean(axis=0).tolist())
                review.close("interval_clock", interval["time"], raw["time"])
                rewards.clear()
            previous = raw
        review.check("no_extra_encoded_rows", not encoded_stream.readline())
    review.close("actual_partial_accounting", [result["actual_ticks"], result["encoded_ticks"], result["complete_intervals"]], [rows, encoded_rows, len(intervals)])
    review.check("weights_frozen", result["final_model_shas"] == [reg["initial_model_sha"]] * 3)
    review.check("zero_actual_updates", result["traffic_updates"] == 0 and result["native_optimizer_state_entries"] == [0] * 16 and result["native_buffer_rows"] == [0] * 16)
    review.check("unfinished_vehicle_accounting", set(result["unfinished_ids"]) == set(previous["vehicles"]))
    if result.get("exception_type") == "GovernorInfeasible":
        node = result["execution_context"]["node"]
        mask, reason, _ = allowed_support(expected["status"][node], previous["phases"][node], cfg)
        review.check("infeasible_stop_rebuild", not mask and reason == result["exception"])
    if result["status"] != "RAW_COMPLETED_AUDIT_PENDING" or rows != 3600 or len(intervals) != 180 or previous["time"] != 1800:
        necessary.append("FULL_1800S_INITIALIZATION_NOT_PASSED:" + result.get("exception", result["status"]))
    for name, value in (("collision", collision_count), ("teleport", teleport_count), ("unknown_intent", unknown_count), ("intent_discharge_disagreement", disagreement_count)):
        if value:
            necessary.append(f"{name}:{value}")
    if not events_count or not via_count:
        necessary.append("NO_SUFFICIENT_ACTUAL_VIA_DISCHARGE_EVIDENCE")
    if events_count and direct_count / events_count > cfg["direct_receiver_event_fraction_max"]:
        necessary.append("DIRECT_EVENT_FRACTION_EXCEEDS_REGISTERED_GATE")
    status = "AUDIT_ARITHMETIC_OR_HASH_FAILURE" if review.fail_counts else "FAIL_NECESSARY_INITIALIZATION_GATE" if necessary else "PASS"
    report = {"status": status, "finished_utc": datetime.now(timezone.utc).isoformat(), "wall_seconds": time.monotonic() - started,
        "checks_passed": sum(review.pass_counts.values()), "checks_failed": sum(review.fail_counts.values()),
        "pass_categories": review.pass_counts, "fail_categories": review.fail_counts, "failures_first64": review.failures,
        "necessary_gate_failures": necessary, "seed": 33101, "actual_ticks": rows, "encoded_ticks": encoded_rows,
        "complete_intervals": len(intervals), "decisions_written": len(decisions), "final_time_seconds": previous["time"],
        "collision_count": collision_count, "teleport_count": teleport_count, "intent_disagreements": disagreement_count,
        "unknown_intent_count": unknown_count, "discharge_events": events_count, "actual_via_events": via_count,
        "direct_receiver_events": direct_count, "negative_signed_node_delay_rows": negative_nodes,
        "partial_only_mean_queue": queue_sum / rows if rows else None, "partial_only_mean_signed_delay": delay_sum / rows if rows else None,
        "singleton_masks": singleton_masks, "total_masks": all_masks, "result": result,
        "traffic_updates": 0, "control_benefit_established": False, "training_authorized": False}
    with (output / "independent_audit.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({k: report[k] for k in ("status", "checks_passed", "checks_failed", "actual_ticks", "final_time_seconds", "necessary_gate_failures")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true", required=True)
    parser.parse_args()
    audit()
