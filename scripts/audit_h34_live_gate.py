"""Independent new-data H34 audit; reuses pure arithmetic, not old batch audits."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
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
from scripts.audit_h33_live_gate import Review, Rebuild, allowed_support, digest, physical_metrics, scheme_a


def alarm_reference(rows: list[dict[str, Any]], roles: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        if roles[row["movement"]]["role"] == "INVARIANT_PERMISSIVE_NO_SIGNAL_FOES" and row["stopped_count"]:
            result.append({key: row[key] for key in ("movement", "stopped_count", "no_discharge_seconds", "oldest_stopped_seconds", "receiver_occupancy")})
            result[-1].update(deadline_exceeded=row["no_discharge_seconds"] >= cfg["service_deadline_seconds"],
                receiver_exceeded=row["receiver_occupancy"] >= cfg["receiver_block_threshold"],
                reason="NO_DIRECT_SIGNAL_LEVER_NOT_SERVICE_GUARANTEE")
    return result


def support_reference(rows: list[dict[str, Any]], phase: dict[str, Any], roles: dict[str, Any], cfg: dict[str, Any]) -> tuple[list[bool], str, str | None]:
    direct = [row for row in rows if roles[row["movement"]]["role"] == "DIRECT_SIGNAL_CONTROL"]
    if not direct or any(roles[row["movement"]]["role"] not in ("DIRECT_SIGNAL_CONTROL", "INVARIANT_PERMISSIVE_NO_SIGNAL_FOES") for row in rows):
        raise ValueError("unsupported reference domain")
    mask, reason, urgent = allowed_support(direct, phase, cfg)
    return mask, "DIRECT_DOMAIN:" + reason, urgent


def audit() -> None:
    started = time.monotonic()
    cfg = json.loads((ROOT / "experiments/h34-native-actuation-domain/settings_live_gate_v1.json").read_text())
    output = ROOT / cfg["output_root"]
    reg = json.loads((output / "registration.json").read_text())
    runtime = output / "runtime_receipts"
    review, necessary = Review(), []
    for group in ("hashes", "protected_hashes", "library_hashes", "runtime_hashes"):
        for name, expected_sha in reg[group].items():
            path = Path(name) if name.startswith("/") else ROOT / name
            review.check("frozen_sha", path.is_file() and digest(path) == expected_sha, name)
    for name, sha in json.loads((output / "sync_manifest.json").read_text())["hashes"].items():
        review.check("output_sync_sha", digest(ROOT / name) == sha, name)
    result = json.loads((runtime / "result.json").read_text())
    metadata = json.loads((runtime / "metadata.json").read_text())
    roles = json.loads((ROOT / cfg["source_review"]).read_text())["reference"]
    nodes, layout = metadata["node_order"], metadata["layout"]
    review.check("all16_fourphase", len(nodes) == 16 and len(set(nodes)) == 16 and all(len(metadata["greens"][n]) == 4 for n in nodes))
    review.check("domain_coverage", set(metadata["domains"]) == set(roles) == {f"{r['tls']}:{r['index']}" for r in layout})
    review.check("no_all_movement_service_guarantee", metadata["all_movement_service_guarantee_claimed"] is False)
    for key, reference in roles.items():
        for field, value in reference.items():
            review.close("runtime_domain_map", metadata["domains"][key][field], value, [key, field])
    network = ET.parse(runtime / "inputs/network.net.xml").getroot()
    native_links = {(c.attrib["tl"], int(c.attrib["linkIndex"])): c.attrib for c in network.findall("connection") if "tl" in c.attrib}
    for row in layout:
        original = native_links[(row["tls"], row["index"])]
        review.check("runtime_source_mapping", row["incoming"] == f"{original['from']}_{original['fromLane']}" and row["receiver"] == f"{original['to']}_{original['toLane']}" and row["via"] == original["via"] and row["incoming_edge"] == original["from"])
        states = [p[row["index"]] for p in metadata["greens"][row["tls"]]]
        review.close("runtime_native_states", states, roles[f"{row['tls']}:{row['index']}"]["states"])
        review.close("runtime_phase_mapping", row["protected"], [a for a, s in enumerate(states) if s == "G"])
        review.close("runtime_phase_mapping", row["service"], [a for a, s in enumerate(states) if s in "Ggs"])
    static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
        for v in ET.parse(runtime / "inputs/traffic.rou.xml").getroot().findall("vehicle")}
    previous = json.loads((runtime / "initial_tick.json").read_text())
    rebuild = Rebuild(layout, cfg)
    expected = rebuild.tick(previous)
    review.close("initial_causal_telemetry", json.loads((runtime / "initial_telemetry.json").read_text()), expected)
    decisions = [json.loads(line) for line in (runtime / "decisions.jsonl").read_text().splitlines()]
    intervals = [json.loads(line) for line in (runtime / "intervals.jsonl").read_text().splitlines()]
    review.check("decision_ids", [d["decision"] for d in decisions] == list(range(len(decisions))))
    review.check("interval_ids", [d["decision"] for d in intervals] == list(range(len(intervals))))
    import torch
    state = {k: value.numpy() for k, value in torch.load(runtime / "initial_model.pt", map_location="cpu", weights_only=True).items()}
    sha = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        sha.update(name.encode())
        sha.update(tensor.tobytes())
    review.check("initial_model_sha", sha.hexdigest() == reg["initial_model_sha"])
    review.check("zero_style_initialization", all(not np.any(v) for k, v in state.items() if "behavior_in" in k))
    rows = encoded_rows = events = via_events = direct_events = negative_nodes = 0
    collision_count = teleport_count = disagreement_count = unknown_count = singleton_masks = mask_count = 0
    alarms_count = overdue_alarms = receiving_alarms = 0
    alarm_movement_counts: Counter[str] = Counter()
    queue_sum = delay_sum = 0.
    rewards: list[list[float]] = []
    yellow_elapsed = dict.fromkeys(nodes, 0.)
    seen_at: dict[str, float] = {vehicle: previous["time"] for vehicle in previous["vehicles"]}
    completed: dict[str, float] = {}
    with gzip.open(runtime / "raw_ticks.jsonl.gz", "rt") as raw_stream, gzip.open(runtime / "telemetry.jsonl.gz", "rt") as encoded_stream:
        for line in raw_stream:
            raw = json.loads(line)
            if rows % 20 == 0:
                decision = decisions[rows // 20]
                review.close("decision_clock", decision["time"], previous["time"])
                review.check("all16_actions", len(decision["actions"]) == 16 and all(type(a) is int and a in range(4) for a in decision["actions"]))
                for index, node in enumerate(nodes):
                    receipt, shadow = decision["receipts"][index], decision["shadow"][index]
                    mask, reason, urgent = support_reference(expected["status"][node], previous["phases"][node], roles, cfg)
                    review.close("causal_domain_mask", receipt["mask"], mask, [rows, node])
                    review.check("causal_mask_reason", shadow["mask_reason"] == reason and shadow["urgent_movement"] == urgent)
                    review.close("decision_invariant_alarms", shadow["invariant_alarms"], alarm_reference(expected["status"][node], roles, cfg))
                    review.close("behavior_receipt", receipt["behavior"], expected["behavior"][node])
                    physical = [previous["detector_count"][lane] for road in metadata["native_ob_order"][index] for lane in road]
                    green = previous["phases"][node]["green"]
                    review.close("native_phase", shadow["native_phase"], [green])
                    physical += [float(action == green) for action in range(4)]
                    common = np.asarray(physical + expected["common"][node], np.float32)
                    review.close("common_receipt", receipt["common"], common.tolist())
                    def linear(value: np.ndarray, layer: str) -> np.ndarray:
                        return state[f"{index}.{layer}.weight"] @ value + state[f"{index}.{layer}.bias"]
                    logits = linear(np.maximum(linear(np.maximum(linear(common, "fc1"), 0), "fc2"), 0), "out")
                    value = linear(np.maximum(linear(np.maximum(linear(common, "critic.0"), 0), "critic.2"), 0), "critic.4")[0]
                    review.check("explicit_actor_logits", np.allclose(logits, shadow["logits"], atol=2e-5, rtol=1e-5))
                    review.check("explicit_critic_value", np.allclose(value, shadow["value"], atol=2e-5, rtol=1e-5))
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
                    mask_count += 1
                    singleton_masks += sum(mask) == 1
            decision = decisions[rows // 20]
            review.close("tick_clock", raw["time"], previous["time"] + .5)
            review.check("decision_tick_alignment", raw["decision"] == rows // 20 and raw["interval_tick"] == rows % 20 and raw["actions"] == decision["actions"])
            metrics = physical_metrics(raw, metadata["roads"])
            review.close("physical_queue_signed_delay", raw["metrics"], metrics)
            queue_sum += metrics["queue"]
            delay_sum += metrics["delay"]
            negative_nodes += sum(node["delay"] < 0 for node in metrics["nodes"].values())
            tick_rewards = [scheme_a(raw, metadata["roads"][node], metadata["out_roads"][node]) for node in nodes]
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
                seen_at.setdefault(vehicle, raw["time"])
            for vehicle in raw["arrived"]:
                review.check("arrival_has_observed_start", vehicle in seen_at and vehicle not in completed)
                if vehicle in seen_at:
                    completed[vehicle] = raw["time"] - seen_at[vehicle]
            expected = rebuild.tick(raw)
            unknown_count += len(expected["unknown"])
            disagreement_count += sum(not event["intent_agreement"] for event in expected["events"])
            events += len(expected["events"])
            via_events += sum(event["source"] == "ACTUAL_INCOMING_TO_VIA" for event in expected["events"])
            direct_events += sum(event["source"] == "OBSERVED_DIRECT_RECEIVER_WITH_PRIOR_INTENT" for event in expected["events"])
            alarms = [alarm for node in nodes for alarm in alarm_reference(expected["status"][node], roles, cfg)]
            alarms_count += len(alarms)
            overdue_alarms += sum(alarm["deadline_exceeded"] for alarm in alarms)
            receiving_alarms += sum(alarm["receiver_exceeded"] for alarm in alarms)
            alarm_movement_counts.update(alarm["movement"] for alarm in alarms)
            encoded_line = encoded_stream.readline()
            if encoded_line:
                encoded = json.loads(encoded_line)
                review.close("encoded_clock", encoded["time"], raw["time"])
                review.close("causal_telemetry_rebuild", encoded["encoded"], expected, raw["time"])
                review.close("tick_invariant_alarms", encoded["invariant_alarms"], alarms, raw["time"])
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
    review.check("decision_final_accounting", len(decisions) == (rows + 19) // 20 and len(intervals) == rows // 20)
    review.check("weights_frozen", result["final_model_shas"] == [reg["initial_model_sha"]] * 3)
    review.check("zero_actual_updates", result["traffic_updates"] == 0 and result["native_optimizer_state_entries"] == [0] * 16 and result["native_buffer_rows"] == [0] * 16)
    review.check("unfinished_vehicle_accounting", set(result["unfinished_ids"]) == set(previous["vehicles"]))
    review.close("completed_trip_count", result["completed_trips"], len(completed))
    if completed:
        review.close("completed_only_tt", result["completed_only_travel_time"], float(np.mean(list(completed.values()))))
    if result.get("exception_type") == "GovernorInfeasible":
        node = result["execution_context"]["node"]
        mask, reason, _ = support_reference(expected["status"][node], previous["phases"][node], roles, cfg)
        review.check("infeasible_stop_rebuild", not mask and reason.removeprefix("DIRECT_DOMAIN:") == result["exception"])
    if result["status"] != "RAW_COMPLETED_AUDIT_PENDING" or rows != 3600 or len(intervals) != 180 or previous["time"] != 1800:
        necessary.append("FULL_1800S_INITIALIZATION_NOT_PASSED:" + result.get("exception", result["status"]))
    for name, value in (("collision", collision_count), ("teleport", teleport_count), ("unknown_intent", unknown_count), ("intent_discharge_disagreement", disagreement_count)):
        if value:
            necessary.append(f"{name}:{value}")
    if not events or not via_events:
        necessary.append("NO_SUFFICIENT_ACTUAL_VIA_DISCHARGE_EVIDENCE")
    if events and direct_events / events > cfg["direct_receiver_event_fraction_max"]:
        necessary.append("DIRECT_EVENT_FRACTION_EXCEEDS_REGISTERED_GATE")
    status = "AUDIT_ARITHMETIC_OR_HASH_FAILURE" if review.fail_counts else "FAIL_NECESSARY_INITIALIZATION_GATE" if necessary else "PASS"
    report = {"status": status, "finished_utc": datetime.now(timezone.utc).isoformat(), "wall_seconds": time.monotonic() - started,
        "checks_passed": sum(review.pass_counts.values()), "checks_failed": sum(review.fail_counts.values()),
        "pass_categories": review.pass_counts, "fail_categories": review.fail_counts, "failures_first64": review.failures,
        "necessary_gate_failures": necessary, "seed": cfg["seed"], "actual_ticks": rows, "encoded_ticks": encoded_rows,
        "complete_intervals": len(intervals), "decisions_written": len(decisions), "final_time_seconds": previous["time"],
        "collision_count": collision_count, "teleport_count": teleport_count, "intent_disagreements": disagreement_count,
        "unknown_intent_count": unknown_count, "discharge_events": events, "actual_via_events": via_events,
        "direct_receiver_events": direct_events, "negative_signed_node_delay_rows": negative_nodes,
        "accounting_only_mean_queue": queue_sum / rows if rows else None, "accounting_only_mean_signed_delay": delay_sum / rows if rows else None,
        "singleton_masks": singleton_masks, "total_masks": mask_count, "invariant_alarm_rows": alarms_count,
        "overdue_invariant_alarm_rows": overdue_alarms, "blocked_receiver_invariant_alarm_rows": receiving_alarms,
        "invariant_alarm_movement_counts": alarm_movement_counts, "completed_trips": len(completed),
        "completed_only_travel_time": float(np.mean(list(completed.values()))) if completed else None,
        "unfinished_count": len(previous["vehicles"]), "result": result,
        "traffic_updates": 0, "control_benefit_established": False, "training_authorized": False}
    with (output / "independent_audit.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({key: report[key] for key in ("status", "checks_passed", "checks_failed", "actual_ticks", "final_time_seconds", "necessary_gate_failures")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true", required=True)
    parser.parse_args()
    audit()
