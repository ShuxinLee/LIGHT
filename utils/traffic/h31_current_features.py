"""H31 current-only phase observations; no trajectory or future-route queries."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from utils.traffic.phase_pressure import build_phase_topology


def encode_node(raw: Mapping[str, Any], storage_vehicle_metres: float = 7.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode explicitly attributed current vehicles; source records are retained."""
    if not np.isfinite(storage_vehicle_metres) or storage_vehicle_metres <= 0:
        raise ValueError("positive static feature scale required")
    if len(raw["phases"]) != 4:
        raise ValueError("four native phase rows required")
    common, style, available = [], [], []
    for action, phase in enumerate(raw["phases"]):
        incoming = sorted({pair[0] for pair in phase["links"]})
        outgoing = sorted({pair[1] for pair in phase["links"]})
        storage_in = sum(raw["lanes"][lane]["length"] for lane in incoming) / storage_vehicle_metres
        storage_out = sum(raw["lanes"][lane]["length"] for lane in outgoing) / storage_vehicle_metres
        if min(storage_in, storage_out) <= 0:
            raise ValueError("positive native lane lengths required")
        mass, stopped, speed_ratio, distance_ratio, class_mass = 0., 0., 0., 0., np.zeros(3)
        known = 0.
        links = {tuple(pair) for pair in phase["links"]}
        for vehicle in raw["vehicles"]:
            weight = sum(a["weight"] for a in vehicle["assignment"] if tuple(a["pair"]) in links)
            mass += weight
            stopped += weight * (vehicle["speed"] < .1)
            speed_ratio += weight * vehicle["speed_ratio"]
            distance_ratio += weight * vehicle["distance_ratio"]
            if vehicle["style"] in (0, 1, 2):
                known += weight
                class_mass[vehicle["style"]] += weight
        receiver = sum(len(raw["lanes"][lane]["speeds"]) for lane in outgoing)
        receiver_stopped = sum(sum(v < .1 for v in raw["lanes"][lane]["speeds"]) for lane in outgoing)
        common.append([stopped / storage_in, mass / storage_in,
                       speed_ratio / mass if mass else 0., receiver / storage_out,
                       receiver_stopped / storage_out, (mass - stopped) / mass if mass else 0.,
                       distance_ratio / mass if mass else 0., (mass - receiver) / storage_in,
                       float(not raw["in_yellow"] and raw["current_green"] == action),
                       min(raw["phase_age"] / 60., 1.)])
        observed = mass > 0 and abs(known - mass) <= 1e-10
        style.append(class_mass / mass - 1 / 3 if observed else np.zeros(3))
        available.append(observed)
    x, b, valid = np.asarray(common, np.float32), np.asarray(style, np.float32), np.asarray(available, bool)
    if not np.isfinite(x).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite current features")
    return x, b, valid


def collect_node(engine: Any, intersection: Any, style_types: Mapping[str, int],
                 storage_vehicle_metres: float = 7.5) -> dict[str, Any]:
    topology = build_phase_topology(intersection)
    if len(topology) != 4:
        raise ValueError("native action count changed")
    controlled = engine.trafficlight.getControlledLinks(intersection.id)
    phases = []
    for phase, native in zip(topology, intersection.green_phases):
        actual = {tuple(controlled[i][0][:2]) for i, state in enumerate(native.state)
                  if state in ("G", "s") and i < len(controlled) and controlled[i]}
        if actual != set(phase.links):
            raise ValueError("runtime native phase/link mismatch")
        phases.append({"action": phase.action_index, "links": [list(p) for p in phase.links], "state": native.state})
    union = {pair for phase in topology for pair in phase.links}
    incoming = sorted({p[0] for p in union})
    all_lanes = sorted({lane for pair in union for lane in pair})
    lanes: dict[str, Any] = {}
    ids: dict[str, list[str]] = {}
    for lane in all_lanes:
        ids[lane] = list(engine.lane.getLastStepVehicleIDs(lane))
        lanes[lane] = {"length": float(engine.lane.getLength(lane)),
                       "limit": float(engine.lane.getMaxSpeed(lane)),
                       "edge": engine.lane.getEdgeID(lane),
                       "speeds": [float(engine.vehicle.getSpeed(v)) for v in ids[lane]]}
        if lanes[lane]["limit"] <= 0:
            raise ValueError("native speed limit nonpositive")
    records, excluded = [], []
    for lane in incoming:
        compatible = sorted(pair for pair in union if pair[0] == lane)
        for vehicle in ids[lane]:
            upcoming = engine.vehicle.getNextTLS(vehicle)
            first = list(upcoming[0]) if upcoming else None
            observed = None
            reason = "topology_fallback"
            if first and first[0] == intersection.id:
                index = int(first[1])
                if not 0 <= index < len(controlled) or len(controlled[index]) != 1:
                    raise ValueError("ambiguous current first-TLS link")
                pair = tuple(controlled[index][0][:2])
                if engine.lane.getEdgeID(pair[0]) == lanes[lane]["edge"]:
                    if pair not in union:
                        excluded.append({"vehicle": vehicle, "lane": lane, "first_tls": first,
                                         "observed_pair": list(pair), "reason": "outside_native_union"})
                        continue
                    observed, reason = pair, "current_first_tls_intent"
                else:
                    reason = "current_lane_link_disagreement_fallback"
            pairs = [observed] if observed is not None else compatible
            speed = float(engine.vehicle.getSpeed(vehicle))
            position = float(engine.vehicle.getLanePosition(vehicle))
            leader = engine.vehicle.getLeader(vehicle, 1000)
            gap = float(leader[1]) if leader and leader[0] and leader[1] >= 0 and engine.vehicle.getLaneID(leader[0]) == lane else None
            type_id = engine.vehicle.getTypeID(vehicle)
            records.append({"vehicle": vehicle, "lane": lane, "type_id": type_id,
                            "style": style_types.get(type_id), "label_source": "PRIVILEGED_CONTROLLED_INPUT",
                            "speed": speed, "speed_ratio": speed / lanes[lane]["limit"],
                            "position": position, "distance_ratio": max(0., lanes[lane]["length"] - position) / lanes[lane]["length"],
                            "acceleration": float(engine.vehicle.getAcceleration(vehicle)), "gap": gap,
                            "first_tls": first, "attribution": reason,
                            "assignment": [{"pair": list(pair), "weight": 1 / len(pairs)} for pair in pairs]})
    raw = {"intersection_id": intersection.id, "time": float(engine.simulation.getTime()),
           "phases": phases, "controlled_links": [[list(link) for link in group] for group in controlled],
           "current_green": int(intersection._strict_green_action),
           "in_yellow": intersection._strict_transition_target is not None,
           "phase_age": float(intersection.current_phase_time),
           "lanes": lanes, "vehicles": records, "excluded": excluded}
    x, b, mask = encode_node(raw, storage_vehicle_metres)
    raw.update(common=x.tolist(), style=b.tolist(), label_available=mask.tolist())
    return raw
