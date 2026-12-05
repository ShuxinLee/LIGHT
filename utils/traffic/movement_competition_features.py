"""Read-only current movement observations for H29; no route/service forecast."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from utils.traffic.movement_competition_q import MovementLayout


def _mean(records: Sequence[dict[str, Any]], field: str) -> float:
    selected = [r for r in records if r[field] is not None]
    weight = sum(r["weight"] for r in selected)
    return sum(r["weight"] * r[field] for r in selected) / weight if weight else 0.0


def movement_features(
    records: Sequence[dict[str, Any]], receiving: Mapping[str, float],
    served: bool, phase_age: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted attribution conserves mass; missing class/gap is centered zero."""
    mass = sum(r["weight"] for r in records)
    stopped = sum(r["weight"] for r in records if r["speed"] < 0.1)
    moving = sum(r["weight"] for r in records
                 if r["speed"] >= 0.1 and r["distance"] <= r["speed"] * 10.0)
    pooled = [_mean(records, "speed_ratio"), np.clip(_mean(records, "accel") / 3, -1, 1),
              np.clip(_mean(records, "gap") / 50, 0, 1)]
    traffic = np.asarray([
        *[np.clip(v / 20, 0, 10) for v in
          (stopped, receiving["stopped"], mass, receiving["count"], moving)],
        *pooled, float(served), np.clip(phase_age / 60, 0, 1),
    ], dtype=np.float32)
    behavior = np.zeros(15, dtype=np.float32)
    known = [r for r in records if r["style"] in (0, 1, 2)]
    known_mass = sum(r["weight"] for r in known)
    if known_mass:
        for style in range(3):
            group = [r for r in known if r["style"] == style]
            if not group:
                continue
            behavior[style] = sum(r["weight"] for r in group) / known_mass
            behavior[3 + style] = _mean(group, "speed_ratio") - pooled[0]
            behavior[6 + style] = np.clip(_mean(group, "accel") / 3, -1, 1) - pooled[1]
            if any(r["gap"] is not None for r in group):
                behavior[9 + style] = np.clip(_mean(group, "gap") / 50, 0, 1) - pooled[2]
            behavior[12 + style] = 1.0
    if not np.isfinite(traffic).all() or not np.isfinite(behavior).all():
        raise ValueError("nonfinite current movement observation")
    return traffic, behavior


def runtime_layout_audit(intersection: Any, layout: MovementLayout) -> dict[str, Any]:
    controlled = intersection.eng.trafficlight.getControlledLinks(intersection.id)
    matrix = []
    for phase in intersection.green_phases:
        selected = set()
        for index, state in enumerate(phase.state):
            if state in ("G", "s") and index < len(controlled) and controlled[index]:
                selected.add(tuple(controlled[index][0][:2]))
        matrix.append([pair in selected for pair in layout.movements])
    independent = np.asarray(matrix, dtype=bool)
    passed = (len(layout.phase_movement_mask) == 4 and
              np.array_equal(independent, layout.phase_movement_mask) and
              all(row.any() for row in independent))
    return {"intersection_id": layout.intersection_id, "passed": bool(passed),
            "movements": list(layout.movements), "phase_mask": matrix,
            "green_states": [phase.state for phase in intersection.green_phases],
            "controlled_links": [[list(link) for link in group] for group in controlled]}


def snapshot_node(engine: Any, intersection: Any, layout: MovementLayout,
                  style_types: Mapping[str, int]) -> tuple[dict[str, Any], tuple[np.ndarray, ...]]:
    """Current first-TLS intended movement; never a future executed-turn label."""
    groups: list[list[dict[str, Any]]] = [[] for _ in layout.movements]
    candidates: dict[str, list[int]] = {}
    for index, (incoming, _) in enumerate(layout.movements):
        candidates.setdefault(incoming, []).append(index)
    controlled = engine.trafficlight.getControlledLinks(intersection.id)
    pair_index = {pair: i for i, pair in enumerate(layout.movements)}
    excluded = []
    seen = 0
    for incoming, compatible in candidates.items():
        limit = float(engine.lane.getMaxSpeed(incoming))
        length = float(engine.lane.getLength(incoming))
        incoming_edge = engine.lane.getEdgeID(incoming)
        if limit <= 0:
            raise ValueError("incoming lane speed limit must be positive")
        for vehicle in engine.lane.getLastStepVehicleIDs(incoming):
            seen += 1
            upcoming = engine.vehicle.getNextTLS(vehicle)
            matches = upcoming[:1] if upcoming and upcoming[0][0] == intersection.id else []
            chosen = None
            reason = "topology_fallback"
            observed_pair = None
            if matches:
                link_index = int(matches[0][1])
                if not 0 <= link_index < len(controlled) or len(controlled[link_index]) != 1:
                    raise ValueError("ambiguous current TLS link identity")
                pair = tuple(controlled[link_index][0][:2])
                observed_pair = pair
                if engine.lane.getEdgeID(pair[0]) != incoming_edge:
                    reason = "current_lane_link_disagreement_fallback"
                elif pair not in pair_index:
                    excluded.append({"vehicle": vehicle, "lane": incoming,
                                     "observed_next_tls_pair": pair,
                                     "reason": "known_link_outside_native_action_union"})
                    continue
                else:
                    chosen = [pair_index[pair]]
                    reason = "current_tls_intent"
            indices = chosen if chosen is not None else compatible
            leader = engine.vehicle.getLeader(vehicle, 1000)
            gap = None
            if leader and leader[0] and leader[1] >= 0:
                if engine.vehicle.getLaneID(leader[0]) == incoming:
                    gap = float(leader[1])
            speed = float(engine.vehicle.getSpeed(vehicle))
            record = {"vehicle": vehicle, "lane": incoming,
                      "incoming_edge": incoming_edge,
                      "speed": speed, "speed_ratio": speed / limit,
                      "accel": float(engine.vehicle.getAcceleration(vehicle)),
                      "gap": gap, "distance": max(0.0, length - engine.vehicle.getLanePosition(vehicle)),
                      "style": style_types.get(engine.vehicle.getTypeID(vehicle)),
                      "label_source": "PRIVILEGED_SYNTHETIC_CONTROLLED_INPUT",
                      "weight": 1.0 / len(indices), "attribution": reason,
                      "observed_next_tls_pair": observed_pair,
                      "first_tls_id": upcoming[0][0] if upcoming else None}
            for index in indices:
                groups[index].append(dict(record))
    phase = int(intersection._strict_green_action)
    in_yellow = intersection._strict_transition_target is not None
    age = float(intersection.current_phase_time)
    traffic, behavior, movements = [], [], []
    for index, (_, outgoing) in enumerate(layout.movements):
        receiving = {"count": len(engine.lane.getLastStepVehicleIDs(outgoing)),
                     "stopped": int(engine.lane.getLastStepHaltingNumber(outgoing))}
        served = not in_yellow and bool(layout.phase_movement_mask[phase, index])
        x, b = movement_features(groups[index], receiving, served, age)
        traffic.append(x)
        behavior.append(b)
        movements.append({"records": groups[index], "receiving": receiving,
                          "served": served, "phase_age": age})
    raw = {"time": float(engine.simulation.getTime()), "intersection_id": intersection.id,
           "seen": seen, "excluded": excluded, "movements": movements,
           "traffic": np.asarray(traffic).tolist(), "behavior": np.asarray(behavior).tolist()}
    return raw, (np.asarray(traffic), np.asarray(behavior), layout.phase_movement_mask.copy())


def common_reward_from_native(raw: Mapping[str, Any]) -> float:
    """Independent Scheme A algebra; detector queue is not the stopped metric."""
    q = float(np.mean([np.mean(values) for values in raw["incoming_detector_queue"]]))
    p = sum(raw["incoming_counts"]) - sum(raw["outgoing_counts"])
    denominator = max(1, len(raw["incoming_counts"]) + len(raw["outgoing_counts"]))
    return float(np.float32(np.clip(-q - abs(p) / denominator, -200, 200)))
