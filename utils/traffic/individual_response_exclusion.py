"""One-sided current response bounds, not ETA or a signal safety controller."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from math import isfinite
from typing import Any


def upper_distance(speed: float, accel: float, maximum: float,
                   seconds: float = 10., step: float = .5) -> float:
    if not all(isfinite(x) for x in (speed, accel, maximum, seconds, step)):
        raise ValueError("finite current parameters required")
    if speed < 0 or accel <= 0 or maximum <= 0 or seconds <= 0 or step <= 0:
        raise ValueError("positive bound parameters required")
    ticks = round(seconds / step)
    if abs(ticks * step - seconds) > 1e-9:
        raise ValueError("integer native tick horizon required")
    cap, value, distance = max(speed, maximum), speed, 0.
    for _ in range(ticks):
        value = min(cap, value + accel * step)
        distance += value * step
    return distance


def profile_bound(vehicle: dict[str, Any], seconds: float = 10.) -> float:
    profile = vehicle.get("response")
    if profile is None:
        return upper_distance(vehicle["speed"], 3., 25., seconds)
    accel, maximum = profile["accel"], profile["max_speed"]
    if not (0 < accel <= 3. and 0 < maximum <= 25.):
        raise ValueError("current response exceeds frozen source envelope")
    return upper_distance(vehicle["speed"], accel, maximum, seconds)


def shadow_rows(raw: dict[str, Any], layout: list[dict[str, Any]],
                nodes: list[str], greens: dict[str, list[str]], actions: list[int],
                seed: int, decision: int) -> dict[str, Any]:
    edge_node = {m["incoming_edge"]: m["tls"] for m in layout}
    groups: dict[tuple[str, float], list[str]] = defaultdict(list)
    current = {v: r for v, r in raw["vehicles"].items() if r["edge"] in edge_node}
    for v in sorted(current):
        r = current[v]
        if r.get("response") is not None:
            groups[(edge_node[r["edge"]], raw["lanes"][r["lane"]]["speed_limit"])].append(v)
    permuted: dict[str, dict[str, float]] = {}
    # An outcome-independent hash ordering permutes CURRENT complete tuples only.
    for (node, limit), ids in groups.items():
        order = sorted(ids, key=lambda v: hashlib.sha256(
            f"37104:{seed}:{decision}:{node}:{limit}:{v}".encode()).digest())
        for target, source in zip(ids, order):
            permuted[target] = current[source]["response"]
    samples = []
    for v, r in sorted(current.items()):
        node = edge_node[r["edge"]]
        phases = sorted({a for m in layout if m["incoming_edge"] == r["edge"]
                         for a, state in enumerate(greens[node]) if state[m["index"]] == "G"})
        lane = raw["lanes"][r["lane"]]
        distance = lane["length"] - r["position"]
        if distance < -1e-7:
            raise ValueError("current position outside source incoming lane")
        bounds = [upper_distance(r["speed"], 3., 25.), profile_bound(r),
                  profile_bound(dict(r, response=permuted.get(v)))]
        samples.append({"vehicle": v, "node": node, "edge": r["edge"],
                        "distance": distance, "protected_phases": phases,
                        "bounds": bounds, "possible": [distance <= b + 1e-7 for b in bounds],
                        "response": r.get("response"), "permuted_response": permuted.get(v)})
    certificates = []
    for index, node in enumerate(nodes):
        phase = raw["phases"][node]
        eligible = phase["yellow_target"] is None and actions[index] == phase["green"]
        group = [r for r in samples if r["node"] == node and phase["green"] in r["protected_phases"]]
        counts = [sum(r["possible"][arm] for r in group) for arm in range(3)]
        certificates.append({"node": node, "phase": phase["green"], "eligible": eligible,
                             "initial_current_count": len(group), "possible_counts": counts,
                             "no_protected_discharge": [eligible and count == 0 for count in counts]})
    return {"decision": decision, "time": raw["time"], "actions": actions,
            "samples": samples, "certificates": certificates}


def observed_crossings(before: dict[str, Any], now: dict[str, Any],
                       layout: list[dict[str, Any]]) -> list[dict[str, Any]]:
    via = {m["via"]: m for m in layout}
    keys = {f"{m['tls']}:{m['index']}": m for m in layout}
    events = []
    for v, r in now["vehicles"].items():
        old = before["vehicles"].get(v)
        if old is None:
            continue
        movement = via.get(r["lane"])
        direct = False
        if movement is None and old["first_tls"]:
            intent = old["first_tls"]
            candidate = keys.get(f"{intent[0]}:{int(intent[1])}")
            if candidate and r["lane"] == candidate["receiver"]:
                movement, direct = candidate, True
        if movement and old["edge"] == movement["incoming_edge"]:
            events.append({"vehicle": v, "node": movement["tls"], "index": movement["index"],
                           "incoming_edge": movement["incoming_edge"], "direct_receiver": direct})
    return events
