"""Current individual features and fixed-window labels; no simulator mutation."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from math import isfinite
from typing import Any, Mapping, Sequence

import numpy as np

PHYSICAL_FEATURES = (
    "distance_m", "speed", "acceleration", "speed_limit", "leader_gap_m",
    "leader_speed", "leader_known", "stopped_ahead", "receiver_occupancy",
    "receiver_count", "movement_queue", "actual_phase_age", "committed_green_delay",
    "current_r", "current_G", "current_g", "current_s", "current_y",
    "committed_r", "committed_G", "committed_g", "committed_s", "switch_requested",
)
TARGETS = ("arrival", "release", "start")


def current_rows(raw: Mapping[str, Any], layout: Sequence[Mapping[str, Any]],
                 nodes: Sequence[str], greens: Mapping[str, Sequence[str]],
                 actions: Sequence[int], cfg: Mapping[str, Any], seed: int,
                 decision: int) -> list[dict[str, Any]]:
    if len(nodes) != 16 or len(actions) != 16 or len(set(nodes)) != 16:
        raise ValueError("all16 current action/observation boundary required")
    if any(type(a) is not int or a not in range(4) for a in actions):
        raise ValueError("original four action ids required")
    links = {f"{m['tls']}:{m['index']}": m for m in layout}
    edges = {m["incoming_edge"] for m in layout}
    intentions: dict[str, str] = {}
    queues = dict.fromkeys(links, 0)
    for vehicle, row in raw["vehicles"].items():
        if row["edge"] not in edges:
            continue
        tls = row["first_tls"]
        key = f"{tls[0]}:{int(tls[1])}" if tls else ""
        if key not in links or links[key]["incoming_edge"] != row["edge"]:
            raise ValueError("unknown current incoming intent:" + vehicle)
        intentions[vehicle] = key
        queues[key] += row["speed"] < cfg["stopped_threshold"]
    result = []
    for vehicle in sorted(intentions):
        car = raw["vehicles"][vehicle]
        lane = raw["lanes"][car["lane"]]
        distance = max(0., lane["length"] - car["position"])
        if distance > cfg["feature_radius_m"]:
            continue
        movement = links[intentions[vehicle]]
        node, link = movement["tls"], movement["index"]
        phase = raw["phases"][node]
        action = actions[nodes.index(node)]
        if phase["yellow_target"] is not None and action != phase["yellow_target"]:
            raise ValueError("committed action changes in-progress native yellow")
        leader = car["leader"]
        current_char = phase["state"][link]
        next_char = greens[node][action][link]
        if current_char not in "rGgsy" or next_char not in "rGgs":
            raise ValueError("unknown actual native signal character")
        switch = action != phase["green"]
        delay = (max(0., cfg["yellow_seconds"] - phase["phase_age"]) if phase["yellow_target"] is not None
                 else cfg["yellow_seconds"] if switch else 0.)
        receiver = raw["lanes"][movement["receiver"]]
        ahead = sum(raw["vehicles"][v]["speed"] < cfg["stopped_threshold"] and
                    raw["vehicles"][v]["position"] > car["position"] for v in lane["ids"])
        features = [distance, car["speed"], car["acceleration"], lane["speed_limit"],
            min(cfg["feature_radius_m"], max(0., leader["gap"])) if leader else cfg["feature_radius_m"],
            leader["speed"] if leader else lane["speed_limit"], float(leader is not None),
            float(ahead), receiver["occupancy_percent"] / 100., float(len(receiver["ids"])),
            float(queues[intentions[vehicle]]), phase["phase_age"], delay,
            *[float(current_char == char) for char in "rGgsy"],
            *[float(next_char == char) for char in "rGgs"], float(switch)]
        if len(features) != len(PHYSICAL_FEATURES) or not all(isfinite(v) for v in features):
            raise ValueError("finite frozen physical inputs required")
        style = car["style"]
        if style not in (None, 0, 1, 2):
            raise ValueError("unknown individual style encoding")
        result.append({"seed": seed, "decision": decision, "time": raw["time"],
            "vehicle": vehicle, "node": node, "movement": intentions[vehicle],
            "incoming_edge": movement["incoming_edge"], "via": movement["via"],
            "receiver": movement["receiver"], "action": action, "physical": features,
            "style": style, "eligible": [distance > cfg["arrival_radius_m"], True,
                                           car["speed"] < cfg["stopped_threshold"]]})
    return result


def permuted_styles(rows: Sequence[Mapping[str, Any]], permutation_seed: int) -> list[int | None]:
    result = [row["style"] for row in rows]
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if row["style"] is not None:
            groups.setdefault(row["node"], []).append(index)
    for node, indices in groups.items():
        first = rows[indices[0]]
        key = f"{permutation_seed}:{first['seed']}:{first['decision']}:{node}"
        number = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        shuffled = np.random.default_rng(number).permutation([rows[i]["style"] for i in indices]).tolist()
        for index, value in zip(indices, shuffled):
            result[index] = int(value)
    return result


def model_input(row: Mapping[str, Any], arm: str) -> list[float]:
    if arm not in ("physical", "behavior", "permutation"):
        raise ValueError("unknown matched predictor arm")
    style = None if arm == "physical" else row["permuted_style"] if arm == "permutation" else row["style"]
    return list(row["physical"]) + [float(style == k) if style is not None else 0. for k in range(3)]


class FixedWindowLabels:
    def __init__(self, rows: Sequence[Mapping[str, Any]], initial: Mapping[str, Any],
                 layout: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]) -> None:
        self.rows = deepcopy(list(rows))
        self.start = float(initial["time"])
        self.previous = initial
        self.cfg = cfg
        self.events = {row["vehicle"]: [None, None, None] for row in rows}
        self.realization_change = dict.fromkeys(self.events, False)
        self.lost_without_release = dict.fromkeys(self.events, False)
        self.links = {m["via"]: f"{m['tls']}:{m['index']}" for m in layout}
        self.ticks = 0

    def tick(self, raw: Mapping[str, Any]) -> None:
        dt = raw["time"] - self.previous["time"]
        elapsed = raw["time"] - self.start
        if abs(dt - self.cfg["step_seconds"]) > 1e-9 or elapsed > self.cfg["window_seconds"] + 1e-9:
            raise ValueError("fixed causal window clock violated")
        for row in self.rows:
            vehicle = row["vehicle"]
            now = raw["vehicles"].get(vehicle)
            before = self.previous["vehicles"].get(vehicle)
            events = self.events[vehicle]
            if now is None:
                self.lost_without_release[vehicle] |= events[1] is None
                continue
            if row["eligible"][0] and events[0] is None and now["edge"] == row["incoming_edge"]:
                lane = raw["lanes"][now["lane"]]
                if lane["length"] - now["position"] <= self.cfg["arrival_radius_m"]:
                    events[0] = elapsed
            if row["eligible"][2] and events[2] is None and now["speed"] >= self.cfg["start_threshold"]:
                events[2] = elapsed
            if before is not None and before["edge"] == row["incoming_edge"]:
                realized = self.links.get(now["lane"])
                if realized:
                    if realized == row["movement"]:
                        events[1] = elapsed if events[1] is None else events[1]
                        if row["eligible"][0] and events[0] is None:
                            events[0] = elapsed
                    else:
                        self.realization_change[vehicle] = True
                elif now["lane"] == row["receiver"] and before["first_tls"] and f"{before['first_tls'][0]}:{int(before['first_tls'][1])}" == row["movement"]:
                    events[1] = elapsed if events[1] is None else events[1]
                    if row["eligible"][0] and events[0] is None:
                        events[0] = elapsed
        self.previous = raw
        self.ticks += 1

    def finish(self) -> list[dict[str, Any]]:
        if self.ticks != self.cfg["action_ticks"] or abs(self.previous["time"] - self.start - self.cfg["window_seconds"]) > 1e-9:
            raise ValueError("partial window cannot create complete labels")
        for row in self.rows:
            times = self.events[row["vehicle"]]
            row["event"] = [int(value is not None) if eligible else None for value, eligible in zip(times, row["eligible"])]
            row["restricted_time"] = [float(value if value is not None else self.cfg["window_seconds"]) if eligible else None for value, eligible in zip(times, row["eligible"])]
            row["censored"] = [bool(eligible and value is None) for value, eligible in zip(times, row["eligible"])]
            row["intent_realization_changed"] = self.realization_change[row["vehicle"]]
            row["lost_without_observed_release"] = self.lost_without_release[row["vehicle"]]
        return self.rows


def row_hash(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(f"{row['seed']}:{row['decision']}:{row['vehicle']}".encode()).hexdigest()
