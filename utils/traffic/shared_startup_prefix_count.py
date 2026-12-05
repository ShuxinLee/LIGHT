"""H28 causal initial-prefix count shadow predictor, never an acting controller."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from utils.traffic.service_clock_diagnostics import ClockDiagnostics, initial_queue

STYLES = ("calm", "neutral", "aggressive")


def decision_end(now: float) -> float:
    if not math.isfinite(now) or now < 0:
        raise ValueError("invalid simulation clock")
    return (math.floor(now / 10) + 1) * 10.0


def validate_profile(profile: dict[str, Any]) -> None:
    if set(profile["style_h"]) != set(STYLES):
        raise ValueError("exactly three known headways required")
    if any(not math.isfinite(float(v)) or float(v) <= 0 for v in
           [profile["tau"], profile["pooled_h"], *profile["style_h"].values()]):
        raise ValueError("positive finite times required; no clipping or fallback")


def prefix_count(styles: list[str], seconds: float, profile: dict[str, Any], behavior: bool) -> int:
    validate_profile(profile)
    if not math.isfinite(seconds) or seconds < 0 or any(s not in STYLES for s in styles):
        raise ValueError("unknown style or invalid window")
    time = float(profile["tau"])
    count = 0
    for rank, style in enumerate(styles):
        if rank:
            time += float(profile["style_h"][style] if behavior else profile["pooled_h"])
        if time > seconds:
            break
        count += 1
    return count


def observed_episode(now: float, onset: dict[str, Any], unique: bool,
                     signal: str, profile: dict[str, Any] | None) -> dict[str, Any]:
    queue = onset["initial_queue"]
    styles = [v["type"].removeprefix("behavior_") for v in queue]
    reasons = []
    if onset["left_censored"]:
        reasons.append("LEFT_CENSORED_INITIAL_GREEN")
    if len(queue) < 3:
        reasons.append("INITIAL_QUEUE_BELOW_THREE")
    if any(s not in STYLES for s in styles):
        reasons.append("UNKNOWN_INITIAL_STYLE")
    if not unique:
        reasons.append("NONUNIQUE_STATIC_MOVEMENT")
    eligible = not reasons
    end = decision_end(now)
    counts = Counter(styles)
    leaders = [s for s, n in counts.items() if n == max(counts.values())] if counts else []
    majority = leaders[0] if len(leaders) == 1 else "mixed_tie" if leaders else "NONE"
    return {"time": now, "decision_end": end, "window_seconds": end - now,
        "intersection": onset["intersection"], "link_index": onset["link_index"],
        "incoming": onset["incoming"], "outgoing": onset["outgoing"],
        "initial_queue": queue, "initial_styles": styles, "initial_queue_count": len(queue),
        "majority_style": majority, "eligible": eligible, "ineligibility_reasons": reasons,
        "signal_character": signal, "receiving_vehicle_count": onset["receiving"]["vehicle_count"],
        "pooled_count": prefix_count(styles, end - now, profile, False) if eligible and profile else None,
        "behavior_count": prefix_count(styles, end - now, profile, True) if eligible and profile else None,
        "profile_sha256": hashlib.sha256(json.dumps(profile, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if profile else None, "prediction_before_simulation": True}


class PrefixCountDiagnostics(ClockDiagnostics):
    def __init__(self, live: Any, directory: Path, profile: dict[str, Any] | None) -> None:
        super().__init__(live, directory)
        if profile is not None:
            validate_profile(profile)
        self.profile = profile
        self.predictions = (directory / "causal_prefix_predictions.jsonl").open("x", encoding="utf-8")
        self.prediction_episodes = 0

    def _step_sim(self) -> Any:
        eng = self.world.eng
        now = float(eng.simulation.getTime())
        signals = self.signals()
        for lane, links in self.corrected.links.items():
            vehicles = []
            for v in eng.lane.getLastStepVehicleIDs(lane):
                length = float(eng.lane.getLength(lane))
                position = float(eng.vehicle.getLanePosition(v))
                vehicles.append({"vehicle": str(v), "incoming": lane, "distance": length - position,
                    "speed": float(eng.vehicle.getSpeed(v)), "type": str(eng.vehicle.getTypeID(v)),
                    "lane_length": length, "position": position})
            for node, index, outgoing, via in links:
                if signals[node][index] not in "Gg" or (self.previous_post is not None
                        and self.previous_post[node][index] in "Gg"):
                    continue
                onset = {"intersection": node, "link_index": index, "incoming": lane, "outgoing": outgoing,
                    "initial_queue": initial_queue(vehicles, lane), "left_censored": self.previous_post is None,
                    "receiving": {"vehicle_count": len(eng.lane.getLastStepVehicleIDs(outgoing))}}
                row = observed_episode(now, onset, len(set(links)) == 1, signals[node][index], self.profile)
                self.predictions.write(json.dumps(row, allow_nan=False) + "\n")
                self.prediction_episodes += 1
        return super()._step_sim()

    def close(self, directory: Path) -> dict[str, Any]:
        self.predictions.close()
        return {**super().close(directory), "causal_prefix_prediction_episodes": self.prediction_episodes,
                "prefix_predictions_shadow_only": True}
