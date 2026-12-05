"""H26 read-only traces and deterministic calibration of effective service times."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from utils.traffic.network_predictive_control_recovery1 import NetworkPlanner
from utils.traffic.prefix_behavior_network_control import PrefixPlanner, PrefixSnapshot, neutralize
from utils.traffic.prefix_prediction_diagnostics import PredictionDiagnostics

STYLES = ("calm", "neutral", "aggressive")


def serialize_state(state: PrefixSnapshot) -> dict[str, Any]:
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in state.__dict__.items()}


def deserialize_state(row: dict[str, Any]) -> PrefixSnapshot:
    values = dict(row)
    for key in ("queue", "occupancy", "arrivals", "turn_share", "headway", "startup",
                "current_actions", "green_age", "reward_queue", "reward_occupancy"):
        if values[key] is not None:
            values[key] = np.array(values[key], dtype=int if key == "current_actions" else float)
    values["cohorts"] = tuple(tuple((style, mass) for style, mass in queue) for queue in values["cohorts"])
    values["typed_arrivals"] = tuple(tuple(item) for item in values["typed_arrivals"])
    return PrefixSnapshot(**values)


class ParameterDiagnostics(PredictionDiagnostics):
    def __init__(self, live: Any, directory: Path) -> None:
        super().__init__(live, directory)
        from scripts import run_h22_high_res_service_trace as raw
        raw.STEP_LENGTH = 0.5
        subdirectory = directory / "service_trace"
        subdirectory.mkdir()
        self.trace = raw.HighResolutionTraceCollector(live.world, subdirectory)
        topology = live.topology
        with (directory / "topology.npz").open("xb") as handle:
            np.savez(handle, **{key: value for key, value in topology.__dict__.items()
                              if isinstance(value, np.ndarray)})
        (directory / "topology_names.json").write_text(json.dumps({
            "lane_ids": topology.lane_ids, "node_ids": topology.node_ids,
            "action_counts": topology.action_counts}), encoding="utf-8")

    def forecast(self, now: float, state: PrefixSnapshot, action: np.ndarray) -> None:
        if self.pending is not None:
            raise RuntimeError("unclosed calibration observation interval")
        t, s = self.live.topology, self.live.settings
        neutral = neutralize(state)
        plan = np.tile(action, (s.horizon_intervals, 1))
        original = NetworkPlanner(t, s).rollout(neutral, plan)
        check = PrefixPlanner(t, s).rollout(neutral, plan)
        self.neutral_limit_error = max(self.neutral_limit_error, abs(original.cost - check.cost),
            float(np.abs(original.queue - check.queue).max()),
            float(np.abs(original.occupancy - check.occupancy).max()))
        self.style_mass_error = max(self.style_mass_error, check.style_mass_error, check.conservation_error)
        served = np.bincount(t.source, weights=t.allowed[np.arange(len(t.node_ids)), action].sum(axis=0),
                             minlength=len(state.queue)) > 0
        self.pending = {"time": now, "end_time": now + s.interval_seconds,
            "action": action.tolist(), "initial_queue": state.queue.tolist(),
            "eligible": ((t.owner >= 0) & (state.queue >= 3) & served).tolist(),
            "snapshot": serialize_state(state), "baseline_counts": self.counts.copy(),
            "initial_exclusions": dict(self.exclusions)}

    def before_step(self) -> None:
        super().before_step()
        self.trace.before_step()

    def after_step(self) -> None:
        self.trace.after_step()
        super().after_step()

    def close(self, directory: Path) -> dict[str, Any]:
        trace = self.trace.close()
        (directory / "service_trace" / "trace_audit.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
        return {**super().close(directory), "service_trace": trace}


def classify_events(directory: Path, seed: int) -> list[dict[str, Any]]:
    """Every confirmed crossing retains separate startup/headway eligibility reasons."""
    def load(file: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (directory / file).read_text(encoding="utf-8").splitlines()]
    signals, queues, crossings = load("signals.jsonl"), load("queue_observations.jsonl"), load("crossings.jsonl")
    onsets: dict[tuple[str, int], float | None] = {}
    episodes: dict[tuple[float, str, int], float | None] = {}
    for row in signals:
        for node, state in row["states"].items():
            for index, character in enumerate(state):
                key = (node, index)
                if character in "Gg":
                    if onsets.get(key) is None:
                        onsets[key] = float(row["time"])
                else:
                    onsets[key] = None
                episodes[float(row["time"]), node, index] = onsets[key]
    queued: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in queues:
        queued[row["vehicle"], row["incoming"]].append(float(row["time"]))
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for raw in crossings:
        row = dict(raw, seed=seed, style=str(raw["type"]).removeprefix("behavior_"))
        onset = episodes.get((float(row["start"]), row["intersection"], row["link_index"]))
        row["green_onset"] = onset
        key = (row["intersection"], row["link_index"], row["incoming"], row["outgoing"], onset)
        groups[key].append(row)
    classified: list[dict[str, Any]] = []
    for key, values in groups.items():
        values.sort(key=lambda row: row["end"])
        previous = None
        for index, row in enumerate(values):
            onset = row["green_onset"]
            observations = queued[row["vehicle"], row["incoming"]]
            common = "unknown_style" if row["style"] not in STYLES else (
                "noncontinuous_green" if onset is None or row["signal_before"] not in "Gg"
                or row["signal_after"] not in "Gg" else "")
            for metric in ("startup", "headway"):
                reason, value = common, None
                if not reason and metric == "startup":
                    if onset <= 0:
                        reason = "left_censored_initial_green"
                    elif index != 0:
                        reason = "not_first_movement_crossing"
                    else:
                        value = float(row["end"]) - onset
                        if not .5 <= value <= 10:
                            reason = "outside_registered_range"
                        elif not any(onset - 5 <= time <= onset for time in observations):
                            reason = "no_queued_witness_at_green"
                if not reason and metric == "headway":
                    if previous is None or previous["signal_after"] not in "Gg":
                        reason = "no_previous_green_crossing"
                    else:
                        value = float(row["end"]) - float(previous["end"])
                        if not .5 <= value <= 5:
                            reason = "outside_registered_range"
                        elif not any(float(row["start"]) - 5 <= time <= row["start"] for time in observations):
                            reason = "no_recent_queued_follower"
                classified.append({**row, "metric": metric, "value_seconds": value,
                    "eligible": not reason, "exclusion_reason": reason or "NONE"})
            previous = row
    return classified


def fit_profiles(events: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in events if row["eligible"]]
    profiles: dict[str, Any] = {}
    for method in ("pooled", "behavior"):
        profile: dict[str, Any] = {}
        for metric, field in (("headway", "headway_seconds"), ("startup", "startup_seconds")):
            table = {}
            for style in STYLES:
                values = [row["value_seconds"] for row in eligible if row["metric"] == metric
                          and (method == "pooled" or row["style"] == style)]
                if not values:
                    raise ValueError("missing registered calibration group;no fallback fit")
                table[style] = float(median(values))
            profile[field] = table
        profiles[method] = profile
    return profiles
