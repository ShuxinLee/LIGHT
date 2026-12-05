"""Prospective startup intervals; independent of simulator control and rewards."""
from __future__ import annotations
from copy import deepcopy
from typing import Any


class StartupTracker:
    """One original-front-vehicle risk set per lane green onset."""
    def __init__(self, horizon_seconds: float = 10.) -> None:
        if horizon_seconds <= 0:
            raise ValueError("positive horizon required")
        self.horizon = horizon_seconds
        self.pending: dict[str, dict[str, Any]] = {}

    def observe(self, start: float, end: float, before: dict, after: dict,
                vehicles_after: dict[str, str], exclusions: set[str]) -> list[dict]:
        if end <= start:
            raise ValueError("non-increasing observation interval")
        completed = []
        for lane, new in after.items():
            old = before[lane]
            if not old["green"] and new["green"]:
                if lane in self.pending:
                    raise ValueError("uncensored previous onset")
                row = {"incoming_lane": lane, "intersection_id": new["intersection_id"],
                    "executed_action_id": new["action_id"], "signal_state": new["state"],
                    "green_onset_interval": [start, end], "pre_onset_feature_time": start,
                    "pre_onset_features": deepcopy(old["features"]), "vehicle": old["front"],
                    "initially_queued": old["queued"], "empty_at_onset": old["front"] is None,
                    "event": False, "observation_end": end}
                if old["front"] is None:
                    row.update(termination="EMPTY_NOT_ZERO_LATENCY", latency_interval=None)
                    completed.append(row)
                else:
                    self.pending[lane] = row
        for lane, row in list(self.pending.items()):
            new = after[lane]
            vehicle = row["vehicle"]
            destination = vehicles_after.get(vehicle)
            reason = None
            if vehicle in exclusions:
                reason = "PHYSICAL_EVENT_CENSOR"
            elif not new["green"] or new["state"] != row["signal_state"]:
                reason = "PHASE_CHANGE_CENSOR"
            elif destination is None:
                reason = "DISAPPEARANCE_CENSOR"
            elif destination in new["destinations"]:
                row["event"] = True
                reason = "ORIGINAL_FRONT_CROSSING"
            elif destination != lane:
                reason = "LANE_CHANGE_CENSOR"
            elif end - row["green_onset_interval"][0] >= self.horizon:
                reason = "HORIZON_CENSOR"
            if reason:
                lo, hi = row["green_onset_interval"]
                row["termination"] = reason
                # Both onset and crossing are interval-resolved, not exact times.
                row["latency_interval"] = [max(0., start - hi), end - lo] if row["event"] else None
                row["observation_end"] = end if reason == "HORIZON_CENSOR" or row["event"] else start
                completed.append(self.pending.pop(lane))
        return completed

    def close(self, time: float) -> list[dict]:
        rows = list(self.pending.values())
        self.pending.clear()
        for row in rows:
            row.update(termination="TRAJECTORY_END_CENSOR", observation_end=time, latency_interval=None)
        return rows
