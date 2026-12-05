"""Current long-road cohorts and overlapping, budget-fixed arrival labels."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

from utils.traffic.individual_arrival_release import current_rows, permuted_styles
from utils.traffic.source_scaled_long_arrival import fixedtime_plan_frames


def cohort_starts(seconds: int, horizon: int = 80, cadence: int = 20) -> list[int]:
    if horizon != 80 or cadence != 20 or seconds < horizon or seconds % 10:
        raise ValueError("registered complete episode budget required")
    return list(range(0, seconds - horizon + 1, cadence))


def long_current_rows(raw: Mapping[str, Any], layout: Sequence[Mapping[str, Any]],
                      nodes: Sequence[str], greens: Mapping[str, Sequence[str]],
                      actions: Sequence[int], cfg: Mapping[str, Any], seed: int,
                      decision: int) -> tuple[list[dict[str, Any]], dict[str, list]]:
    # The initial full-road scope is distinct from the unchanged 200m leader cap.
    expanded = dict(cfg, feature_radius_m=max(l["length"] for l in raw["lanes"].values()))
    physical = current_rows(raw, layout, nodes, greens, actions, expanded, seed, decision)
    plans = {node: fixedtime_plan_frames(raw["phases"][node], greens[node], 80.) for node in nodes}
    rows = []
    for row in physical:
        if row["physical"][0] <= 200.:
            continue
        lane = raw["lanes"][raw["vehicles"][row["vehicle"]]["lane"]]
        if row["physical"][0] > lane["length"] + 1e-9:
            raise ValueError("initial vehicle outside current lane geometry")
        leader = raw["vehicles"][row["vehicle"]]["leader"]
        row["physical"][4] = min(200., max(0., leader["gap"])) if leader else 200.
        link = int(row["movement"].rsplit(":", 1)[1])
        frames = plans[row["node"]]
        first = (0. if raw["phases"][row["node"]]["state"][link] == "G"
                 and frames[0]["phase"]["state"][link] == "G"
                 else next((f["offset"] for f in frames if f["phase"]["state"][link] == "G"), 80.))
        row["plan"] = [float(first), .5 * sum(f["phase"]["state"][link] == "G" for f in frames)]
        row["eligible"] = [True, False, False]
        rows.append(row)
    shuffled = permuted_styles(rows, cfg["permutation_seed"])
    for row, style in zip(rows, shuffled):
        row["permuted_style"] = style
    return rows, plans


class LongArrivalLabels:
    """Only initial cars, no arrivals/departures appended to a frozen cohort."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], initial: Mapping[str, Any],
                 layout: Sequence[Mapping[str, Any]]) -> None:
        self.rows = deepcopy(list(rows))
        self.start = float(initial["time"])
        self.previous = initial
        self.times: dict[str, float | None] = {r["vehicle"]: None for r in rows}
        self.changed = dict.fromkeys(self.times, False)
        self.lost = dict.fromkeys(self.times, False)
        self.vias = {m["via"]: f"{m['tls']}:{m['index']}" for m in layout}
        self.ticks = 0

    def tick(self, raw: Mapping[str, Any]) -> None:
        elapsed = raw["time"] - self.start
        if abs(raw["time"] - self.previous["time"] - .5) > 1e-9 or elapsed > 80.:
            raise ValueError("continuous registered 80s window required")
        for row in self.rows:
            v = row["vehicle"]
            before, now = self.previous["vehicles"].get(v), raw["vehicles"].get(v)
            if now is None:
                self.lost[v] |= self.times[v] is None
                continue
            arrived = (now["edge"] == row["incoming_edge"]
                       and raw["lanes"][now["lane"]]["length"] - now["position"] <= 20.)
            if before and before["edge"] == row["incoming_edge"]:
                realized = self.vias.get(now["lane"])
                match = realized == row["movement"] or (
                    not realized and now["lane"] == row["receiver"] and before["first_tls"]
                    and f"{before['first_tls'][0]}:{int(before['first_tls'][1])}" == row["movement"])
                arrived |= bool(match)
                self.changed[v] |= bool(realized and realized != row["movement"])
            if arrived and self.times[v] is None:
                self.times[v] = float(elapsed)
        self.previous = raw
        self.ticks += 1

    def finish(self) -> list[dict[str, Any]]:
        if self.ticks != 160 or abs(self.previous["time"] - self.start - 80.) > 1e-9:
            raise ValueError("partial cohort cannot manufacture complete labels")
        return [dict(row, arrival_event=int(self.times[row["vehicle"]] is not None),
                     arrival_restricted_time=float(self.times[row["vehicle"]] or 80.),
                     arrival_censored=self.times[row["vehicle"]] is None,
                     intent_realization_changed=self.changed[row["vehicle"]],
                     lost_without_observed_arrival=self.lost[row["vehicle"]]) for row in self.rows]
