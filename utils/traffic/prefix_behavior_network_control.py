"""H25 ordered queue-service extension of the frozen H24 network predictor."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import ceil
from typing import Any, Iterable

import numpy as np

from utils.traffic.network_predictive_control_recovery1 import (
    LiveNetworkModel, NetworkPlanner, NetworkSnapshot, Rollout, projected_reward_cost,
)

Cohort = tuple[str, float]


def append_cohort(queue: deque[Cohort], style: str, mass: float) -> None:
    if mass <= 0:
        return
    if queue and queue[-1][0] == style:
        queue[-1] = (style, queue[-1][1] + mass)
    else:
        queue.append((style, mass))


def consume_prefix(queue: deque[Cohort], mass: float) -> list[Cohort]:
    """Remove and return the discharged FIFO style mass, never create vehicles."""
    removed: list[Cohort] = []
    remaining = max(0.0, mass)
    while remaining > 1e-12 and queue:
        style, available = queue.popleft()
        taken = min(available, remaining)
        removed.append((style, taken))
        remaining -= taken
        if available > taken:
            queue.appendleft((style, available - taken))
    if remaining > 1e-8:
        raise ValueError("discharge exceeds represented prefix mass")
    return removed


def service_potential(queue: Iterable[Cohort], seconds: float,
                      headways: dict[str, float] | Any) -> float:
    remaining, result = max(0.0, seconds), 0.0
    for style, mass in queue:
        headway = headways[style]
        taken = min(mass, remaining / headway)
        result += taken
        remaining -= taken * headway
        if remaining <= 1e-12:
            break
    return result


@dataclass(frozen=True)
class PrefixSnapshot(NetworkSnapshot):
    cohorts: tuple[tuple[Cohort, ...], ...] = ()
    typed_arrivals: tuple[tuple[int, int, str, float], ...] = ()


@dataclass(frozen=True)
class PrefixRollout(Rollout):
    first_queue: np.ndarray
    first_served: np.ndarray
    style_mass_error: float


def neutralize(state: PrefixSnapshot) -> PrefixSnapshot:
    return replace(state,
        cohorts=tuple((("neutral", float(q)),) if q > 0 else () for q in state.queue),
        typed_arrivals=tuple((tick, lane, "neutral", mass)
                             for tick, lane, _, mass in state.typed_arrivals))


class PrefixLiveModel(LiveNetworkModel):
    def snapshot(self, behavior: bool) -> PrefixSnapshot:
        base = super().snapshot(False)
        s, t, eng = self.settings, self.topology, self.world.eng
        cohorts: list[tuple[Cohort, ...]] = []
        arrivals: list[tuple[int, int, str, float]] = []
        unknown = 0
        counts = {style: 0 for style in s.headway_seconds}
        for lane, j in self.lane_index.items():
            stopped: list[tuple[float, str, str]] = []
            for vehicle in eng.lane.getLastStepVehicleIDs(lane):
                velocity = float(eng.vehicle.getSpeed(vehicle))
                position = float(eng.vehicle.getLanePosition(vehicle))
                style = "neutral"
                if behavior:
                    kind = str(eng.vehicle.getTypeID(vehicle))
                    style = s.type_ids.get(kind, "neutral")
                    unknown += int(kind not in s.type_ids)
                if velocity < s.stopped_speed_threshold:
                    stopped.append((position, str(vehicle), style))
                    counts[style] += 1
                elif t.owner[j] >= 0:
                    eta = max(1, ceil(max(0.0, self.length[j] - position)
                                      / max(velocity, 0.1) / s.model_tick_seconds))
                    if eta <= s.ticks:
                        arrivals.append((eta, j, style, 1.0))
            ordered: deque[Cohort] = deque()
            for _, _, style in sorted(stopped, key=lambda v: (-v[0], v[1])):
                append_cohort(ordered, style, 1.0)
            cohorts.append(tuple(ordered))
        return PrefixSnapshot(**{**base.__dict__, "diagnostics": {
            **base.diagnostics, "perfect_synthetic_style_access": behavior,
            "style_counts_stopped": counts, "unknown_current_types": unknown,
            "behavior_representation": "ordered_current_queue_prefix_and_typed_arrivals",
        }}, cohorts=tuple(cohorts), typed_arrivals=tuple(arrivals))


class PrefixPlanner(NetworkPlanner):
    def validate_snapshot(self, state: PrefixSnapshot) -> None:
        super().validate_snapshot(state)
        if len(state.cohorts) != len(state.queue):
            raise ValueError("one prefix queue required for each model lane")
        for lane, queue in enumerate(state.cohorts):
            if any(style not in self.settings.headway_seconds or not np.isfinite(mass)
                   or mass <= 0 for style, mass in queue):
                raise ValueError("invalid style or prefix mass")
            if abs(sum(m for _, m in queue) - state.queue[lane]) > 1e-8:
                raise ValueError("queue prefix mass mismatch")
        arrivals = np.zeros_like(state.arrivals)
        for tick, lane, style, mass in state.typed_arrivals:
            if not 0 <= tick <= self.settings.ticks or not 0 <= lane < len(state.queue):
                raise ValueError("typed arrival index invalid")
            if style not in self.settings.headway_seconds or not np.isfinite(mass) or mass <= 0:
                raise ValueError("typed arrival invalid")
            arrivals[tick, lane] += mass
        if not np.allclose(arrivals, state.arrivals, atol=1e-10, rtol=0):
            raise ValueError("typed arrival mass mismatch")

    def rollout(self, state: PrefixSnapshot, plan: np.ndarray) -> PrefixRollout:
        s, t = self.settings, self.topology
        if plan.shape != (s.horizon_intervals, len(t.node_ids)):
            raise ValueError("joint plan horizon/phase shape mismatch")
        for actions in plan:
            self.validate_actions(actions)
        q, n, arrivals = state.queue.copy(), state.occupancy.copy(), state.arrivals.copy()
        queues = [deque(queue) for queue in state.cohorts]
        scheduled: list[list[tuple[int, str, float]]] = [[] for _ in range(s.ticks + 1)]
        for tick, lane, style, mass in state.typed_arrivals:
            scheduled[tick].append((lane, style, mass))
        initial_mass = float(n.sum())
        initial_excess = np.maximum(0.0, n - t.capacity)
        previous, ages = state.current_actions.copy(), state.green_age.copy()
        nodes = np.arange(len(t.node_ids))
        startup = np.array([s.startup_seconds[queue[0][0] if queue else "neutral"]
                            for queue in queues])
        cost, exited, worst_excess, style_error = 0.0, 0.0, 0.0, 0.0
        first_queue = q.copy()
        first_served = np.zeros_like(q)
        dt = s.model_tick_seconds
        ticks_per_interval = s.interval_seconds // dt
        for tick in range(s.ticks):
            slot, local_tick = divmod(tick, ticks_per_interval)
            actions = plan[slot]
            if local_tick == 0:
                changed = actions != previous
                ages = np.where(changed, -s.yellow_seconds, ages)
                for lane in np.flatnonzero((t.owner >= 0) & changed[np.maximum(0, t.owner)]):
                    startup[lane] = s.startup_seconds[queues[lane][0][0] if queues[lane] else "neutral"]
                previous = actions.copy()
            q += arrivals[tick]
            for lane, style, mass in scheduled[tick]:
                append_cohort(queues[lane], style, mass)
            exits = np.where(t.owner < 0, np.minimum(n, n / t.travel_ticks), 0.0)
            n -= exits
            trimmed = np.maximum(0.0, q - n)
            for lane in np.flatnonzero(trimmed > 0):
                remaining = float(trimmed[lane])
                while remaining > 1e-12 and queues[lane]:
                    style, mass = queues[lane].pop()
                    taken = min(mass, remaining)
                    remaining -= taken
                    if mass > taken:
                        queues[lane].append((style, mass - taken))
            q = np.minimum(q, n)
            exited += float(exits.sum())
            permitted = t.allowed[nodes, actions].sum(axis=0)
            lane_age = ages[np.maximum(0, t.owner)]
            service_time = np.clip(lane_age + dt - startup, 0.0, dt)
            potential = np.zeros_like(q)
            active_sources = np.unique(t.source[permitted > 0])
            for lane in active_sources:
                potential[lane] = min(q[lane], service_potential(
                    queues[lane], float(service_time[lane]), s.headway_seconds))
            proposed = potential[t.source] * state.turn_share * permitted
            desired_in = np.bincount(t.destination, weights=proposed, minlength=len(n))
            available = np.maximum(0.0, t.capacity - n)
            factor = np.ones_like(n)
            busy = desired_in > 0
            factor[busy] = np.minimum(1.0, available[busy] / desired_in[busy])
            flows = proposed * factor[t.destination]
            outgoing = np.bincount(t.source, weights=flows, minlength=len(n))
            incoming = np.bincount(t.destination, weights=flows, minlength=len(n))
            removed = {int(lane): consume_prefix(queues[lane], float(outgoing[lane]))
                       for lane in np.flatnonzero(outgoing > 0)}
            q -= outgoing
            n += incoming - outgoing
            targets = tick + 1 + t.travel_ticks[t.destination]
            valid = (targets <= s.ticks) & (t.owner[t.destination] >= 0)
            np.add.at(arrivals, (targets[valid], t.destination[valid]), flows[valid])
            for movement in np.flatnonzero(valid & (flows > 0)):
                source, dest = int(t.source[movement]), int(t.destination[movement])
                for style, mass in removed[source]:
                    scheduled[int(targets[movement])].append((dest, style,
                        mass * float(flows[movement] / outgoing[source])))
            ages += dt
            if slot == 0:
                first_served += outgoing
            worst_excess = max(worst_excess, float(np.maximum(0.0, n - t.capacity - initial_excess).max()))
            if local_tick + 1 == ticks_per_interval:
                cost += projected_reward_cost(t, state, q, n)
                represented = np.array([sum(m for _, m in queue) for queue in queues])
                style_error = max(style_error, float(np.abs(represented - q).max()))
                if slot == 0:
                    first_queue = q.copy()
        return PrefixRollout(cost, q, n, exited, abs(float(n.sum()) + exited - initial_mass),
                             worst_excess, first_queue, first_served, style_error)
