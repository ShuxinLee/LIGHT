"""Finite-storage network phase planning; experimental, not validated optimal."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any, Mapping, Sequence

import numpy as np

from utils.traffic.phase_pressure import build_phase_topology


@dataclass(frozen=True)
class PlannerSettings:
    interval_seconds: int
    horizon_intervals: int
    model_tick_seconds: int
    yellow_seconds: float
    vehicle_storage_meters: float
    stopped_speed_threshold: float
    headway_seconds: Mapping[str, float]
    startup_seconds: Mapping[str, float]
    type_ids: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.interval_seconds <= 0 or self.horizon_intervals <= 0:
            raise ValueError("positive decision interval and horizon required")
        if self.model_tick_seconds <= 0 or self.interval_seconds % self.model_tick_seconds:
            raise ValueError("model ticks must divide a decision interval")
        if not 0 <= self.yellow_seconds < self.interval_seconds:
            raise ValueError("yellow must fit inside a decision interval")
        if self.vehicle_storage_meters <= 0 or self.stopped_speed_threshold <= 0:
            raise ValueError("positive physical scales required")
        for table in (self.headway_seconds, self.startup_seconds):
            if set(table) != {"calm", "neutral", "aggressive"}:
                raise ValueError("all three service profiles required")
            if any(not isfinite(float(v)) or float(v) <= 0 for v in table.values()):
                raise ValueError("finite positive service times required")

    @property
    def ticks(self) -> int:
        return self.interval_seconds * self.horizon_intervals // self.model_tick_seconds


@dataclass(frozen=True)
class NetworkTopology:
    lane_ids: tuple[str, ...]
    node_ids: tuple[str, ...]
    action_counts: tuple[int, ...]
    owner: np.ndarray
    source: np.ndarray
    destination: np.ndarray
    movement_node: np.ndarray
    allowed: np.ndarray
    capacity: np.ndarray
    travel_ticks: np.ndarray
    queue_weights: np.ndarray
    incoming_mask: np.ndarray
    outgoing_mask: np.ndarray

    def validate(self) -> None:
        lanes, nodes, movements = len(self.lane_ids), len(self.node_ids), len(self.source)
        if lanes == 0 or nodes == 0 or movements == 0:
            raise ValueError("nonempty network required")
        if len(set(self.lane_ids)) != lanes or len(set(self.node_ids)) != nodes:
            raise ValueError("duplicate lane or intersection")
        if self.allowed.shape != (nodes, max(self.action_counts), movements):
            raise ValueError("phase/movement action shape mismatch")
        if self.queue_weights.shape != (nodes, lanes):
            raise ValueError("reward queue weight shape mismatch")
        if self.incoming_mask.shape != (nodes, lanes) or self.outgoing_mask.shape != (nodes, lanes):
            raise ValueError("reward count mask shape mismatch")
        for values in (self.source, self.destination):
            if values.shape != (movements,) or np.any(values < 0) or np.any(values >= lanes):
                raise ValueError("invalid movement lane indices")
        if self.owner.shape != (lanes,) or self.capacity.shape != (lanes,):
            raise ValueError("lane shape mismatch")
        if not np.all(np.isfinite(self.capacity)) or np.any(self.capacity <= 0):
            raise ValueError("finite positive receiving capacity required")
        if self.travel_ticks.shape != (lanes,) or np.any(self.travel_ticks < 1):
            raise ValueError("positive transfer travel ticks required")
        if np.any(self.owner >= nodes) or np.any(self.owner < -1):
            raise ValueError("invalid lane owner")
        if np.any(self.movement_node < 0) or np.any(self.movement_node >= nodes):
            raise ValueError("invalid movement intersection")
        if np.any(self.owner[self.source] != self.movement_node):
            raise ValueError("movement belongs to another intersection")
        for node, count in enumerate(self.action_counts):
            if count <= 0 or not all(np.any(self.allowed[node, p]) for p in range(count)):
                raise ValueError("every phase must serve an existing movement")


@dataclass(frozen=True)
class NetworkSnapshot:
    queue: np.ndarray
    occupancy: np.ndarray
    arrivals: np.ndarray
    turn_share: np.ndarray
    headway: np.ndarray
    startup: np.ndarray
    current_actions: np.ndarray
    green_age: np.ndarray
    diagnostics: Mapping[str, Any]
    reward_queue: np.ndarray | None = None
    reward_occupancy: np.ndarray | None = None


@dataclass(frozen=True)
class Rollout:
    cost: float
    queue: np.ndarray
    occupancy: np.ndarray
    exited: float
    conservation_error: float
    capacity_excess: float


def reward_cost(topology: NetworkTopology, queue: np.ndarray, occupancy: np.ndarray) -> float:
    """Exactly scheme_a's unshaped queue/count-pressure algebra on a model state."""
    mean_queue = topology.queue_weights @ queue
    pressure = (topology.incoming_mask - topology.outgoing_mask) @ occupancy
    denominator = np.maximum(1.0, (topology.incoming_mask + topology.outgoing_mask).sum(axis=1))
    return float(np.minimum(200.0, mean_queue + np.abs(pressure) / denominator).sum())


def projected_reward_cost(topology: NetworkTopology, state: NetworkSnapshot,
                          queue: np.ndarray, occupancy: np.ndarray) -> float:
    """Hold the observed detector/history offset fixed within this short horizon."""
    if state.reward_queue is None or state.reward_occupancy is None:
        return reward_cost(topology, queue, occupancy)
    detected_n = np.maximum(0.0, occupancy + state.reward_occupancy - state.occupancy)
    historical_q = np.minimum(detected_n,
        np.maximum(0.0, queue + state.reward_queue - state.queue))
    return reward_cost(topology, historical_q, detected_n)


class NetworkPlanner:
    def __init__(self, topology: NetworkTopology, settings: PlannerSettings) -> None:
        topology.validate()
        self.topology = topology
        self.settings = settings

    def validate_snapshot(self, state: NetworkSnapshot) -> None:
        lanes, nodes = len(self.topology.lane_ids), len(self.topology.node_ids)
        for array in (state.queue, state.occupancy, state.headway, state.startup):
            if array.shape != (lanes,) or not np.all(np.isfinite(array)):
                raise ValueError("invalid finite snapshot lane vector")
        if np.any(state.queue < 0) or np.any(state.queue > state.occupancy + 1e-8):
            raise ValueError("queue must be bounded by occupancy")
        if np.any(state.headway <= 0) or np.any(state.startup < 0):
            raise ValueError("invalid service time")
        if state.arrivals.shape != (self.settings.ticks + 1, lanes):
            raise ValueError("arrival horizon/shape mismatch")
        if not np.all(np.isfinite(state.arrivals)) or np.any(state.arrivals < 0):
            raise ValueError("invalid arrival mass")
        if np.any(state.arrivals.sum(axis=0) > state.occupancy - state.queue + 1e-8):
            raise ValueError("initial arrivals are existing moving vehicles, not added demand")
        if state.turn_share.shape != self.topology.source.shape or np.any(state.turn_share < 0):
            raise ValueError("invalid movement shares")
        shares = np.bincount(self.topology.source, weights=state.turn_share, minlength=lanes)
        if np.any(shares > 1 + 1e-8) or not np.all(np.isfinite(state.turn_share)):
            raise ValueError("a lane cannot discharge more than one lane service budget")
        if state.current_actions.shape != (nodes,) or state.green_age.shape != (nodes,):
            raise ValueError("intersection state shape mismatch")
        if (state.reward_queue is None) != (state.reward_occupancy is None):
            raise ValueError("both reward observation vectors must be supplied together")
        if state.reward_queue is not None:
            for vector in (state.reward_queue, state.reward_occupancy):
                if vector.shape != (lanes,) or not np.all(np.isfinite(vector)) or np.any(vector < 0):
                    raise ValueError("invalid reward observation vector")
            if np.any(state.reward_queue > state.reward_occupancy):
                raise ValueError("reward waiting count exceeds detected vehicle count")
        self.validate_actions(state.current_actions)

    def validate_actions(self, actions: Sequence[int]) -> None:
        if len(actions) != len(self.topology.node_ids):
            raise ValueError("all intersections must receive one phase action")
        for value, count in zip(actions, self.topology.action_counts):
            if int(value) != value or not 0 <= int(value) < count:
                raise ValueError("action is not an existing phase index")

    def pressure_actions(self, state: NetworkSnapshot) -> np.ndarray:
        t = self.topology
        movement_pressure = (state.occupancy[t.source] - state.occupancy[t.destination]) * state.turn_share
        result = state.current_actions.copy()
        for node, count in enumerate(t.action_counts):
            scores = t.allowed[node, :count] @ movement_pressure
            maximum = float(scores.max())
            if scores[int(result[node])] < maximum - 1e-9:
                result[node] = int(np.argmax(scores))
        return result

    def rollout(self, state: NetworkSnapshot, plan: np.ndarray) -> Rollout:
        s, t = self.settings, self.topology
        if plan.shape != (s.horizon_intervals, len(t.node_ids)):
            raise ValueError("joint plan horizon/phase shape mismatch")
        for actions in plan:
            self.validate_actions(actions)
        q, n, arrivals = state.queue.copy(), state.occupancy.copy(), state.arrivals.copy()
        initial_mass = float(n.sum())
        initial_excess = np.maximum(0.0, n - t.capacity)
        previous = state.current_actions.copy()
        ages = state.green_age.copy()
        nodes = np.arange(len(t.node_ids))
        cost, exited, worst_excess = 0.0, 0.0, 0.0
        dt = s.model_tick_seconds
        ticks_per_interval = s.interval_seconds // dt
        for tick in range(s.ticks):
            slot, local_tick = divmod(tick, ticks_per_interval)
            actions = plan[slot]
            if local_tick == 0:
                changed = actions != previous
                ages = np.where(changed, -s.yellow_seconds, ages)
                previous = actions.copy()
            q += arrivals[tick]
            # Boundary lanes leave the model; no future route or external demand is read.
            exits = np.where(t.owner < 0, np.minimum(n, n * dt / (t.travel_ticks * dt)), 0.0)
            n -= exits
            q = np.minimum(q, n)
            exited += float(exits.sum())
            permitted = t.allowed[nodes, actions].sum(axis=0)
            lane_age = ages[np.maximum(0, t.owner)]
            service_time = np.clip(lane_age + dt - state.startup, 0.0, dt)
            potential = np.minimum(q, service_time / state.headway)
            proposed = potential[t.source] * state.turn_share * permitted
            desired_in = np.bincount(t.destination, weights=proposed, minlength=len(n))
            available = np.maximum(0.0, t.capacity - n)
            factor = np.ones_like(n)
            busy = desired_in > 0
            factor[busy] = np.minimum(1.0, available[busy] / desired_in[busy])
            flows = proposed * factor[t.destination]
            outgoing = np.bincount(t.source, weights=flows, minlength=len(n))
            incoming = np.bincount(t.destination, weights=flows, minlength=len(n))
            q -= outgoing
            n += incoming - outgoing
            targets = tick + 1 + t.travel_ticks[t.destination]
            valid = (targets <= s.ticks) & (t.owner[t.destination] >= 0)
            np.add.at(arrivals, (targets[valid], t.destination[valid]), flows[valid])
            ages += dt
            worst_excess = max(worst_excess, float(np.maximum(0.0, n - t.capacity - initial_excess).max()))
            if local_tick + 1 == ticks_per_interval:
                cost += projected_reward_cost(t, state, q, n)
        return Rollout(cost, q, n, exited, abs(float(n.sum()) + exited - initial_mass), worst_excess)

    def plan(self, state: NetworkSnapshot) -> tuple[np.ndarray, Mapping[str, Any]]:
        self.validate_snapshot(state)
        initial = self.pressure_actions(state)
        plan = np.tile(initial, (self.settings.horizon_intervals, 1))
        best = self.rollout(state, plan)
        initial_cost, evaluations, accepted = best.cost, 1, 0
        # One registered sweep, not an unbounded optimizer or a coefficient search.
        for slot in range(self.settings.horizon_intervals):
            for node, count in enumerate(self.topology.action_counts):
                incumbent = int(plan[slot, node])
                choice, local_best = incumbent, best
                for action in range(count):
                    if action == incumbent:
                        continue
                    plan[slot, node] = action
                    outcome = self.rollout(state, plan)
                    evaluations += 1
                    if outcome.cost < local_best.cost - 1e-9:
                        choice, local_best = action, outcome
                plan[slot, node] = choice
                if choice != incumbent:
                    accepted += 1
                best = local_best
        return plan[0].copy(), {
            "initial_cost": initial_cost, "planned_cost": best.cost,
            "evaluations": evaluations, "accepted_coordinate_changes": accepted,
            "model_conservation_error": best.conservation_error,
            "model_new_capacity_excess": best.capacity_excess,
            "planned_actions": plan.tolist(), "global_optimality_claim": False,
        }


class LiveNetworkModel:
    """Read-only current SUMO sensing, never a route/vType setter."""

    def __init__(self, world: Any, settings: PlannerSettings) -> None:
        self.world, self.settings = world, settings
        intersections = tuple(world.intersections)
        node_ids = tuple(str(inter.id) for inter in intersections)
        phases = [build_phase_topology(inter) for inter in intersections]
        lanes = tuple(sorted({lane for inter in intersections for lane in inter.lanes}))
        self.lane_index = {lane: index for index, lane in enumerate(lanes)}
        moves = sorted({(node, a, b) for node, entries in enumerate(phases) for phase in entries for a, b in phase.links})
        self.movements = tuple(moves)
        index = {move: m for m, move in enumerate(moves)}
        allowed = np.zeros((len(node_ids), max(map(len, phases)), len(moves)))
        owner = np.full(len(lanes), -1, dtype=int)
        qw = np.zeros((len(node_ids), len(lanes)))
        im, om = np.zeros_like(qw), np.zeros_like(qw)
        for node, inter in enumerate(intersections):
            for road in inter.in_roads:
                group = inter.road_lane_mapping[road]
                for lane in group:
                    j = self.lane_index[lane]
                    if owner[j] >= 0 and owner[j] != node:
                        raise ValueError("incoming lane has multiple owners")
                    owner[j], im[node, j] = node, 1
                    qw[node, j] = 1 / (len(inter.in_roads) * len(group))
            for road in inter.out_roads:
                for lane in inter.road_lane_mapping[road]:
                    om[node, self.lane_index[lane]] = 1
            for phase in phases[node]:
                for a, b in phase.links:
                    allowed[node, phase.action_index, index[node, a, b]] = 1
        eng = world.eng
        self.length = np.array([eng.lane.getLength(lane) for lane in lanes], dtype=float)
        speed = np.array([eng.lane.getMaxSpeed(lane) for lane in lanes], dtype=float)
        self.topology = NetworkTopology(
            lanes, node_ids, tuple(map(len, phases)), owner,
            np.array([self.lane_index[a] for _, a, _ in moves], dtype=int),
            np.array([self.lane_index[b] for _, _, b in moves], dtype=int),
            np.array([node for node, _, _ in moves], dtype=int), allowed,
            np.maximum(1, np.floor(self.length / settings.vehicle_storage_meters)),
            np.maximum(1, np.ceil(self.length / np.maximum(0.1, speed) / settings.model_tick_seconds)).astype(int),
            qw, im, om,
        )
        self.topology.validate()
        self.controlled_links: dict[tuple[str, int, str], int] = {}
        for inter in intersections:
            for link_id, links in enumerate(eng.trafficlight.getControlledLinks(inter.id)):
                for link in links:
                    key = (node_ids.index(str(inter.id)), str(link[0]), str(link[1]))
                    if key in index:
                        self.controlled_links[str(inter.id), link_id, str(link[0])] = index[key]

    def snapshot(self, behavior: bool) -> NetworkSnapshot:
        s, t, eng = self.settings, self.topology, self.world.eng
        q, n = np.zeros(len(t.lane_ids)), np.zeros(len(t.lane_ids))
        arrivals = np.zeros((s.ticks + 1, len(t.lane_ids)))
        headway = np.full(len(n), s.headway_seconds["neutral"], dtype=float)
        startup = np.full(len(n), s.startup_seconds["neutral"], dtype=float)
        turn_counts = np.zeros(len(t.source))
        unknown, styles, observed = 0, {k: 0 for k in s.headway_seconds}, 0
        for lane, j in self.lane_index.items():
            vehicles = tuple(eng.lane.getLastStepVehicleIDs(lane))
            n[j] = len(vehicles)
            stopped_styles: list[str] = []
            for vehicle in vehicles:
                velocity = float(eng.vehicle.getSpeed(vehicle))
                if velocity < s.stopped_speed_threshold:
                    q[j] += 1
                    if behavior:
                        style = s.type_ids.get(str(eng.vehicle.getTypeID(vehicle)), "neutral")
                        unknown += int(str(eng.vehicle.getTypeID(vehicle)) not in s.type_ids)
                        styles[style] += 1
                        stopped_styles.append(style)
                elif t.owner[j] >= 0:
                    distance = max(0.0, self.length[j] - float(eng.vehicle.getLanePosition(vehicle)))
                    eta = max(1, ceil(distance / max(velocity, 0.1) / s.model_tick_seconds))
                    if eta <= s.ticks:
                        arrivals[eta, j] += 1
                if t.owner[j] >= 0:
                    for tls_id, link_id, _, _ in eng.vehicle.getNextTLS(vehicle):
                        key = (str(tls_id), int(link_id), lane)
                        if key in self.controlled_links:
                            turn_counts[self.controlled_links[key]] += 1
                            observed += 1
                        break
            if stopped_styles:
                headway[j] = float(np.mean([s.headway_seconds[k] for k in stopped_styles]))
                startup[j] = float(np.mean([s.startup_seconds[k] for k in stopped_styles]))
        shares = np.zeros(len(t.source))
        fallback_lanes = 0
        for source in np.unique(t.source):
            mask = t.source == source
            total = float(turn_counts[mask].sum())
            if total:
                shares[mask] = turn_counts[mask] / total
            else:
                shares[mask] = 1 / int(mask.sum())
                fallback_lanes += 1
        actions = np.array([inter.get_current_phase() for inter in self.world.intersections], dtype=int)
        ages = np.array([inter.current_phase_time for inter in self.world.intersections], dtype=float)
        reward_counts = self.world.get_info("lane_count")
        reward_waiting = self.world.get_info("lane_waiting_count")
        reward_n = np.array([reward_counts[lane] for lane in t.lane_ids], dtype=float)
        reward_q = np.array([reward_waiting[lane] for lane in t.lane_ids], dtype=float)
        return NetworkSnapshot(q, n, arrivals, shares, headway, startup, actions, ages, {
            "perfect_synthetic_style_access": behavior,
            "style_counts_stopped": styles, "unknown_stopped_types": unknown,
            "movement_observations": observed, "uniform_split_fallback_lanes": fallback_lanes,
            "visible_moving_arrivals": float(arrivals.sum()),
            "initial_capacity_excess": float(np.maximum(0, n - t.capacity).max()),
            "future_departure_or_trajectory_access": False,
            "reward_observation_adapter": "fixed_current_detector_history_offset",
            "reward_waiting_minus_stopped_count": float(reward_q.sum() - q.sum()),
            "reward_detected_minus_physical_count": float(reward_n.sum() - n.sum()),
        }, reward_q, reward_n)
