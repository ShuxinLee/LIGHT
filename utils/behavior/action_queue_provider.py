"""Causal phase traffic/type observations for the H18 queue dynamics model."""

from __future__ import annotations

from collections import Counter
from hashlib import blake2b
from typing import Any, Mapping

import numpy as np

from utils.behavior.phase_vtype_provider import DEFAULT_TYPE_MAP, LABELS
from utils.traffic.phase_pressure import build_phase_topology


class ActionQueueProvider:
    feature_dim = 11

    def __init__(
        self, world: Any, intersection: Any, *, mode: str,
        count_scale: float = 20.0, mask_seed: int = 351,
        type_map: Mapping[str, str] | None = None,
    ) -> None:
        if mode not in {"count", "behavior", "shuffled"}:
            raise ValueError("H18 requires count, behavior, or shuffled mode")
        if not np.isfinite(count_scale) or count_scale <= 0:
            raise ValueError("H18 count scale must be finite and positive")
        self.world, self.intersection = world, intersection
        self.mode, self.count_scale, self.mask_seed = mode, count_scale, mask_seed
        self.type_map = dict(DEFAULT_TYPE_MAP if type_map is None else type_map)
        if set(self.type_map.values()) - set(LABELS):
            raise ValueError("unsupported behavior label")
        self.topology = build_phase_topology(intersection)
        self.incoming = tuple(sorted({lane for p in self.topology for lane in p.incoming_lanes}))
        self.lanes = tuple(sorted(set(self.incoming) | {
            lane for p in self.topology for lane in p.outgoing_lanes
        }))
        self.last_diagnostics: dict[str, Any] = {}

    def time(self) -> float:
        value = float(self.world.eng.simulation.getTime())
        if not np.isfinite(value):
            raise ValueError("invalid simulation timestamp")
        return value

    def queue_target(self) -> float:
        queue = np.asarray([
            self.world.eng.lane.getLastStepHaltingNumber(lane) for lane in self.incoming
        ], dtype=np.float64)
        if not np.all(np.isfinite(queue)) or np.any(queue < 0):
            raise ValueError("invalid next-step queue target")
        return float(queue.sum() / self.count_scale)

    def observe(self, current_action: int) -> np.ndarray:
        if current_action not in range(len(self.topology)):
            raise ValueError("current action is not an existing phase")
        eng = self.world.eng
        timestamp = self.time()
        counts = {lane: float(eng.lane.getLastStepVehicleNumber(lane)) for lane in self.lanes}
        queues = {lane: float(eng.lane.getLastStepHaltingNumber(lane)) for lane in self.lanes}
        values = np.asarray(list(counts.values()) + list(queues.values()))
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("invalid current traffic counts")
        if any(queues[lane] > counts[lane] for lane in self.lanes):
            raise ValueError("halting vehicles exceed lane count")

        lane_ids: dict[str, tuple[str, ...]] = {}
        labels: dict[str, str] = {}
        changed = 0
        if self.mode != "count":
            lane_ids = {
                lane: tuple(sorted(set(map(str, eng.lane.getLastStepVehicleIDs(lane)))))
                for lane in self.incoming
            }
            if any(len(lane_ids[lane]) != counts[lane] for lane in self.incoming):
                raise ValueError("vehicle IDs and lane counts do not reconcile")
            vehicle_ids = sorted({v for ids in lane_ids.values() for v in ids})
            if len(vehicle_ids) != sum(len(ids) for ids in lane_ids.values()):
                raise ValueError("one vehicle appears on multiple incoming lanes")
            for vehicle in vehicle_ids:
                type_id = str(eng.vehicle.getTypeID(vehicle))
                if type_id not in self.type_map:
                    raise ValueError(f"unknown H18 vType: {type_id}")
                labels[vehicle] = self.type_map[type_id]
            if self.mode == "shuffled" and vehicle_ids:
                key = f"{self.mask_seed}:{self.intersection.id}:{timestamp:.6f}".encode("utf-8")
                seed = int.from_bytes(blake2b(key, digest_size=4).digest(), "little")
                original = [labels[v] for v in vehicle_ids]
                permuted = np.random.RandomState(seed).permutation(original).tolist()
                changed = sum(a != b for a, b in zip(original, permuted))
                labels = dict(zip(vehicle_ids, permuted))

        total_count = sum(counts[lane] for lane in self.incoming)
        total_queue = sum(queues[lane] for lane in self.incoming)
        rows = []
        for p in self.topology:
            traffic = [
                total_count, total_queue,
                sum(counts[lane] for lane in p.incoming_lanes),
                sum(queues[lane] for lane in p.incoming_lanes),
                sum(counts[lane] for lane in p.outgoing_lanes),
                sum(queues[lane] for lane in p.outgoing_lanes),
            ]
            behavior = [0.0] * 4
            if self.mode != "count":
                ids = sorted({v for lane in p.incoming_lanes for v in lane_ids[lane]})
                composition = Counter(labels[v] for v in ids)
                if ids:
                    behavior = [composition[label] / len(ids) for label in LABELS] + [1.0]
            rows.append([x / self.count_scale for x in traffic] + [float(p.action_index == current_action)] + behavior)
        self.last_diagnostics = {
            "mode": self.mode, "timestamp": timestamp, "intersection": str(self.intersection.id),
            "type_reads": len(labels), "changed_labels": changed,
            "label_counts": dict(Counter(labels.values())),
            "total_count": total_count, "total_queue": total_queue,
            "read_only": True, "current_step_only": True,
        }
        return np.asarray(rows, dtype=np.float32)
