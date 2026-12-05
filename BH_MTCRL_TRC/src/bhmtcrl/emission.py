"""Microscopic carbon accounting on top of the SUMO HBEFA4 emission model.

All vehicles share the same ``emissionClass`` (HBEFA4/PC_G_EU4, petrol Euro-4 passenger
car), so differences between scenarios originate from speed/acceleration trajectories
and from traffic conditions, not from powertrain heterogeneity.

Units returned by SUMO are milligrams per second (CO2) and millilitres per second
(fuel) for the last simulated step.  Integration over a sampling interval is
``value * interval`` (left-endpoint rule), which is validated against a 1-s
``--emission-output`` reference in ``scripts/validate_emission.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .behavior import CLASSES

MG_TO_KG = 1e-6
ML_TO_L = 1e-3


@dataclass
class EmissionRecord:
    interval: List[int] = field(default_factory=list)
    co2_kg: List[float] = field(default_factory=list)
    fuel_l: List[float] = field(default_factory=list)
    vkt: List[float] = field(default_factory=list)
    vht: List[float] = field(default_factory=list)
    stopped_veh_s: List[float] = field(default_factory=list)
    hard_accel_events: List[float] = field(default_factory=list)
    hard_decel_events: List[float] = field(default_factory=list)
    by_class_co2: Dict[str, List[float]] = field(
        default_factory=lambda: {c: [] for c in CLASSES})
    by_class_vkt: Dict[str, List[float]] = field(
        default_factory=lambda: {c: [] for c in CLASSES})
    by_class_speed: Dict[str, List[float]] = field(
        default_factory=lambda: {c: [] for c in CLASSES})

    def to_dict(self) -> Dict[str, object]:
        out = {
            "interval": self.interval,
            "co2_kg": self.co2_kg,
            "fuel_l": self.fuel_l,
            "vkt": self.vkt,
            "vht": self.vht,
            "stopped_veh_s": self.stopped_veh_s,
            "hard_accel_events": self.hard_accel_events,
            "hard_decel_events": self.hard_decel_events,
            "total_co2_kg": float(np.sum(self.co2_kg)),
            "total_fuel_l": float(np.sum(self.fuel_l)),
            "total_vkt_km": float(np.sum(self.vkt)),
            "total_vht_h": float(np.sum(self.vht)),
        }
        for c in CLASSES:
            out[f"co2_kg_{c}"] = self.by_class_co2[c]
            out[f"vkt_km_{c}"] = self.by_class_vkt[c]
            out[f"mean_speed_{c}"] = self.by_class_speed[c]
        return out


class EmissionAccountant:
    """Accumulates per-interval CO2/fuel/VKT, globally and per vehicle class."""

    def __init__(self, interval: float = 5.0, hard_accel: float = 2.5,
                 hard_decel: float = -3.0, stop_speed: float = 0.1):
        self.interval = float(interval)
        self.hard_accel = float(hard_accel)
        self.hard_decel = float(hard_decel)
        self.stop_speed = float(stop_speed)
        self.record = EmissionRecord()
        self.cls_of: Dict[str, str] = {}

    # ------------------------------------------------------------------ setup
    def register(self, veh_id: str, cls: str) -> None:
        self.cls_of[veh_id] = cls

    def register_many(self, mapping: Dict[str, str]) -> None:
        self.cls_of.update(mapping)

    # ----------------------------------------------------------------- sample
    def sample(self, t: int, results: Dict[str, Dict[int, float]],
               const_co2: int, const_fuel: int, const_speed: int,
               const_accel: int) -> Dict[str, float]:
        """Integrate one sampling interval from traci subscription results."""
        dt = self.interval
        co2 = 0.0
        fuel = 0.0
        vkt = 0.0
        vht = 0.0
        stopped = 0.0
        n_acc = 0.0
        n_dec = 0.0
        per_cls_co2 = {c: 0.0 for c in CLASSES}
        per_cls_vkt = {c: 0.0 for c in CLASSES}
        per_cls_vsum = {c: 0.0 for c in CLASSES}
        per_cls_n = {c: 0 for c in CLASSES}

        for vid, vals in results.items():
            v = max(float(vals.get(const_speed, 0.0)), 0.0)
            a = float(vals.get(const_accel, 0.0))
            # SUMO returns -2^30 as an "invalid" sentinel before the emission device
            # has produced a value for a freshly inserted vehicle.
            c_raw = float(vals.get(const_co2, 0.0))
            f_raw = float(vals.get(const_fuel, 0.0))
            c = (c_raw if c_raw > 0 else 0.0) * MG_TO_KG * dt
            f = (f_raw if f_raw > 0 else 0.0) * ML_TO_L * dt
            d = max(v, 0.0) * dt / 1000.0
            co2 += c
            fuel += f
            vkt += d
            vht += dt / 3600.0
            if v < self.stop_speed:
                stopped += dt
            if a > self.hard_accel:
                n_acc += 1
            if a < self.hard_decel:
                n_dec += 1
            cls = self.cls_of.get(vid)
            if cls in per_cls_co2:
                per_cls_co2[cls] += c
                per_cls_vkt[cls] += d
                per_cls_vsum[cls] += v
                per_cls_n[cls] += 1

        self.record.interval.append(int(t))
        self.record.co2_kg.append(co2)
        self.record.fuel_l.append(fuel)
        self.record.vkt.append(vkt)
        self.record.vht.append(vht)
        self.record.stopped_veh_s.append(stopped)
        self.record.hard_accel_events.append(n_acc)
        self.record.hard_decel_events.append(n_dec)
        for cls in CLASSES:
            self.record.by_class_co2[cls].append(per_cls_co2[cls])
            self.record.by_class_vkt[cls].append(per_cls_vkt[cls])
            self.record.by_class_speed[cls].append(
                per_cls_vsum[cls] / per_cls_n[cls] if per_cls_n[cls] else float("nan"))
        return {"co2_kg": co2, "fuel_l": fuel, "vkt_km": vkt, "vht_h": vht,
                "stopped_veh_s": stopped, "hard_accel": n_acc, "hard_decel": n_dec}
