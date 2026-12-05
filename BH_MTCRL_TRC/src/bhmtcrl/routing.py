"""Group-based route guidance for controllable automated vehicles.

Design
------
* Vehicles are grouped by ``(current edge, destination edge)``.  All vehicles of a
  group share the same feasible candidate set, so the policy outputs one allocation
  vector per group and the vehicles are assigned by multinomial sampling.
* The policy's action is the vector of path probabilities; the executed assignment
  is a draw from ``Multinomial(n_g, p_g)``, whose log-likelihood is exact and
  differentiable in the logits (softmax parameterisation of the simplex).
* Candidate generation is cached per OD pair using free-flow travel time; the
  *allocation* rather than the candidate set responds to congestion, which keeps
  candidate generation O(#OD pairs) instead of O(#vehicles) per epoch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .netmodel import NetModel

#: emission factor curve EF(v) in g CO2 / km, fitted offline from SUMO HBEFA4
#: (see scripts/build_emission_curve.py).  Piecewise-linear interpolation.
EF_SPEED = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0])
EF_VALUE = np.array([0.0, 640.0, 470.0, 380.0, 330.0, 300.0, 282.0, 272.0, 268.0, 270.0,
                     276.0, 286.0, 305.0])


def emission_factor_g_per_km(speed_mps: float) -> float:
    v = float(np.clip(speed_mps, 0.0, 25.0))
    return float(np.interp(v, EF_SPEED, EF_VALUE))


@dataclass
class Candidate:
    edges: List[str]
    length_m: float
    free_flow_s: float
    tt_pred_s: float = 0.0
    co2_pred_g: float = 0.0
    valid: bool = True


@dataclass
class Group:
    origin: str
    dest: str
    vehicles: List[str]
    candidates: List[Candidate]
    features: np.ndarray = field(default_factory=lambda: np.zeros(0))
    prev_alloc: np.ndarray = field(default_factory=lambda: np.zeros(0))


class RouteGuide:
    def __init__(self, net: NetModel, k_candidates: int = 4, max_detour: float = 1.8,
                 min_replan_gap: float = 120.0, max_path_edges: int = 40):
        self.net = net
        self.k = int(k_candidates)
        self.max_detour = float(max_detour)
        self.min_gap = float(min_replan_gap)
        self.max_path_edges = int(max_path_edges)
        self._cand_cache: Dict[Tuple[str, str], List[List[str]]] = {}
        self._ff_weight = {e: net.free_flow_time(e) for e in net.edges}

    # -------------------------------------------------------------- candidates
    def candidates(self, origin: str, dest: str) -> List[List[str]]:
        key = (origin, dest)
        if key in self._cand_cache:
            return self._cand_cache[key]
        if origin == dest:
            self._cand_cache[key] = [[dest]]
            return self._cand_cache[key]
        paths = self.net.k_shortest_paths(origin, dest, self._ff_weight, k=self.k,
                                          max_detour=self.max_detour)
        paths = [p for p in paths if len(p) <= self.max_path_edges]
        self._cand_cache[key] = paths
        return paths

    def clear_cache(self) -> None:
        self._cand_cache.clear()

    # ------------------------------------------------------------- evaluation
    def evaluate(self, path: Sequence[str], edge_speed: Dict[str, float],
                 edge_queue: Dict[str, float], green_share: Dict[str, np.ndarray],
                 phase_of_movement: Dict[Tuple[str, str], Tuple[str, int]]) -> Candidate:
        length = sum(self.net.length[e] for e in path)
        ff = sum(self.net.free_flow_time(e) for e in path)
        tt = 0.0
        co2 = 0.0
        for i, e in enumerate(path):
            v = edge_speed.get(e, self.net.speed[e])
            q = edge_queue.get(e, 0.0)
            # BPR-like congestion term calibrated to the observed queue
            v_eff = max(2.0, v) * (1.0 / (1.0 + 0.35 * (q / max(self.net.lanes[e] * 8.0, 1.0)) ** 2))
            tt += self.net.length[e] / v_eff
            # downstream signal delay (Webster uniform delay)
            if i + 1 < len(path):
                nxt = path[i + 1]
                key = (e, nxt)
                mv = phase_of_movement.get(key)
                if mv is not None:
                    tid, ph = mv
                    gs = green_share.get(tid)
                    g = float(gs[ph]) if gs is not None and ph < len(gs) else 0.3
                    cyc = self.net.tls[tid].cycle
                    g = min(max(g, 0.05), 0.95)
                    tt += 0.5 * cyc * (1 - g) ** 2
            co2 += self.net.length[e] * emission_factor_g_per_km(v_eff) / 1000.0
        return Candidate(list(path), length, ff, tt, co2, True)

    def movement_index(self) -> Dict[Tuple[str, str], Tuple[str, int]]:
        idx: Dict[Tuple[str, str], Tuple[str, int]] = {}
        for tid in self.net.tls_ids:
            for ph, movs in enumerate(self.net.tls[tid].phase_movements):
                for mv in movs:
                    idx.setdefault(mv, (tid, ph))
        return idx

    # ------------------------------------------------------------------ apply
    def apply(self, conn, assignments: Dict[str, List[str]], t: float,
              state: Optional[Dict[str, float]] = None) -> Tuple[int, int]:
        """Set routes; returns (n_applied, n_failed)."""
        ok = 0
        fail = 0
        for vid, route in assignments.items():
            if len(route) < 2:
                continue
            try:
                conn.vehicle.setRoute(vid, route)
                if state is not None:
                    state[vid] = route[-1]
                ok += 1
            except Exception:
                fail += 1
        return ok, fail
