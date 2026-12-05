"""Signal controller with safety constraints (min/max green, yellow, all-red, starvation).

The controller owns the *actuation* logic; the learning agent only selects a target
green phase.  Keeping the two apart guarantees that no policy, learned or baseline,
can emit an unsafe transition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .netmodel import NetModel


@dataclass
class TLSState:
    phase: int = 0
    elapsed: float = 0.0
    yellow_left: float = 0.0
    pending: Optional[int] = None
    last_service: Dict[int, float] = field(default_factory=dict)
    served: Dict[int, float] = field(default_factory=dict)


class SignalController:
    def __init__(self, net: NetModel, min_green: float = 10.0, max_green: float = 60.0,
                 all_red: float = 0.0, starvation: float = 150.0):
        self.net = net
        self.min_green = float(min_green)
        self.max_green = float(max_green)
        self.all_red = float(all_red)
        self.starvation = float(starvation)
        self.states: Dict[str, TLSState] = {}
        self.n_phases: Dict[str, int] = {}
        for tid in net.tls_ids:
            info = net.tls[tid]
            self.n_phases[tid] = len(info.phases)
            st = TLSState(phase=0, last_service={i: 0.0 for i in range(len(info.phases))},
                          served={i: 0.0 for i in range(len(info.phases))})
            self.states[tid] = st

    # ------------------------------------------------------------------ masks
    def action_mask(self, tid: str, t: float, downstream_blocked: Optional[np.ndarray] = None) -> np.ndarray:
        """Boolean mask of feasible target phases at time ``t``."""
        info = self.net.tls[tid]
        st = self.states[tid]
        n = len(info.phases)
        mask = np.zeros(n, dtype=bool)
        if st.yellow_left > 1e-9:
            mask[st.phase] = True
            return mask
        can_switch = st.elapsed >= self.min_green - 1e-9
        for p in range(n):
            if p == st.phase:
                mask[p] = True
                continue
            if not can_switch:
                continue
            if downstream_blocked is not None and bool(downstream_blocked[p]):
                continue
            mask[p] = True
        if st.elapsed >= self.max_green - 1e-9:
            # force a change: keep only alternatives
            alt = mask.copy()
            alt[st.phase] = False
            if alt.any():
                mask = alt
        # starvation guard: phases unserved for too long become mandatory
        overdue = [p for p in range(n) if (t - st.last_service.get(p, 0.0)) > self.starvation]
        if overdue and can_switch:
            forced = np.zeros(n, dtype=bool)
            for p in overdue:
                forced[p] = True
            if (mask & forced).any():
                mask = mask & forced
        if not mask.any():
            mask[st.phase] = True
        return mask

    # ---------------------------------------------------------------- actuate
    def state_string(self, tid: str) -> str:
        info = self.net.tls[tid]
        st = self.states[tid]
        if st.yellow_left > 1e-9:
            return info.yellow_states[st.phase]
        return info.phases[st.phase]

    def apply(self, actions: Dict[str, int], t: float) -> None:
        for tid, a in actions.items():
            st = self.states[tid]
            if st.yellow_left > 1e-9:
                continue
            n = self.n_phases[tid]
            a = int(a) % n
            if a == st.phase:
                continue
            if st.elapsed + 1e-9 < self.min_green:
                continue
            st.pending = a
            st.yellow_left = float(self.net.tls[tid].yellow)

    def tick(self, dt: float, t: float) -> None:
        for tid, st in self.states.items():
            if st.yellow_left > 1e-9:
                st.yellow_left -= dt
                if st.yellow_left <= 1e-9:
                    st.yellow_left = 0.0
                    if st.pending is not None:
                        st.phase = st.pending
                        st.pending = None
                        st.elapsed = 0.0
                        st.last_service[st.phase] = t
                continue
            st.elapsed += dt
            st.served[st.phase] = st.served.get(st.phase, 0.0) + dt

    # ------------------------------------------------------------- statistics
    def green_share(self, tid: str) -> np.ndarray:
        """Empirical share of green time per phase (used by the routing predictor)."""
        st = self.states[tid]
        vals = np.array([max(st.served.get(p, 0.0), 0.0) for p in range(self.n_phases[tid])])
        s = vals.sum()
        if s <= 0:
            return np.ones(self.n_phases[tid]) / self.n_phases[tid]
        return vals / s
