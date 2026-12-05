"""Mixed-autonomy SUMO environment with joint signal / route control.

Control layers
--------------
* every 1 s  : simulation step, signal state string committed to SUMO
* every 5 s  : signal decision (one target green phase per intersection)
* every 60 s : route-guidance decision (allocation of vehicle groups to K candidates)

Accounting layers
-----------------
``emission.mode = "edge"``    fast path used for training: edge-level CO2 from the
                              subscriptions that are needed for the state anyway.
``emission.mode = "vehicle"`` full path used for evaluation: per-vehicle CO2 / fuel /
                              speed / acceleration subscriptions, hence per-class
                              energy and emission accounting.
"""
from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .behavior import CLASSES, Composition, PROFILES, build_route_file
from .config import project_path
from .emission import EmissionAccountant
from .netmodel import NetModel
from .routing import Group, RouteGuide
from .signal import SignalController

import sys

SUMO_HOME = os.environ.get("SUMO_HOME", "")
if os.path.join(SUMO_HOME, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))

import traci  # noqa: E402
import traci.constants as tc  # noqa: E402


@dataclass
class SignalAction:
    phases: np.ndarray
    embedding: Optional[np.ndarray] = None


@dataclass
class RoutingAction:
    allocations: List[np.ndarray]
    groups: List[Group]
    logp: float = 0.0
    embedding: Optional[np.ndarray] = None
    counts: Optional[List[np.ndarray]] = None
    assignments: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class StepInfo:
    t: int = 0
    co2_kg: float = 0.0
    ttt_veh_h: float = 0.0
    vkt_km: float = 0.0
    queue_total: float = 0.0
    arrived: int = 0
    running: int = 0
    mean_speed: float = 0.0
    reward: float = 0.0
    reward_terms: Dict[str, float] = field(default_factory=dict)


class MixedAutonomyEnv:
    def __init__(self, cfg: Dict, net: Optional[NetModel] = None,
                 composition: Optional[Composition] = None, seed: int = 0,
                 route_file: Optional[str] = None):
        self.cfg = cfg
        self.seed = int(seed)
        self.net = net or NetModel.load(project_path(cfg["network"]["net_file"]))
        self.composition = composition or Composition(
            p_av=float(cfg["composition"].get("p_av", 0.3)),
            agg_share_hdv=float(cfg["composition"].get("agg_share_hdv", 0.212)))
        self.controllable_share = float(cfg["composition"].get("controllable_share", 1.0))
        self.connected_share = float(cfg["composition"].get("connected_share", 1.0))
        self._route_src = route_file or project_path(cfg["network"]["route_file"])
        self._route_file: Optional[str] = None
        self.route_meta: Dict = {}

        sim = cfg["sim"]
        self.step_length = float(sim.get("step_length", 1.0))
        self.end = float(sim.get("end", 3600))
        self.clearance = float(sim.get("clearance", 1200))
        binary = "sumo.exe" if os.name == "nt" else "sumo"
        self.sumo_bin = sim.get("sumo_bin") or os.environ.get("SUMO_BINARY") or shutil.which(binary) or os.path.join(SUMO_HOME, "bin", binary)
        self.gui = bool(sim.get("gui", False))
        self.time_to_teleport = float(sim.get("time_to_teleport", -1))
        self.port = int(sim.get("port", 0)) or None

        sig = cfg["signal"]
        self.signal_period = int(sig.get("decision_interval", 5))
        self.signal = SignalController(self.net, min_green=sig.get("min_green", 10.0),
                                       max_green=sig.get("max_green", 60.0),
                                       all_red=sig.get("all_red", 0.0),
                                       starvation=sig.get("starvation", 150.0))

        rou = cfg["routing"]
        self.routing_period = int(rou.get("decision_interval", 60))
        self.route_guide = RouteGuide(self.net, k_candidates=rou.get("k_candidates", 4),
                                      max_detour=rou.get("max_detour", 1.8),
                                      min_replan_gap=rou.get("min_replan_gap", 120.0))
        self._movement_index = self.route_guide.movement_index()

        em = cfg.get("emission", {})
        self.emission_interval = int(em.get("interval", 5))
        self.emission_mode = str(em.get("mode", "edge"))
        # keep the edge-based signal for reward/observation while still attributing
        # emissions to vehicle classes from the per-vehicle emission model.  This is
        # required because the observation contains a CO2 channel: switching the
        # accounting mode changes the policy input and therefore the closed loop.
        self.attribute_classes = bool(em.get("attribute_classes", False))
        self.track_edge_emission = bool(em.get("track_edges", self.emission_mode == "edge"))
        self.accountant = EmissionAccountant(
            interval=float(self.emission_interval),
            hard_accel=cfg["metrics"].get("hard_accel", 2.5),
            hard_decel=cfg["metrics"].get("hard_decel", -3.0))
        self.edge_emission_kg = {e: 0.0 for e in self.net.edges}

        bh = cfg.get("behavior_model", {})
        self.headway = bh.get("headway_s", {"calm": 2.20, "neutral": 2.05,
                                            "aggressive": 1.80, "av": 1.55})
        self.het_kappa = float(bh.get("heterogeneity_kappa", 0.08))

        ref = cfg.get("reward", {})
        self.e_ref = float(ref.get("e_ref", 2.0))
        self.t_ref = float(ref.get("t_ref", 4.0))
        self.eps_time = float(ref.get("epsilon_time", 0.05))
        self.w_e = float(ref.get("w_emission", 1.0))
        self.w_t = float(ref.get("w_time", 1.0))
        self.lam = float(ref.get("lambda_init", 0.5))
        self.mu_queue = float(ref.get("mu_queue", 0.2))

        self.conn = None
        self.t = 0.0
        self._arrived = 0
        self._departed = 0
        self._running = 0
        self._tripinfo_path: Optional[str] = None
        self._active = False
        self._edge_cache: Optional[Dict[str, Dict[int, float]]] = None
        self._clipped_phase = 0

        # static per-vehicle metadata parsed from the generated route file
        self._route_of: Dict[str, List[str]] = {}
        self._type_of: Dict[str, str] = {}
        self._cls: Dict[str, str] = {}
        self._dest: Dict[str, str] = {}
        self._controllable: Dict[str, bool] = {}
        self._route_state: Dict[str, List[str]] = {}
        self._last_replan: Dict[str, float] = {}
        self._last_alloc: Dict[Tuple[str, str], np.ndarray] = {}
        self._episode_rows: List[Dict[str, float]] = []
        self.profiler: Optional[Dict[str, float]] = None

    # ------------------------------------------------------------------ routes
    def ensure_route_file(self) -> str:
        if self._route_file and os.path.exists(self._route_file):
            return self._route_file
        tag = (f"v2_pav{self.composition.p_av:.2f}_agg{self.composition.agg_share_hdv:.2f}"
               f"_ds{float(self.cfg['demand'].get('depart_scale', 1.0)):.2f}_s{self.seed}")
        out = project_path("data", "processed", "scenarios", f"{tag}.rou.xml")
        if not os.path.exists(out):
            # the demand batch must NOT depend on the simulation stop time: the same
            # vehicles populate every episode, only the horizon differs.
            self.route_meta = build_route_file(
                self._route_src, out, self.composition, self.seed,
                depart_scale=float(self.cfg["demand"].get("depart_scale", 1.0)),
                max_depart=None)
        else:
            self.route_meta = {"route_file": out, "cached": True}
        self._route_file = out
        self._load_route_metadata(out)
        return out

    def _load_route_metadata(self, path: str) -> None:
        """Parse the generated route file once: class, route, destination, controllability.

        Keeping this metadata static removes four traci round-trips per simulated second.
        """
        self._route_of.clear()
        self._type_of.clear()
        self._cls.clear()
        self._dest.clear()
        self._controllable.clear()
        inv = {PROFILES[c]["id"]: c for c in CLASSES}
        self._class_of_type = inv
        for _, el in ET.iterparse(path, events=("end",)):
            if el.tag == "vehicle":
                vid = el.get("id")
                t = el.get("type", PROFILES["neutral"]["id"])
                self._type_of[vid] = t
                cls = inv.get(t, "neutral")
                self._cls[vid] = cls
                r = el.find("route")
                if r is not None and r.get("edges"):
                    route = r.get("edges").split()
                    self._route_of[vid] = route
                    self._dest[vid] = route[-1]
                if cls == "av":
                    self._controllable[vid] = self._controllable_for(vid)
                el.clear()

    # ------------------------------------------------------------------- sumo
    def _sumo_cmd(self) -> List[str]:
        return [self.sumo_bin, "-n", self.net.net_file, "-r", self.ensure_route_file(),
                "--no-warnings", "true", "--no-step-log", "true",
                "--seed", str(self.seed), "--begin", "0",
                "--end", str(int(self.end + self.clearance)),
                "--time-to-teleport", str(self.time_to_teleport),
                "--step-length", str(self.step_length),
                "--duration-log.statistics", "false"]

    def start(self) -> None:
        if self.conn is not None:
            self.close()
        self.ensure_route_file()
        self._tripinfo_path = os.path.join(
            project_path("results", "raw", "tripinfo"),
            f"trip_{os.getpid()}_{self.seed}_{int(self.composition.p_av*100)}_"
            f"{int(self.composition.agg_share_hdv*100)}.xml")
        os.makedirs(os.path.dirname(self._tripinfo_path), exist_ok=True)
        traci.start(self._sumo_cmd() + ["--tripinfo-output", self._tripinfo_path],
                    port=self.port) if self.port else traci.start(
            self._sumo_cmd() + ["--tripinfo-output", self._tripinfo_path])
        self.conn = traci.getConnection()
        for e in self.net.edges:
            self.conn.edge.subscribe(e, [tc.LAST_STEP_VEHICLE_NUMBER,
                                         tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
                                         tc.LAST_STEP_MEAN_SPEED,
                                         tc.LAST_STEP_OCCUPANCY])
        self._active = True
        for tid in self.net.tls_ids:
            self.conn.trafficlight.setRedYellowGreenState(tid, self.signal.state_string(tid))

    def close(self) -> None:
        if self.conn is not None:
            try:
                traci.close()
            except Exception:
                pass
        self.conn = None
        self._active = False

    def finalize(self) -> Dict[str, float]:
        """Close SUMO (flushes the tripinfo file) and return trip statistics."""
        self.close()
        return self.trip_stats()

    # ------------------------------------------------------------------ reset
    def reset(self) -> Dict[str, np.ndarray]:
        self.start()
        self.t = 0.0
        self._arrived = 0
        self._departed = 0
        self._running = 0
        self.accountant = EmissionAccountant(interval=float(self.emission_interval),
                                             hard_accel=self.cfg["metrics"].get("hard_accel", 2.5),
                                             hard_decel=self.cfg["metrics"].get("hard_decel", -3.0))
        self.signal = SignalController(self.net, min_green=self.cfg["signal"].get("min_green", 10.0),
                                       max_green=self.cfg["signal"].get("max_green", 60.0),
                                       all_red=self.cfg["signal"].get("all_red", 0.0),
                                       starvation=self.cfg["signal"].get("starvation", 150.0))
        self.edge_emission_kg = {e: 0.0 for e in self.net.edges}
        self._route_state = {}
        self._last_replan = {}
        self._last_alloc = {}
        self._episode_rows = []
        self._edge_cache = None
        self._subscribed = set()
        self._active_ids = set()
        self._sync_running()
        return self._observe()

    # ------------------------------------------------------------- registration
    def _class_of(self, tid: str) -> str:
        inv = getattr(self, "_class_of_type", {})
        return inv.get(tid, "neutral")

    def _sync_running(self) -> None:
        """Refresh the set of vehicles inside the network and subscribe newcomers."""
        try:
            ids = self.conn.vehicle.getIDList()
        except Exception:
            ids = []
        self._active_ids = set(ids)
        new = self._active_ids - self._subscribed
        if new:
            for vid in new:
                cls = self._cls.get(vid)
                if cls is None:
                    continue
                if self.emission_mode == "vehicle" or self.attribute_classes:
                    self.accountant.register(vid, cls)
                    try:
                        self.conn.vehicle.subscribe(vid, [tc.VAR_CO2EMISSION, tc.VAR_FUELCONSUMPTION,
                                                          tc.VAR_SPEED, tc.VAR_ACCELERATION,
                                                          tc.VAR_ROAD_ID])
                    except Exception:
                        pass
            self._subscribed |= new

    def _controllable_for(self, vid: str) -> bool:
        h = abs(hash((vid, self.seed, 17))) % 10_000
        return (h / 10_000.0) < self.controllable_share

    # ------------------------------------------------------------- saturation
    def composition_vector(self) -> np.ndarray:
        if not self._cls:
            return self.composition.as_array()
        n = len(self._cls)
        cnt = {c: 0 for c in CLASSES}
        for c in self._cls.values():
            cnt[c] = cnt.get(c, 0) + 1
        return np.array([cnt[c] / n for c in CLASSES])

    def effective_saturation(self, comp: Optional[np.ndarray] = None, n_lanes: int = 1) -> float:
        p = comp if comp is not None else self.composition_vector()
        h = np.array([self.headway[c] for c in CLASSES])
        h_bar = float(np.dot(p, h))
        gini = 1.0 - float(np.sum(p ** 2))
        return 3600.0 / (h_bar * (1.0 + self.het_kappa * gini)) * max(n_lanes, 1)

    # ---------------------------------------------------------------- stepping
    def routing_epoch(self) -> bool:
        """True at the routing decision instants (semi-Markov epochs)."""
        return int(round(self.t)) % max(int(self.routing_period), 1) == 0

    def step(self, signal_action: SignalAction,
             routing_action: Optional[RoutingAction] = None
             ) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        if routing_action is not None:
            self._apply_routing(routing_action)

        actions = {tid: int(a) for tid, a in zip(self.net.tls_ids, signal_action.phases)}
        self.signal.apply(actions, self.t)

        last_state = {tid: self.signal.state_string(tid) for tid in self.net.tls_ids}
        ttt_acc = 0.0
        _prof = self.profiler
        _t0 = None
        if _prof is not None:
            import time as _time
            _t0 = _time.perf_counter()
        for _ in range(self.signal_period):
            self.signal.tick(self.step_length, self.t)
            for tid in self.net.tls_ids:
                s = self.signal.state_string(tid)
                if s != last_state[tid]:
                    self.conn.trafficlight.setRedYellowGreenState(tid, s)
                    last_state[tid] = s
            self.conn.simulationStep()
            self._arrived += int(self.conn.simulation.getArrivedNumber())
            self.t += self.step_length
            self._running = self.conn.vehicle.getIDCount()
            ttt_acc += self._running * self.step_length / 3600.0
        self._sync_running()
        if _prof is not None:
            import time as _time
            _prof["simloop"] = _prof.get("simloop", 0.0) + _time.perf_counter() - _t0

        edge_res = self.conn.edge.getAllSubscriptionResults()
        self._edge_cache = edge_res
        queue_total = 0.0
        for e in self.net.edges:
            d = edge_res.get(e) or {}
            queue_total += d.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0.0)
        # on-demand emission query: SUMO evaluates the emission model only for the
        # queried step, which is ~5x cheaper than subscribing every step.
        edge_co2 = {}
        co2_edge = 0.0
        if self.track_edge_emission and self.emission_mode != "vehicle":
            for e in self.net.edges:
                try:
                    v = float(self.conn.edge.getCO2Emission(e))
                except Exception:
                    v = 0.0
                edge_co2[e] = v if v > 0 else 0.0
                co2_edge += edge_co2[e]
        co2_kg = 0.0
        vkt_km = 0.0
        if self.emission_mode == "vehicle":
            res = self.conn.vehicle.getAllSubscriptionResults()
            em = self.accountant.sample(int(round(self.t)), res,
                                        tc.VAR_CO2EMISSION, tc.VAR_FUELCONSUMPTION,
                                        tc.VAR_SPEED, tc.VAR_ACCELERATION)
            co2_kg = em["co2_kg"]
            vkt_km = em["vkt_km"]
        else:
            co2_kg = co2_edge * 1e-6 * self.signal_period
            if self.attribute_classes:
                # per-class attribution only; the reward and the observation keep
                # using the edge-level total above.
                self.accountant.sample(int(round(self.t)),
                                       self.conn.vehicle.getAllSubscriptionResults(),
                                       tc.VAR_CO2EMISSION, tc.VAR_FUELCONSUMPTION,
                                       tc.VAR_SPEED, tc.VAR_ACCELERATION)
                self.accountant.record.co2_kg[-1] = co2_kg
            else:
                self.accountant.record.interval.append(int(round(self.t)))
                self.accountant.record.co2_kg.append(co2_kg)
                self.accountant.record.vht.append(ttt_acc)
                self.accountant.record.vkt.append(float("nan"))
                self.accountant.record.fuel_l.append(float("nan"))
                self.accountant.record.stopped_veh_s.append(float("nan"))
                self.accountant.record.hard_accel_events.append(float("nan"))
                self.accountant.record.hard_decel_events.append(float("nan"))
                for cls in CLASSES:
                    self.accountant.record.by_class_co2[cls].append(float("nan"))
                    self.accountant.record.by_class_vkt[cls].append(float("nan"))
                    self.accountant.record.by_class_speed[cls].append(float("nan"))
        for e in edge_co2:
            self.edge_emission_kg[e] += edge_co2[e] * 1e-6 * self.signal_period

        reward, terms = self._reward(co2_kg, ttt_acc, queue_total)
        info = StepInfo(t=int(round(self.t)), co2_kg=co2_kg, ttt_veh_h=ttt_acc,
                        vkt_km=vkt_km, queue_total=queue_total, arrived=self._arrived,
                        running=self._running,
                        mean_speed=(vkt_km * 1000.0 / (ttt_acc * 3600.0)) if ttt_acc > 0 else 0.0,
                        reward=reward, reward_terms=terms)
        self._episode_rows.append(info.__dict__.copy())
        done = self.t >= self.end and (self._running == 0 or self.t >= self.end + self.clearance)
        obs = self._observe(edge_res)
        return obs, reward, done, {"info": info, "edge_emission_kg": dict(self.edge_emission_kg),
                                   "edge_co2": edge_co2}

    def _reward(self, co2_kg: float, ttt_h: float, queue: float) -> Tuple[float, Dict[str, float]]:
        e_norm = co2_kg / max(self.e_ref, 1e-9)
        t_norm = ttt_h / max(self.t_ref, 1e-9)
        c_time = t_norm - 1.0
        overflow = max(0.0, queue / max(len(self.net.edges) * 8.0, 1.0) - 0.85)
        r = -(self.w_e * e_norm + self.w_t * self.lam * c_time + self.mu_queue * overflow)
        return float(r), {"e_norm": e_norm, "t_norm": t_norm, "c_time": c_time,
                          "overflow": overflow, "lambda": self.lam}

    # ---------------------------------------------------------------- routing
    def build_groups(self) -> List[Group]:
        buckets: Dict[Tuple[str, str], List[str]] = {}
        for vid in self._active_ids:
            if self._cls.get(vid) != "av" or not self._controllable.get(vid, False):
                continue
            if self.t - self._last_replan.get(vid, -1e9) < self.route_guide.min_gap:
                continue
            try:
                cur = self.conn.vehicle.getRoadID(vid)
            except Exception:
                continue
            if not cur or cur.startswith(":"):
                continue
            dest = self._dest.get(vid)
            if not dest or dest == cur:
                continue
            buckets.setdefault((cur, dest), []).append(vid)

        edge_res = self._edge_cache or {}
        speed, queue, occ = self._edge_arrays(edge_res)
        gs = self._green_share()
        groups: List[Group] = []
        for (o, d), vids in buckets.items():
            paths = self.route_guide.candidates(o, d)
            if len(paths) < 2:
                continue
            cands = [self.route_guide.evaluate(p, speed, queue, gs, self._movement_index)
                     for p in paths]
            g = Group(origin=o, dest=d, vehicles=vids, candidates=cands)
            g.features = self._group_features(g, speed, queue, occ)
            prev = self._last_alloc.get((o, d))
            g.prev_alloc = (prev[: len(cands)] if prev is not None and len(prev) >= len(cands)
                            else np.ones(len(cands)) / len(cands))
            groups.append(g)
        return groups

    def _green_share(self) -> Dict[str, np.ndarray]:
        return {tid: self.signal.green_share(tid) for tid in self.net.tls_ids}

    def _edge_arrays(self, edge_res: Dict[str, Dict[int, float]]
                     ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        speed, queue, occ = {}, {}, {}
        for e in self.net.edges:
            d = edge_res.get(e) or {}
            speed[e] = float(d.get(tc.LAST_STEP_MEAN_SPEED, self.net.speed[e]))
            queue[e] = float(d.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0.0))
            occ[e] = float(d.get(tc.LAST_STEP_OCCUPANCY, 0.0))
        return speed, queue, occ

    def _group_features(self, g: Group, speed: Dict[str, float], queue: Dict[str, float],
                        occ: Dict[str, float]) -> np.ndarray:
        feats = [np.log1p(len(g.vehicles)) / 5.0,
                 queue.get(g.origin, 0.0) / max(self.net.lanes[g.origin] * 8.0, 1.0),
                 speed.get(g.origin, self.net.speed[g.origin]) / self.net.speed[g.origin],
                 occ.get(g.origin, 0.0),
                 queue.get(g.dest, 0.0) / max(self.net.lanes[g.dest] * 8.0, 1.0),
                 occ.get(g.dest, 0.0)]
        tt_min = min(c.tt_pred_s for c in g.candidates)
        cand = []
        for c in g.candidates:
            cand.append([c.length_m / 3000.0, c.tt_pred_s / 600.0, c.tt_pred_s / max(tt_min, 1e-6),
                         c.co2_pred_g / 1000.0,
                         float(np.clip(min(occ.get(e, 0.0) for e in c.edges), 0.0, 1.5)),
                         c.free_flow_s / max(c.tt_pred_s, 1e-6),
                         1.0 if c is g.candidates[0] else 0.0])
        return np.concatenate([np.asarray(feats, np.float32),
                               np.asarray(cand, np.float32).ravel(),
                               g.prev_alloc.astype(np.float32)])

    def _apply_routing(self, act: RoutingAction) -> None:
        assigns: Dict[str, List[str]] = {}
        given = act.counts if act.counts is not None and len(act.counts) == len(act.groups) else None
        act.counts = []
        for gi, (g, alloc) in enumerate(zip(act.groups, act.allocations)):
            a = np.clip(np.asarray(alloc, np.float64), 0.0, None)
            a = a / max(a.sum(), 1e-12) if a.sum() > 0 else np.ones(len(a)) / len(a)
            rng = np.random.default_rng(abs(hash((int(self.t), g.origin, g.dest))) % (2 ** 32))
            idx = rng.permutation(len(g.vehicles))
            gc = given[gi] if given is not None else None
            if gc is not None and len(gc) == len(g.candidates) and int(gc.sum()) == len(g.vehicles):
                counts = np.asarray(gc, dtype=int)
            else:
                counts = rng.multinomial(len(g.vehicles), a)
            pos = 0
            for k, c in enumerate(counts):
                for j in range(int(c)):
                    assigns[g.vehicles[idx[pos + j]]] = g.candidates[k].edges
                pos += int(c)
            act.counts.append(counts)
            self._last_alloc[(g.origin, g.dest)] = a
        self.route_guide.apply(self.conn, assigns, self.t)
        for vid in assigns:
            self._last_replan[vid] = self.t
        act.assignments = assigns
        act.embedding = self.routing_embedding(act)

    def routing_embedding(self, act: RoutingAction) -> np.ndarray:
        k = self.route_guide.k
        share = np.zeros(k)
        n_tot = 0
        tt_ratio, co2_ratio = [], []
        for g, a in zip(act.groups, act.allocations):
            a = np.asarray(a, np.float64)
            a = a / max(a.sum(), 1e-12)
            share[:len(a)] += a * len(g.vehicles)
            n_tot += len(g.vehicles)
            tt_ratio.append(float(np.dot(a, [c.tt_pred_s for c in g.candidates])) /
                            max(min(c.tt_pred_s for c in g.candidates), 1e-6))
            co2_ratio.append(float(np.dot(a, [c.co2_pred_g for c in g.candidates])) /
                             max(min(c.co2_pred_g for c in g.candidates), 1e-6))
        if n_tot:
            share /= n_tot
        return np.concatenate([share, [np.mean(tt_ratio) if tt_ratio else 1.0,
                                       np.mean(co2_ratio) if co2_ratio else 1.0,
                                       n_tot / max(self._running, 1)]]).astype(np.float32)

    def reference_routing_embedding(self) -> np.ndarray:
        k = self.route_guide.k
        v = np.zeros(k + 3, np.float32)
        v[0] = 1.0
        v[k] = 1.0
        v[k + 1] = 1.0
        return v

    # ------------------------------------------------------------ observation
    def signal_observation(self, predicted_arrivals: Optional[Dict[str, float]] = None,
                           edge_res: Optional[Dict[str, Dict[int, float]]] = None
                           ) -> Dict[str, np.ndarray]:
        edge_res = edge_res if edge_res is not None else (self._edge_cache or {})
        speed, queue, occ = self._edge_arrays(edge_res)
        comp = self.composition_vector()
        obs = {}
        t = self.t
        for tid in self.net.tls_ids:
            info = self.net.tls[tid]
            in_e = info.incoming
            qn = np.array([min(queue[e] / max(self.net.lanes[e] * 8.0, 1.0), 1.5) for e in in_e])
            on = np.array([occ[e] for e in in_e])
            sr = np.array([speed[e] / self.net.speed[e] for e in in_e])
            arr = np.array([predicted_arrivals.get(e, 0.0) if predicted_arrivals else 0.0
                            for e in in_e])
            st = self.signal.states[tid]
            P = len(info.phases)
            ph = np.zeros(P)
            ph[st.phase] = 1.0
            elapsed = np.array([min(st.elapsed / self.signal.max_green, 1.5)])
            resid = np.zeros(P)
            sat = np.zeros(P)
            for p in range(P):
                recv = [mv[1] for mv in info.phase_movements[p]]
                if recv:
                    resid[p] = np.clip(1.0 - max(occ[e] for e in recv), -0.5, 1.0)
                nl = max(sum(self.net.lanes[e] for e in {mv[0] for mv in info.phase_movements[p]}), 1)
                sat[p] = self.effective_saturation(comp, nl) / 5400.0
            co2_rate = float(np.sum([self.edge_emission_kg[e] for e in in_e]) / max(t, 1.0)) / 10.0
            vec = np.concatenate([qn, on, sr, comp, ph, elapsed, resid, arr,
                                  np.array([co2_rate]), sat,
                                  np.array([np.sin(2 * np.pi * t / 3600.0),
                                            np.cos(2 * np.pi * t / 3600.0)])]).astype(np.float32)
            obs[tid] = vec
        return obs

    def _observe(self, edge_res: Optional[Dict[str, Dict[int, float]]] = None
                 ) -> Dict[str, np.ndarray]:
        return self.signal_observation(edge_res=edge_res)

    def signal_masks(self) -> Dict[str, np.ndarray]:
        """Feasible target phases, with the downstream-blocking constraint applied as a
        *soft* restriction: a phase is withheld only when an unblocked alternative
        exists, so the constraint can never freeze an intersection (deadlock)."""
        _, _, occ = self._edge_arrays(self._edge_cache or {})
        masks = {}
        for tid in self.net.tls_ids:
            info = self.net.tls[tid]
            base = self.signal.action_mask(tid, self.t, None)
            blocked = np.zeros(len(info.phases), dtype=bool)
            for p, movs in enumerate(info.phase_movements):
                recv = {m[1] for m in movs}
                if recv and min(1.0 - occ.get(e, 0.0) for e in recv) < 0.02:
                    blocked[p] = True
            cur = self.signal.states[tid].phase
            keep = base & ~blocked
            keep[cur] = base[cur]
            masks[tid] = keep if keep.sum() > 1 or base.sum() == 1 else base
        return masks

    def local_rewards(self, edge_co2: Dict[str, float], interval: float) -> Dict[str, float]:
        """Per-intersection reward used by the independent-learning baseline."""
        q, _, _ = self._edge_arrays(self._edge_cache or {})
        out = {}
        for tid in self.net.tls_ids:
            in_e = self.net.tls[tid].incoming
            queue = sum(q.get(e, 0.0) for e in in_e)
            cap = sum(max(self.net.lanes[e] * 8.0, 1.0) for e in in_e)
            co2 = sum(edge_co2.get(e, 0.0) for e in in_e) * 1e-6 * interval
            out[tid] = -(0.5 * queue / cap + co2 / max(self.e_ref, 1e-6))
        return out

    def global_state(self, obs: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        obs = obs or self._observe()
        return np.concatenate([obs[t] for t in self.net.tls_ids]).astype(np.float32)

    # -------------------------------------------------------------- trip info
    def trip_stats(self) -> Dict[str, float]:
        if not self._tripinfo_path or not os.path.exists(self._tripinfo_path):
            return {}
        try:
            root = ET.parse(self._tripinfo_path).getroot()
        except Exception:
            return {}
        by_cls: Dict[str, List[float]] = {}
        dur, wait, dist, n = [], [], [], 0
        for tr in root.findall("tripinfo"):
            n += 1
            d = float(tr.get("duration"))
            dur.append(d)
            wait.append(float(tr.get("waitingTime")))
            dist.append(float(tr.get("routeLength")))
            vt = tr.get("vType")
            cls = self._class_of_type.get(vt, "neutral") if hasattr(self, "_class_of_type") else "neutral"
            by_cls.setdefault(cls, []).append(d)
        if n == 0:
            return {"completed": 0}
        return {"completed": n, "mean_travel_time": float(np.mean(dur)),
                "mean_waiting_time": float(np.mean(wait)),
                "mean_distance_km": float(np.mean(dist)) / 1000.0,
                "total_distance_km": float(np.sum(dist)) / 1000.0,
                "by_class_n": {c: len(v) for c, v in by_cls.items()},
                "by_class_tt": {c: float(np.mean(v)) for c, v in by_cls.items()},
                "unfinished": int(max(len(self._cls) - n, 0))}
