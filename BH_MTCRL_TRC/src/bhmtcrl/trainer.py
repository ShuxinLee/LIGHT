"""Training / evaluation engine for BH-MTCRL, its baselines and its ablations.

A single ``Trainer`` owns the environment, the two policies, the shared joint
action-value critic and the experience buffers.  Algorithmic variants are expressed
as flags, so every method is evaluated in exactly the same environment, demand
batch and vehicle fleet.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .behavior import CLASSES, Composition
from .config import dump_json, project_path
from .env import MixedAutonomyEnv, RoutingAction, SignalAction
from .learning import RouteBatch, SignalBatch, gae
from .policies import (EcoRoutingPolicy, FixedTimePolicy, JointCriticWrapper,
                       MaxPressurePolicy, RoutePolicy, ShortestPathRoutingPolicy,
                       SignalPolicy)

OBS_LAYOUT = {"queue": (0, 4), "occupancy": (4, 8), "speed": (8, 12), "behavior": (12, 16),
              "phase": (16, 20), "elapsed": (20, 21), "residual": (21, 25),
              "arrival": (25, 29), "co2": (29, 30), "saturation": (30, 34), "clock": (34, 36)}
OBS_DIM = 36


@dataclass
class AlgoFlags:
    name: str = "bh_mtcrl"
    behavior_obs: bool = True
    dynamic_saturation: bool = True
    feedback: bool = True
    multi_timescale: bool = True
    counterfactual: bool = True
    carbon: bool = True
    route_to_signal: bool = True
    signal_to_route: bool = True
    shared_reward: bool = True
    route_learning: bool = True
    signal_learning: bool = True
    route_baseline: Optional[str] = None
    signal_baseline: Optional[str] = None


def _no(**kw) -> AlgoFlags:
    base = dict(signal_learning=False, route_learning=False, shared_reward=False,
                counterfactual=False, multi_timescale=False, behavior_obs=False,
                dynamic_saturation=False, feedback=False)
    base.update(kw)
    return AlgoFlags(**base)


FLAGS: Dict[str, AlgoFlags] = {
    "bh_mtcrl": AlgoFlags(),
    "fixed_time": _no(name="fixed_time", signal_baseline="fixed"),
    "max_pressure": _no(name="max_pressure", signal_baseline="mp"),
    "mp_ecoroute": _no(name="mp_ecoroute", signal_baseline="mp", route_baseline="eco"),
    "independent": AlgoFlags("independent", shared_reward=False, counterfactual=False,
                             multi_timescale=False, behavior_obs=False,
                             dynamic_saturation=False, feedback=False),
    "shared_reward": AlgoFlags("shared_reward", counterfactual=False, multi_timescale=False,
                               behavior_obs=False, dynamic_saturation=False, feedback=False),
    "mt_no_behavior": AlgoFlags("mt_no_behavior", behavior_obs=False, dynamic_saturation=False,
                                counterfactual=False),
    "no_behavior": AlgoFlags("no_behavior", behavior_obs=False, dynamic_saturation=False),
    "no_dynsat": AlgoFlags("no_dynsat", dynamic_saturation=False),
    "no_feedback": AlgoFlags("no_feedback", feedback=False),
    "no_multiscale": AlgoFlags("no_multiscale", multi_timescale=False),
    "no_counterfactual": AlgoFlags("no_counterfactual", counterfactual=False),
    "no_carbon": AlgoFlags("no_carbon", carbon=False),
    "oneway_r2s": AlgoFlags("oneway_r2s", signal_to_route=False),
    "oneway_s2r": AlgoFlags("oneway_s2r", route_to_signal=False),
    "rh_joint": _no(name="rh_joint", signal_baseline="rh", route_baseline="eco"),
}


class Trainer:
    def __init__(self, cfg: Dict, algo: str = "bh_mtcrl", seed: int = 0,
                 out_dir: Optional[str] = None, net=None, tag: str = ""):
        self.cfg = cfg
        self.flags = FLAGS[algo]
        self.algo = algo
        self.tag = tag
        self.seed = int(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(int(cfg.get("learning", {}).get("threads", 2)))
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        comp = Composition(p_av=float(cfg["composition"]["p_av"]),
                           agg_share_hdv=float(cfg["composition"]["agg_share_hdv"]))
        self.env = MixedAutonomyEnv(cfg, net=net, composition=comp, seed=seed)
        self.n_agents = len(self.env.net.tls_ids)
        self.n_actions = len(self.env.net.tls[self.env.net.tls_ids[0]].phases)
        self.k = int(cfg["routing"]["k_candidates"])
        self.route_feat_dim = 6 + 7 * self.k + self.k
        self.signal_emb_dim = self.n_agents * self.n_actions
        self.route_emb_dim = self.k + 3
        self.state_dim = OBS_DIM * self.n_agents
        lcfg = cfg.get("learning", {})
        lr = float(lcfg.get("lr", 3e-4))
        hidden = int(lcfg.get("hidden", 128))
        self.signal_policy = SignalPolicy(OBS_DIM, self.n_actions, self.n_agents, hidden, lr,
                                          local_critic=not self.flags.shared_reward)
        self.route_policy = RoutePolicy(self.route_feat_dim, self.k, hidden, lr,
                                        state_dim=self.state_dim)
        self.joint_q: Optional[JointCriticWrapper] = None
        if self.flags.counterfactual:
            self.joint_q = JointCriticWrapper(self.state_dim, self.route_emb_dim,
                                              self.signal_emb_dim, 2 * hidden, lr,
                                              gamma=float(lcfg.get("gamma", 0.99)))
        self.sb = SignalBatch()
        self.rb = RouteBatch()
        self.jq: Dict[str, list] = {k: [] for k in ("S", "ER", "ES", "R", "S2", "ER2", "ES2", "D", "ESref")}
        self.fixed_time = FixedTimePolicy(self.env.net)
        self.max_pressure = MaxPressurePolicy(
            self.env.net,
            margin=float(cfg["signal"].get("mp_margin", 0.5)),
            beta=float(cfg["signal"].get("mp_beta", 0.5)))
        self.eco = EcoRoutingPolicy()
        self.shortest = ShortestPathRoutingPolicy()
        self.out_dir = out_dir or project_path("results", "raw", algo + tag, f"seed{seed}")
        os.makedirs(self.out_dir, exist_ok=True)
        self.gamma = float(lcfg.get("gamma", 0.99))
        self.lam = float(lcfg.get("gae_lambda", 0.95))
        self.beta_cf = float(lcfg.get("beta_cf", 0.5))
        self.m = max(int(self.env.routing_period / self.env.signal_period), 1)
        self.episode = 0
        self.history: List[Dict] = []
        self._cache: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------- features
    def route_features(self, groups) -> List[np.ndarray]:
        """Pad the variable-length candidate block to K so the actor sees a fixed
        input; the invalid blocks stay zero and are masked in the policy."""
        out = []
        for g in groups:
            f = np.asarray(g.features, dtype=np.float32)
            nc = min(len(g.candidates), self.k)
            v = np.zeros(self.route_feat_dim, np.float32)
            v[:6] = f[:6]
            v[6:6 + 7 * nc] = f[6:6 + 7 * nc]
            tail = f[6 + 7 * nc:]
            m = min(len(tail), self.k)
            v[6 + 7 * self.k:6 + 7 * self.k + m] = tail[:m]
            if not self.flags.signal_to_route:
                for i in range(nc):
                    b = 6 + i * 7
                    v[b + 1] = v[b + 2] = v[b + 5] = 0.0
            if not self.flags.carbon:
                for i in range(nc):
                    v[6 + i * 7 + 3] = 0.0
            out.append(v)
        return out

    def mask_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        f = self.flags
        if f.behavior_obs and f.dynamic_saturation and f.route_to_signal \
                and f.feedback and f.carbon:
            return obs
        new = {}
        for tid, v in obs.items():
            v = np.array(v, dtype=np.float32, copy=True)
            if not f.behavior_obs:
                v[12:16] = 0.0
            if not f.dynamic_saturation:
                v[30:34] = 0.0
            if not (f.route_to_signal and f.feedback):
                v[25:29] = 0.0
            if not f.carbon:
                v[29] = 0.0
            new[tid] = v
        return new

    def signal_embedding(self, phases) -> np.ndarray:
        e = np.zeros(self.signal_emb_dim, dtype=np.float32)
        for i, p in enumerate(phases):
            e[i * self.n_actions + int(p) % self.n_actions] = 1.0
        return e

    def mp_phases(self, masks) -> np.ndarray:
        return self.max_pressure.act(self.env, masks).phases

    # --------------------------------------------------------------- rollout
    def run_episode(self, training: bool = True, collect: bool = True,
                    deterministic: bool = False) -> Dict[str, float]:
        env = self.env
        obs = self.mask_obs(env.reset())
        state = env.global_state(obs)
        done = False
        branch = getattr(self, "branch", None)
        branch_out: Optional[Dict[str, float]] = None
        branch_state: Optional[np.ndarray] = None
        branch_emb: Optional[Dict[str, np.ndarray]] = None
        base_flags = (self.flags.route_learning, self.flags.route_baseline,
                      self.flags.signal_learning, self.flags.signal_baseline)
        rewards: List[float] = []
        infos: List[Dict] = []
        states: List[np.ndarray] = []
        crew: List[np.ndarray] = []          # routing embedding in force at each step
        eseq: List[np.ndarray] = []
        esref_seq: List[np.ndarray] = []
        local_r: List[np.ndarray] = []
        obs_seq: List[np.ndarray] = []
        epoch_marks: List[Dict] = []
        route_ctx = env.reference_routing_embedding()
        while not done:
            masks = env.signal_masks()
            # ---- counterfactual branch: from t >= j the designated module is
            # replaced by its reference policy; everything else is unchanged.
            if branch is not None and env.t >= branch[0] and branch_out is None:
                mode = branch[1]
                self.flags.route_learning = (mode[0] == "1")
                self.flags.route_baseline = None if mode[0] == "1" else "eco"
                self.flags.signal_learning = (mode[1] == "1")
                self.flags.signal_baseline = None if mode[1] == "1" else "mp"
                branch_out = {"co2": 0.0, "ttt": 0.0, "reward": 0.0, "n": 0}
                self._branch_pending = True
            routing_action = None
            feats = probs = rmask = None
            n_veh = 0
            if env.routing_epoch() and env.t > 0:
                groups = env.build_groups()
                if groups:
                    feats = np.stack(self.route_features(groups))
                    for g, f_ in zip(groups, feats):
                        g.features = f_
                    if self.flags.route_learning:
                        ract, probs, rmask, logp = self.route_policy.act(groups, self.rng,
                                                                        deterministic)
                    elif self.flags.route_baseline == "eco":
                        ract = self.eco.act(groups)
                        probs = np.full((len(groups), self.k), 1.0 / self.k, np.float32)
                        rmask = np.ones((len(groups), self.k), bool)
                        logp = 0.0
                    elif self.flags.route_baseline == "shortest":
                        ract = self.shortest.act(groups)
                        probs = np.full((len(groups), self.k), 1.0 / self.k, np.float32)
                        rmask = np.ones((len(groups), self.k), bool)
                        logp = 0.0
                    else:
                        ract = None
                    if ract is not None:
                        routing_action = ract
                        n_veh = sum(len(g.vehicles) for g in groups)
                    if getattr(self, "_branch_pending", False):
                        ref = self.eco.act(groups)
                        self._branch_emb_r = {
                            "learn": ract.embedding if (ract is not None
                                                        and ract.embedding is not None) else None,
                            "ref": ref.embedding if (ref is not None
                                                     and ref.embedding is not None) else None}
            if self.flags.signal_learning:
                phases, logps, _ = self.signal_policy.act(obs, masks, env.net.tls_ids,
                                                          deterministic)
            elif self.flags.signal_baseline == "fixed":
                phases = self.fixed_time.act(env, env.t).phases
                logps = np.zeros(self.n_agents)
            else:
                phases = self.mp_phases(masks)
                logps = np.zeros(self.n_agents)
            crew.append(route_ctx)
            es = self.signal_embedding(phases)
            if getattr(self, "_branch_pending", False):
                rb_ = getattr(self, "_branch_emb_r", None) or {}
                zr = np.zeros(self.route_emb_dim, np.float32)
                branch_state = state.copy()
                branch_emb = {"r_learn": rb_.get("learn") if rb_.get("learn") is not None else zr,
                              "r_ref": rb_.get("ref") if rb_.get("ref") is not None else zr,
                              "s_learn": es,
                              "s_ref": self.signal_embedding(self.mp_phases(masks))}
                self._branch_pending = False
            eseq.append(es)
            if self.joint_q is not None:
                esref_seq.append(self.signal_embedding(self.mp_phases(masks)))
            obs_seq.append(np.stack([obs[t] for t in env.net.tls_ids]))
            next_obs, r, done, info_raw = env.step(SignalAction(phases=phases), routing_action)
            info = info_raw["info"]
            if branch_out is not None:
                branch_out["co2"] += float(info.co2_kg)
                branch_out["ttt"] += float(info.ttt_veh_h)
                branch_out["reward"] += float(r)
                branch_out["n"] += 1
            if not self.flags.carbon:
                tm = info.reward_terms
                r = -(env.w_t * env.lam * tm["c_time"] + env.mu_queue * tm["overflow"])
            if routing_action is not None:
                route_ctx = routing_action.embedding
            next_obs = self.mask_obs(next_obs)
            rewards.append(r)
            infos.append(info.__dict__.copy())
            states.append(state)
            if self.flags.shared_reward:
                local_r.append(np.full(self.n_agents, r, dtype=np.float32))
            else:
                lr_arr = env.local_rewards(info_raw["edge_co2"], env.signal_period)
                local_r.append(np.asarray([lr_arr[t] for t in env.net.tls_ids], dtype=np.float32))
            if collect and self.flags.route_learning and routing_action is not None:
                epoch_marks.append({"i": len(rewards) - 1, "feats": feats, "probs": probs,
                                    "mask": rmask, "logp": float(logp), "n": n_veh,
                                    "counts": routing_action.counts,
                                    "emb": routing_action.embedding,
                                    "es": es})
            if collect and self.flags.signal_learning:
                for i, tid in enumerate(env.net.tls_ids):
                    self.sb.obs.append(obs[tid])
                    self.sb.aids.append(i)
                    self.sb.act.append(int(phases[i]))
                    self.sb.logp.append(float(logps[i]))
                    self.sb.mask.append(masks[tid])
                    self.sb.t.append(int(env.t))
                    self.sb.rewards.append(float(local_r[-1][i]))
                    self.sb.dones.append(1.0 if done else 0.0)
            state = env.global_state(next_obs)
            obs = next_obs
        trips = env.finalize()
        summary = self._summarise(rewards, infos, trips)
        summary["steps"] = len(rewards)
        if collect and self.flags.signal_learning:
            self._finalise_signal(states, rewards, local_r, obs_seq, done)
        if collect and self.flags.route_learning and epoch_marks:
            self._finalise_route(states, rewards, epoch_marks, done)
        if collect and self.joint_q is not None and self.flags.signal_learning:
            self._store_joint(states, crew, eseq, esref_seq, rewards, done, epoch_marks)
        if branch is not None:
            # restore the pristine policy configuration
            (self.flags.route_learning, self.flags.route_baseline,
             self.flags.signal_learning, self.flags.signal_baseline) = base_flags
            self._branch_pending = False
            summary["branch"] = branch_out or {}
            summary["branch_state"] = branch_state
            summary["branch_emb"] = branch_emb
        return summary

    # ------------------------------------------------------------- returns
    def _finalise_signal(self, states, rewards, local_r, obs_seq, done):
        T = len(rewards)
        D = np.zeros(T, np.float32)
        D[-1] = 1.0 if done else 0.0
        if self.flags.shared_reward:
            S = np.stack(states)
            v = np.array([self.signal_policy.value(s) for s in S])
            v_next = np.concatenate([v[1:], v[-1:]])
            adv, ret = gae(np.asarray(rewards, np.float32), v, v_next, D, self.gamma, self.lam)
            self._signal_adv = np.repeat(adv, self.n_agents).astype(np.float32)
            self._signal_ret = np.repeat(ret, self.n_agents).astype(np.float32)
            self._signal_states = np.repeat(S, self.n_agents, axis=0)
        else:
            R = np.stack(local_r)                      # (T, A)
            O = np.stack(obs_seq)                      # (T, A, obs)
            adv = np.zeros((T, self.n_agents), np.float32)
            ret = np.zeros_like(adv)
            for a in range(self.n_agents):
                v = np.array([self.signal_policy.value(O[t, a]) for t in range(T)])
                v_next = np.concatenate([v[1:], v[-1:]])
                aa, rr = gae(R[:, a], v, v_next, D, self.gamma, self.lam)
                adv[:, a] = aa
                ret[:, a] = rr
            self._signal_adv = adv.ravel()
            self._signal_ret = ret.ravel()
            self._signal_states = O.reshape(T * self.n_agents, -1)

    def _finalise_route(self, states, rewards, marks, done):
        T = len(rewards)
        rb = self.rb
        S = []
        for j, mk in enumerate(marks):
            t0 = mk["i"]
            t1 = marks[j + 1]["i"] if j + 1 < len(marks) else T
            if self.flags.multi_timescale:
                disc, pw = 0.0, 1.0
                for t in range(t0, min(t1, T)):
                    disc += pw * rewards[t]
                    pw *= self.gamma
                r_ep = disc
            else:
                r_ep = float(np.sum(rewards[t0:min(t1, T)]))
            rb.feats.append(mk["feats"])
            rb.probs.append(mk["probs"])
            if mk["counts"] is not None and len(mk["counts"]):
                counts = np.zeros((len(mk["counts"]), self.k), np.float32)
                for i, c in enumerate(mk["counts"]):
                    m = min(len(c), self.k)
                    counts[i, :m] = np.asarray(c[:m], np.float32)
            else:
                counts = np.zeros((mk["feats"].shape[0], self.k), np.float32)
            rb.counts.append(counts)
            rb.masks.append(mk["mask"])
            rb.logp.append(mk["logp"])
            rb.n_veh.append(mk["n"])
            rb.emb.append(mk["emb"])
            rb.rewards.append(r_ep)
            rb.dones.append(1.0 if (done and j == len(marks) - 1) else 0.0)
            rb.t.append(t0)
            S.append(states[t0] if t0 < T else states[-1])
        S = np.stack(S)
        v = np.array([self.route_policy.value(s) for s in S])
        v_next = np.concatenate([v[1:], v[-1:]])
        D = np.asarray(rb.dones, np.float32)
        gr = self.gamma ** self.m if self.flags.multi_timescale else self.gamma
        adv, ret = gae(np.asarray(rb.rewards, np.float32), v, v_next, D, gr, self.lam)
        self._route_adv = adv
        self._route_ret = ret
        self._route_states = S

    def _store_joint(self, states, crew, eseq, esref, rewards, done, epoch_marks):
        T = len(rewards)
        S = np.stack(states).astype(np.float32)
        self._ep_ctx = {
            "S": S, "ER": np.stack(crew).astype(np.float32),
            "ES": np.stack(eseq).astype(np.float32),
            "ESref": np.stack(esref).astype(np.float32),
            "R": np.asarray(rewards, np.float32),
            "S2": np.concatenate([S[1:], S[-1:]], 0),
            "ER2": np.concatenate([np.stack(crew)[1:], np.stack(crew)[-1:]], 0),
            "ES2": np.concatenate([np.stack(eseq)[1:], np.stack(eseq)[-1:]], 0),
            "D": np.asarray([0.0] * (T - 1) + [1.0 if done else 0.0], np.float32),
            "starts": [mk["i"] for mk in epoch_marks],
        }

    def update_joint_q(self) -> float:
        c = getattr(self, "_ep_ctx", None)
        if c is None or len(c["R"]) < 8:
            return 0.0
        return self.joint_q.update(c["S"], c["ER"], c["ES"], c["R"], c["S2"], c["ER2"],
                                   c["ES2"], c["D"])

    def compute_counterfactual(self) -> None:
        """Path / signal counterfactual contributions from the shared critic."""
        c = getattr(self, "_ep_ctx", None)
        if c is None or self.joint_q is None or self.episode < int(
                self.cfg.get("learning", {}).get("cf_warmup", 3)):
            self._cf_signal = None
            self._cf_route = None
            return
        S, ER, ES, ESref = c["S"], c["ER"], c["ES"], c["ESref"]
        q11 = self.joint_q.predict_batch(S, ER, ES)
        q10 = self.joint_q.predict_batch(S, ER, ESref)
        ERref = np.tile(self.env.reference_routing_embedding(), (len(S), 1)).astype(np.float32)
        q01 = self.joint_q.predict_batch(S, ERref, ES)
        q00 = self.joint_q.predict_batch(S, ERref, ESref)
        a_sig = q11 - q10
        a_rt = q11 - q01
        self._cf_signal = np.repeat(a_sig, self.n_agents).astype(np.float32)
        starts = c["starts"] + [len(S)]
        if len(starts) >= 2:
            self._cf_route = np.asarray([float(a_rt[starts[i]:starts[i + 1]].mean())
                                         for i in range(len(starts) - 1)], np.float32)
        else:
            self._cf_route = None
        self._cf_detail = {"q11": q11, "q10": q10, "q01": q01, "q00": q00,
                           "interaction": q11 - q10 - q01 + q00}

    # ----------------------------------------------------------- update step
    def update(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        lcfg = self.cfg.get("learning", {})
        if self.joint_q is not None:
            stats["joint_q_loss"] = self.update_joint_q()
            self.compute_counterfactual()
        if self.flags.signal_learning and len(self.sb):
            adv = self._signal_adv
            if self.joint_q is not None and self.flags.counterfactual:
                cf = getattr(self, "_cf_signal", None)
                if cf is not None and len(cf) == len(adv):
                    adv = (1 - self.beta_cf) * _norm(adv) + self.beta_cf * _norm(cf)
            st = self.signal_policy.update(
                self.sb, lcfg, self._signal_ret, _norm(adv),
                clip=float(lcfg.get("clip", 0.2)), epochs=int(lcfg.get("ppo_epochs", 4)),
                mb=int(lcfg.get("batch_size", 256)), ent_coef=float(lcfg.get("entropy", 0.01)),
                max_grad=float(lcfg.get("max_grad", 0.5)), states=self._signal_states)
            stats.update({f"signal_{k}": v for k, v in st.items()})
        if self.flags.route_learning and len(self.rb):
            adv = self._route_adv
            if self.joint_q is not None and self.flags.counterfactual:
                cf = getattr(self, "_cf_route", None)
                if cf is not None and len(cf) == len(adv):
                    adv = (1 - self.beta_cf) * _norm(adv) + self.beta_cf * _norm(cf)
            st = self.route_policy.update(
                self.rb, _norm(adv), self._route_ret,
                clip=float(lcfg.get("clip", 0.2)), epochs=int(lcfg.get("ppo_epochs", 4)),
                ent_coef=float(lcfg.get("entropy", 0.01)),
                max_grad=float(lcfg.get("max_grad", 0.5)), states=self._route_states)
            stats.update({f"route_{k}": v for k, v in st.items()})
        self.sb.clear()
        self.rb.clear()
        return stats

    # ------------------------------------------------------------- summaries
    def _summarise(self, rewards, infos, trips) -> Dict[str, float]:
        co2 = float(np.sum([i["co2_kg"] for i in infos]))
        ttt = float(np.sum([i["ttt_veh_h"] for i in infos]))
        vkt = float(np.sum([i["vkt_km"] for i in infos]))
        if not np.isfinite(vkt) or vkt <= 0:
            vkt = float(trips.get("total_distance_km", float("nan")))
        queue = float(np.mean([i["queue_total"] for i in infos]))
        out = {"co2_kg": co2, "ttt_veh_h": ttt, "vkt_km": vkt, "mean_queue": queue,
               "completed": trips.get("completed", 0),
               "unfinished": trips.get("unfinished", 0),
               "mean_travel_time": trips.get("mean_travel_time", float("nan")),
               "mean_waiting_time": trips.get("mean_waiting_time", float("nan")),
               "total_distance_km": trips.get("total_distance_km", float("nan")),
               "reward_sum": float(np.sum(rewards)),
               "co2_per_km": co2 * 1000.0 / vkt if vkt > 0 else float("nan")}
        if self.env.emission_mode == "vehicle" or self.env.attribute_classes:
            rec = self.env.accountant.record
            out["total_fuel_l"] = float(np.nansum(rec.fuel_l))
            out["hard_accel"] = float(np.nansum(rec.hard_accel_events))
            out["hard_decel"] = float(np.nansum(rec.hard_decel_events))
            out["stopped_veh_s"] = float(np.nansum(rec.stopped_veh_s))
            out["stopped_ratio"] = (float(np.nansum(rec.stopped_veh_s))
                                    / max(float(np.nansum(rec.vht)) * 3600.0, 1e-9))
            for c in CLASSES:
                out[f"co2_{c}"] = float(np.nansum(rec.by_class_co2[c]))
                out[f"vkt_{c}"] = float(np.nansum(rec.by_class_vkt[c]))
                sp = np.asarray(rec.by_class_speed[c], dtype=float)
                out[f"speed_{c}"] = float(np.nanmean(sp)) if np.isfinite(sp).any() \
                    else float("nan")
        out["by_class_n"] = trips.get("by_class_n", {})
        out["by_class_tt"] = trips.get("by_class_tt", {})
        return out

    # --------------------------------------------------------------- driver
    def train(self, episodes: int, log=print, save_every: int = 0) -> List[Dict]:
        for _ in range(episodes):
            t0 = time.time()
            summary = self.run_episode(training=True, collect=True)
            stats = self.update()
            self.episode += 1
            rec = {"episode": self.episode, "wall_s": round(time.time() - t0, 2),
                   **{k: v for k, v in summary.items() if not isinstance(v, dict)}, **stats}
            self.history.append(rec)
            log("ep {:3d} co2={:8.1f} ttt={:7.1f} q={:6.1f} comp={:5d} unf={:4d} rew={:8.1f} {:5.1f}s".format(
                self.episode, summary["co2_kg"], summary["ttt_veh_h"], summary["mean_queue"],
                summary["completed"], summary["unfinished"], summary["reward_sum"], rec["wall_s"]))
            if save_every and self.episode % save_every == 0:
                self.save()
        dump_json(self.history, os.path.join(self.out_dir, "history.json"))
        return self.history

    def evaluate(self, episodes: int = 1, deterministic: bool = True) -> Dict[str, float]:
        rows = [self.run_episode(training=False, collect=False, deterministic=deterministic)
                for _ in range(episodes)]
        keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
        out = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
        out["_rows"] = rows
        return out

    def save(self, tag: Optional[str] = None) -> str:
        tag = tag or f"ep{self.episode}"
        path = os.path.join(self.out_dir, f"model_{tag}.pt")
        torch.save({"signal": self.signal_policy.state_dict(),
                    "route": self.route_policy.state_dict(),
                    "algo": self.algo, "episode": self.episode,
                    "history": self.history}, path)
        if self.joint_q is not None:
            torch.save(self.joint_q.state_dict(), os.path.join(self.out_dir, f"jointq_{tag}.pt"))
        return path

    def load(self, path: str):
        ck = torch.load(path, map_location="cpu")
        self.signal_policy.load_state_dict(ck["signal"])
        self.route_policy.load_state_dict(ck["route"])
        self.episode = ck.get("episode", 0)


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    return (x - x.mean()) / (x.std() + 1e-8)

