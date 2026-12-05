"""Policy wrappers and non-learning baselines.

Every policy exposes the same interface so that the experiment runner can swap
algorithms without touching the environment:

* ``SignalPolicy.act(obs, masks)`` -> (phases, logp, values)
* ``RoutePolicy.act(groups)``      -> RoutingAction
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .env import RoutingAction, SignalAction
from .learning import (CentralCritic, JointQCritic, RouteActor, SignalActor,
                       masked_softmax)
from .routing import Group


def _safe_prob(p) -> np.ndarray:
    """Normalised probability vector whose float64 sum is exactly <= 1.0."""
    p = np.asarray(p, dtype=np.float64).clip(0.0, None)
    s = p.sum()
    p = p / s if s > 0 else np.ones_like(p) / len(p)
    if len(p) > 1:
        p[-1] = max(0.0, 1.0 - p[:-1].sum())
    else:
        p[0] = 1.0
    return p


class SignalPolicy:
    def __init__(self, obs_dim: int, n_actions: int, n_agents: int, hidden: int = 128,
                 lr: float = 3e-4, device: str = "cpu", local_critic: bool = False):
        self.device = torch.device(device)
        self.n_agents = n_agents
        self.local_critic = local_critic
        self.actor = SignalActor(obs_dim, n_actions, n_agents, hidden).to(self.device)
        cdim = obs_dim if local_critic else obs_dim * n_agents
        self.critic = CentralCritic(cdim, 2 * hidden).to(self.device)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)

    def act(self, obs: Dict[str, np.ndarray], masks: Dict[str, np.ndarray],
            tls_ids: Sequence[str], deterministic: bool = False):
        o = torch.as_tensor(np.stack([obs[t] for t in tls_ids]), dtype=torch.float32,
                            device=self.device)
        aids = torch.arange(len(tls_ids), device=self.device)
        m = torch.as_tensor(np.stack([masks[t] for t in tls_ids]), dtype=torch.bool,
                            device=self.device)
        with torch.no_grad():
            logits = self.actor(o, aids)
            probs = masked_softmax(logits, m)
            if deterministic:
                a = probs.argmax(-1)
            else:
                a = torch.multinomial(probs.clamp_min(1e-8), 1).squeeze(-1)
            logp = torch.log(probs.gather(1, a[:, None]).clamp_min(1e-8)).squeeze(-1)
        return a.cpu().numpy(), logp.cpu().numpy(), probs.cpu().numpy()

    def value(self, state: np.ndarray) -> float:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return float(self.critic(s).item())

    def evaluate(self, obs: np.ndarray, aids: np.ndarray, mask: np.ndarray):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        ai = torch.as_tensor(aids, dtype=torch.long, device=self.device)
        m = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        logits = self.actor(o, ai)
        return masked_softmax(logits, m)

    def update(self, batch, cfg: Dict, returns: np.ndarray, adv: np.ndarray,
               clip: float = 0.2, epochs: int = 4, mb: int = 256,
               ent_coef: float = 0.01, vf_coef: float = 0.5, max_grad: float = 0.5,
               states: Optional[np.ndarray] = None) -> Dict[str, float]:
        obs = np.stack(batch.obs)
        aids = np.asarray(batch.aids)
        act = np.asarray(batch.act)
        logp_old = np.asarray(batch.logp)
        mask = np.stack(batch.mask)
        n = len(act)
        idx_all = np.arange(n)
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        cnt = 0
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        for _ in range(epochs):
            perm = np.random.permutation(n)
            for st in range(0, n, mb):
                j = perm[st:st + mb]
                probs = self.evaluate(obs[j], aids[j], mask[j])
                act_j = torch.as_tensor(act[j], dtype=torch.long, device=self.device)
                dist_logp = torch.log(probs.gather(1, act_j[:, None]).clamp_min(1e-8)).squeeze(-1)
                ratio = torch.exp(dist_logp - torch.as_tensor(logp_old[j], dtype=torch.float32,
                                                              device=self.device))
                a = adv_t[j]
                surr1 = ratio * a
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * a
                pg = -torch.min(surr1, surr2).mean()
                ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(-1).mean()
                loss = pg - ent_coef * ent
                self.opt_a.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad)
                self.opt_a.step()
                stats["pg_loss"] += float(pg.item())
                stats["entropy"] += float(ent.item())
                stats["kl"] += float((dist_logp - torch.as_tensor(
                    logp_old[j], dtype=torch.float32, device=self.device)).mean().item())
                cnt += 1
        if states is not None:
            st_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            for _ in range(2):
                perm = np.random.permutation(len(states))
                for st in range(0, len(states), max(mb, 64)):
                    j = perm[st:st + max(mb, 64)]
                    v = self.critic(st_t[j])
                    vloss = F.mse_loss(v, ret_t[j])
                    self.opt_c.zero_grad(set_to_none=True)
                    vloss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_grad)
                    self.opt_c.step()
                    stats["v_loss"] += float(vloss.item())
        for k in stats:
            stats[k] /= max(cnt, 1)
        return stats

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, d):
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])


class RoutePolicy:
    def __init__(self, feat_dim: int, k: int, hidden: int = 128, lr: float = 3e-4,
                 state_dim: int = 576, device: str = "cpu"):
        self.device = torch.device(device)
        self.k = k
        self.actor = RouteActor(feat_dim, k, hidden).to(self.device)
        self.critic = CentralCritic(state_dim, 2 * hidden).to(self.device)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)

    def act(self, groups: List[Group], rng: Optional[np.random.Generator] = None,
            deterministic: bool = False) -> Tuple[RoutingAction, np.ndarray, np.ndarray, float]:
        if not groups:
            return RoutingAction(allocations=[], groups=[], logp=0.0), np.zeros((0, self.k)), \
                np.zeros((0, self.k), bool), 0.0
        feats = np.stack([g.features for g in groups]).astype(np.float32)
        mask = np.ones((len(groups), self.k), dtype=bool)
        for i, g in enumerate(groups):
            mask[i, len(g.candidates):] = False
        f = torch.as_tensor(feats, device=self.device)
        m = torch.as_tensor(mask, device=self.device)
        with torch.no_grad():
            probs = masked_softmax(self.actor(f), m)
        p = probs.cpu().numpy()
        allocs, logs, n_tot = [], 0.0, 0
        rng = rng or np.random.default_rng()
        pre_counts = []
        for i, g in enumerate(groups):
            n = len(g.vehicles)
            nc = min(len(g.candidates), self.k)
            n_tot += n
            if n == 0:
                allocs.append(p[i][:nc])
                pre_counts.append(np.zeros(nc, dtype=int))
                continue
            if deterministic:
                counts = np.floor(p[i] * n).astype(int)
                rem = n - counts.sum()
                if rem > 0:
                    order = np.argsort(-(p[i] * n - counts))
                    for j in order[:rem]:
                        counts[j] += 1
            else:
                counts = rng.multinomial(n, _safe_prob(p[i]))
            counts = counts[:nc]
            pre_counts.append(counts)
            logs += float(np.sum(counts * np.log(np.clip(p[i][:nc], 1e-8, 1.0))))
            allocs.append(counts / max(n, 1))
        logs /= max(n_tot, 1)
        act = RoutingAction(allocations=allocs, groups=groups, logp=logs, counts=pre_counts)
        return act, p, mask, logs

    def value(self, state: np.ndarray) -> float:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return float(self.critic(s).item())

    def update(self, batch, adv: np.ndarray, returns: np.ndarray, clip: float = 0.2,
               epochs: int = 4, ent_coef: float = 0.01, max_grad: float = 0.5,
               states: Optional[np.ndarray] = None) -> Dict[str, float]:
        if len(batch.logp) == 0:
            return {}
        stats = {"pg_loss": 0.0, "entropy": 0.0, "kl": 0.0, "v_loss": 0.0}
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        for e in range(epochs):
            stats_ep = {"pg": 0.0, "ent": 0.0, "kl": 0.0}
            for i in range(len(batch.logp)):
                feats = torch.as_tensor(batch.feats[i], device=self.device)
                mask = torch.as_tensor(batch.masks[i], device=self.device)
                probs = masked_softmax(self.actor(feats), mask)
                counts = torch.as_tensor(batch.counts[i], dtype=torch.float32, device=self.device)
                n = float(max(batch.n_veh[i], 1))
                logp = (counts * torch.log(probs.clamp_min(1e-8))).sum() / n
                ratio = torch.exp(logp - float(batch.logp[i]))
                a = adv_t[i]
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a)
                ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(-1).mean()
                loss = pg - ent_coef * ent
                self.opt_a.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad)
                self.opt_a.step()
                stats_ep["pg"] += float(pg.item())
                stats_ep["ent"] += float(ent.item())
                stats_ep["kl"] += float((logp - float(batch.logp[i])).item())
            for k in stats_ep:
                stats[{"pg": "pg_loss", "ent": "entropy", "kl": "kl"}[k]] += stats_ep[k] / len(batch.logp)
        if states is not None and len(states):
            st = torch.as_tensor(np.stack(states), dtype=torch.float32, device=self.device)
            rt = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
            for _ in range(2):
                perm = np.random.permutation(len(states))
                for s0 in range(0, len(states), 128):
                    j = perm[s0:s0 + 128]
                    v = self.critic(st[j])
                    vl = F.mse_loss(v, rt[j])
                    self.opt_c.zero_grad(set_to_none=True)
                    vl.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                    self.opt_c.step()
                    stats["v_loss"] += float(vl.item())
        for k in stats:
            stats[k] /= max(epochs, 1)
        return stats

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, d):
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])


class JointCriticWrapper:
    def __init__(self, state_dim: int, route_dim: int, signal_dim: int,
                 hidden: int = 256, lr: float = 3e-4, gamma: float = 0.99,
                 device: str = "cpu"):
        self.device = torch.device(device)
        self.gamma = gamma
        self.q = JointQCritic(state_dim, route_dim, signal_dim, hidden).to(self.device)
        self.q_t = JointQCritic(state_dim, route_dim, signal_dim, hidden).to(self.device)
        self.q_t.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr, eps=1e-5)

    def predict(self, s: np.ndarray, e_r: np.ndarray, e_s: np.ndarray) -> float:
        with torch.no_grad():
            return float(self.q(torch.as_tensor(s, device=self.device).float().unsqueeze(0),
                                torch.as_tensor(e_r, device=self.device).float().unsqueeze(0),
                                torch.as_tensor(e_s, device=self.device).float().unsqueeze(0)).item())

    def predict_batch(self, S: np.ndarray, ER: np.ndarray, ES: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.as_tensor(S, device=self.device).float(),
                          torch.as_tensor(ER, device=self.device).float(),
                          torch.as_tensor(ES, device=self.device).float()).cpu().numpy()

    def update(self, S, ER, ES, R, S2, ER2, ES2, D, mb: int = 256) -> float:
        n = len(R)
        idx = np.random.permutation(n)
        tot = 0.0
        for st in range(0, n, mb):
            j = idx[st:st + mb]
            s = torch.as_tensor(S[j], device=self.device).float()
            er = torch.as_tensor(ER[j], device=self.device).float()
            es = torch.as_tensor(ES[j], device=self.device).float()
            r = torch.as_tensor(R[j], device=self.device).float()
            s2 = torch.as_tensor(S2[j], device=self.device).float()
            er2 = torch.as_tensor(ER2[j], device=self.device).float()
            es2 = torch.as_tensor(ES2[j], device=self.device).float()
            d = torch.as_tensor(D[j], device=self.device).float()
            with torch.no_grad():
                y = r + self.gamma * (1 - d) * self.q_t(s2, er2, es2)
            q = self.q(s, er, es)
            loss = F.mse_loss(q, y)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
            self.opt.step()
            tot += float(loss.item())
        # soft target update
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_t.parameters()):
                pt.data.mul_(0.995).add_(0.005 * p.data)
        return tot / max(len(range(0, n, mb)), 1)

    def state_dict(self):
        return {"q": self.q.state_dict()}

    def load_state_dict(self, d):
        self.q.load_state_dict(d["q"])
        self.q_t.load_state_dict(d["q"])


# --------------------------------------------------------------- baselines
class FixedTimePolicy:
    """Cycle through the original green phases with their design durations."""

    def __init__(self, net):
        self.net = net

    def act(self, env, t: float) -> SignalAction:
        phases = []
        for tid in self.net.tls_ids:
            info = self.net.tls[tid]
            durs = info.phase_durations or [30.0] * len(info.phases)
            cycle = sum(durs) + info.yellow * len(durs)
            tt = t % cycle
            acc = 0.0
            chosen = 0
            for i, d in enumerate(durs):
                if tt < acc + d:
                    chosen = i
                    break
                acc += d + info.yellow
            phases.append(chosen)
        return SignalAction(phases=np.asarray(phases))


class MaxPressurePolicy:
    """Max-pressure with a switching cost (hysteresis).

    A pure max-pressure rule that re-selects the arg-max phase every 5 s pays a 3 s
    yellow interval at almost every decision and therefore destroys capacity.  The
    standard remedy (Lin et al., 2019; Varaiya, 2013) is to keep the current phase
    unless an alternative improves the pressure by a relative margin.
    """

    def __init__(self, net, margin: float = 0.5, beta: float = 0.5):
        self.net = net
        self.margin = margin
        self.beta = beta

    def phase_pressures(self, env) -> Dict[str, np.ndarray]:
        q, sp, oc = env._edge_arrays(env._edge_cache or {})
        out = {}
        for tid in self.net.tls_ids:
            info = self.net.tls[tid]
            P = len(info.phases)
            pres = np.zeros(P)
            for p in range(P):
                s = 0.0
                for (a, b) in info.phase_movements[p]:
                    qa = q.get(a, 0.0) / max(self.net.lanes[a], 1)
                    qb = q.get(b, 0.0) / max(self.net.lanes[b], 1)
                    s += qa - self.beta * qb
                pres[p] = s
            out[tid] = pres
        return out

    def act(self, env, masks: Dict[str, np.ndarray]) -> SignalAction:
        pres = self.phase_pressures(env)
        phases = []
        for tid in self.net.tls_ids:
            m = masks[tid]
            p = np.where(m, pres[tid], -1e9)
            best = int(np.argmax(p))
            cur = env.signal.states[tid].phase
            if best != cur and m[cur] and pres[tid][best] <= pres[tid][cur] * (1 + self.margin) \
                    and pres[tid][best] - pres[tid][cur] < 0.5:
                best = cur
            phases.append(best)
        return SignalAction(phases=np.asarray(phases))


class EcoRoutingPolicy:
    """Dynamic eco-routing: every controllable group is assigned to the candidate
    with the lowest predicted CO2, ties broken by predicted travel time."""

    def __init__(self, w_co2: float = 1.0, w_tt: float = 0.02):
        self.w_co2 = w_co2
        self.w_tt = w_tt

    def act(self, groups: List[Group]) -> RoutingAction:
        allocs = []
        for g in groups:
            score = np.array([self.w_co2 * c.co2_pred_g + self.w_tt * c.tt_pred_s
                              for c in g.candidates])
            k = int(np.argmin(score))
            a = np.zeros(len(g.candidates))
            a[k] = 1.0
            allocs.append(a)
        return RoutingAction(allocations=allocs, groups=groups, logp=0.0)


class ShortestPathRoutingPolicy:
    def act(self, groups: List[Group]) -> RoutingAction:
        allocs = []
        for g in groups:
            k = int(np.argmin([c.free_flow_s for c in g.candidates]))
            a = np.zeros(len(g.candidates))
            a[k] = 1.0
            allocs.append(a)
        return RoutingAction(allocations=allocs, groups=groups, logp=0.0)

