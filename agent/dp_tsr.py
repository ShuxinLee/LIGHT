from . import RLAgent
from common.registry import Registry

import os
import numpy as np
import gym

import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from torch.distributions import Categorical

import sumolib  # used to build neighbor graph for reward coupling

from generator.lane_vehicle import LaneVehicleGenerator
from generator.intersection_phase import IntersectionPhaseGenerator
from generator.custom_reward import CustomRewardGenerator
from agent import utils


def _get_param(mapping: dict, primary: str = "setting", fallback: str = None):
    if primary in mapping:
        return mapping[primary].param
    if fallback is not None and fallback in mapping:
        return mapping[fallback].param
    raise KeyError(f"Cannot find param key '{primary}' or '{fallback}' in mapping keys={list(mapping.keys())}")


def _to_scalar(x) -> float:
    """Convert reward-like outputs to a python float."""
    if isinstance(x, (float, int, np.floating, np.integer)):
        return float(x)
    arr = np.asarray(x)
    return float(np.squeeze(arr))


def _node_id_candidates(tls_id: str):
    """Heuristics to map trafficlight id -> net node id."""
    yield tls_id
    if tls_id.startswith("GS_"):
        yield tls_id[3:]
    else:
        yield "GS_" + tls_id


def _build_neighbor_ranks(world):
    """Build N_j (directly connected neighbors) for each traffic light.

    Returns:
        neighbors_by_rank: list[list[int]] with length n_tls, indices are ranks.
    """
    tls_ids = list(world.intersection_ids)
    tls_set = set(tls_ids)
    n = len(tls_ids)
    neighbors_by_rank = [[] for _ in range(n)]

    # cache sumolib net on world to avoid repeated parsing
    net = getattr(world, "_dptsr_sumolib_net", None)
    if net is None:
        try:
            net = sumolib.net.readNet(world.net)
            setattr(world, "_dptsr_sumolib_net", net)
        except Exception:
            # cannot build graph; fall back to empty neighbors
            return neighbors_by_rank

    # map node_id -> tls_id (some nets use GS_ prefix)
    nodeid_to_tlsid = {}
    tlsid_to_nodeid = {}
    for tls_id in tls_ids:
        node = None
        node_id = None
        for cand in _node_id_candidates(tls_id):
            try:
                node = net.getNode(cand)
            except Exception:
                node = None
            if node is not None:
                node_id = cand
                break
        if node_id is not None:
            tlsid_to_nodeid[tls_id] = node_id
            nodeid_to_tlsid[node_id] = tls_id

    # build neighbors
    for tls_id in tls_ids:
        rank = world.id2idx.get(tls_id, None)
        if rank is None:
            continue
        node_id = tlsid_to_nodeid.get(tls_id, None)
        if node_id is None:
            continue
        try:
            node = net.getNode(node_id)
        except Exception:
            continue

        neigh_tls = set()
        # incoming edges: fromNode is neighbor
        for e in (node.getIncoming() or []):
            frm = e.getFromNode().getID()
            if frm in nodeid_to_tlsid:
                neigh_tls.add(nodeid_to_tlsid[frm])
            elif frm in tls_set:
                neigh_tls.add(frm)
        # outgoing edges: toNode is neighbor
        for e in (node.getOutgoing() or []):
            to = e.getToNode().getID()
            if to in nodeid_to_tlsid:
                neigh_tls.add(nodeid_to_tlsid[to])
            elif to in tls_set:
                neigh_tls.add(to)

        neigh_ranks = []
        for nid in neigh_tls:
            r = world.id2idx.get(nid, None)
            if r is not None and r != rank:
                neigh_ranks.append(int(r))
        neighbors_by_rank[rank] = sorted(set(neigh_ranks))

    return neighbors_by_rank


class _RolloutBuffer:
    def __init__(self, max_size: int):
        self.max_size = int(max_size)
        self.clear()

    def clear(self):
        self.s = []
        self.a = []
        self.old_logp = []
        self.r = []
        self.d = []
        self.sp = []

    def add(self, s, a, old_logp, r, d, sp):
        self.s.append(s)
        self.a.append(a)
        self.old_logp.append(old_logp)
        self.r.append(r)
        self.d.append(d)
        self.sp.append(sp)

    def __len__(self):
        return len(self.s)

    def ready(self):
        return len(self.s) >= self.max_size


class ActorNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)

    def _forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

    def forward(self, x, train=True):
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


class CriticNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def _forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

    def forward(self, x, train=True):
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


@Registry.register_model('DP-TSR')
@Registry.register_model('dp-tsr')
class DPTSRAgent(RLAgent):
    """MAPPO (discrete) + DP-TSR reward coupling (neighborhood cooperation).

    ✅ DP-TSR in this project:
      - Signal-control policy: MAPPO per intersection
      - Reward: local EMV-aware reward (your new scheme) + optional neighborhood coupling
      - Global reward r_glo is cached on world for the routing policy (if/when you add it)
    """

    def __init__(self, world, rank):
        super().__init__(world, world.intersection_ids[rank])

        self.world = world
        self.rank = rank
        self.sub_agents = 1

        model_param = _get_param(Registry.mapping['model_mapping'], primary="setting", fallback="model_setting")
        trainer_param = _get_param(Registry.mapping['trainer_mapping'], primary="setting", fallback="trainer_setting")

        self.phase = bool(model_param.get('phase', False))
        self.one_hot = bool(model_param.get('one_hot', False))

        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]

        self.ob_generator = LaneVehicleGenerator(self.world, self.inter, ['lane_count'], in_only=True, average=None)
        self.phase_generator = IntersectionPhaseGenerator(
            self.world, self.inter, ["phase"], targets=["cur_phase"], negative=False
        )

        # ==========================
        # Reward scheme (plug your new EMV-aware reward here)
        # ==========================
        self.reward_scheme = str(model_param.get("reward_scheme", "scheme_a"))
        self.reward_cfg = model_param.get("reward_cfg", {}) or {}
        self.reward_generator = CustomRewardGenerator(self.world, self.inter, scheme=self.reward_scheme)
        # allow passing scheme parameters from yaml
        if hasattr(self.reward_generator, "scheme_cfg") and isinstance(self.reward_cfg, dict):
            self.reward_generator.scheme_cfg.update(self.reward_cfg)

        # ==========================
        # Neighborhood reward coupling (域协作)
        # r_nei_j = r_j + gamma_w * sum_{i in N_j} r_i
        # optional: mix in global reward
        # ==========================
        self.reward_coop_mode = str(model_param.get("reward_coop_mode", "local")).lower()  # local|nei|glo|nei_glo
        self.gamma_w = float(model_param.get("gamma_w", 0.0))
        self.global_reward_norm = str(model_param.get("global_reward_norm", "sum")).lower()  # sum|mean
        self.global_mix_eta = float(model_param.get("global_mix_eta", 0.0))  # used for nei_glo

        self.neighbor_ranks = []  # filled in link_agents()

        self.action_space = gym.spaces.Discrete(len(self.inter.phases))

        if self.phase:
            if self.one_hot:
                self.ob_length = self.ob_generator.ob_length + self.action_space.n
            else:
                self.ob_length = self.ob_generator.ob_length + 1
        else:
            self.ob_length = self.ob_generator.ob_length

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # PPO hyperparams
        self.learning_rate = float(model_param.get('learning_rate', 3e-4))
        self.gamma = float(model_param.get('gamma', 0.99))
        self.gae_lambda = float(model_param.get('gae_lambda', 0.95))
        self.clip_range = float(model_param.get('clip_range', 0.2))
        self.ppo_epochs = int(model_param.get('ppo_epochs', 4))
        self.batch_size = int(model_param.get('batch_size', 64))
        self.hidden_dim = int(model_param.get('hidden_dim', 128))
        self.entropy_coef = float(model_param.get('entropy_coef', 0.01))
        self.value_coef = float(model_param.get('value_coef', 0.5))
        self.grad_clip = float(model_param.get('grad_clip', 0.5))
        self.update_interval = int(model_param.get('update_interval', trainer_param.get('buffer_size', 1024)))
        self.reward_scale = float(model_param.get('reward_scale', 1.0))
        self.stay_bonus = float(model_param.get('stay_bonus', 0.0))

        # centralized critic
        self.global_critic = bool(model_param.get('global_critic', False))
        self.agents = None
        self.n_agents = None
        self.global_state_dim = None
        self.max_ob_length = None

        self.actor = ActorNet(self.ob_length, self.action_space.n, self.hidden_dim).to(self.device)
        self.critic = CriticNet(self.ob_length, self.hidden_dim).to(self.device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)

        self.buffer = _RolloutBuffer(self.update_interval)

        self.action = 0
        self.last_action = 0
        self.best_epoch = 0

    @staticmethod
    def _pad_batch(x: np.ndarray, target_dim: int) -> np.ndarray:
        if x.ndim == 1:
            x = x.reshape(1, -1)
        d = x.shape[1]
        if d == target_dim:
            return x
        if d > target_dim:
            return x[:, :target_dim]
        pad = np.zeros((x.shape[0], target_dim - d), dtype=x.dtype)
        return np.concatenate([x, pad], axis=1)

    def link_agents(self, agents):
        """Called by trainer after all agents are created.

        - Build neighbor graph once and assign neighbor_ranks per agent
        - Keep original centralized critic wiring
        """
        self.agents = agents
        self.n_agents = len(agents)

        # ---- neighbor graph ----
        # build once on rank 0 and store on world
        if not hasattr(self.world, "_dptsr_neighbors_by_rank"):
            self.world._dptsr_neighbors_by_rank = _build_neighbor_ranks(self.world)
        for ag in agents:
            try:
                ag.neighbor_ranks = list(self.world._dptsr_neighbors_by_rank[ag.rank])
            except Exception:
                ag.neighbor_ranks = []

        # ---- original global critic logic (heterogeneous padding) ----
        self.max_ob_length = max(int(getattr(ag, 'ob_length', 0)) for ag in agents)
        for ag in agents:
            ag.max_ob_length = self.max_ob_length

        self.global_state_dim = self.n_agents * self.max_ob_length
        if self.global_critic:
            self.critic = CriticNet(self.global_state_dim, self.hidden_dim).to(self.device)
            self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)

    def reset(self):
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        self.ob_generator = LaneVehicleGenerator(self.world, self.inter, ['lane_count'], in_only=True, average=None)
        self.phase_generator = IntersectionPhaseGenerator(self.world, self.inter, ["phase"],
                                                         targets=["cur_phase"], negative=False)
        self.reward_generator = CustomRewardGenerator(self.world, self.inter, scheme=self.reward_scheme)
        if hasattr(self.reward_generator, "scheme_cfg") and isinstance(self.reward_cfg, dict):
            self.reward_generator.scheme_cfg.update(self.reward_cfg)
        self.action = 0
        self.last_action = 0

    def get_ob(self):
        return np.array([self.ob_generator.generate()], dtype=np.float32)

    def get_phase(self):
        phase = [self.phase_generator.generate()]
        return np.concatenate(phase, dtype=np.int8)

    def _build_feature(self, ob, phase):
        ob = np.reshape(ob, (1, -1)).astype(np.float32)
        phase = np.reshape(phase, (1, -1))
        if self.phase:
            if self.one_hot:
                ph = utils.idx2onehot(phase, self.action_space.n)
                feat = np.concatenate([ob, ph], axis=1)
            else:
                feat = np.concatenate([ob, phase.astype(np.float32)], axis=1)
        else:
            feat = ob
        return feat.astype(np.float32)

    def sample(self):
        return np.random.randint(0, self.action_space.n, self.sub_agents)

    def get_action(self, ob, phase, test=False):
        feature = self._build_feature(ob, phase)
        s = torch.tensor(feature, dtype=torch.float32, device=self.device)

        logits = self.actor(s, train=False)
        if test:
            a = torch.argmax(logits, dim=1)
        else:
            dist = Categorical(logits=logits)
            a = dist.sample()

        a_np = a.detach().cpu().numpy()
        self.last_action = self.action
        self.action = a_np
        return a_np

    def get_action_prob(self, ob, phase):
        feature = self._build_feature(ob, phase)
        s = torch.tensor(feature, dtype=torch.float32, device=self.device)
        logits = self.actor(s, train=False)
        prob = F.softmax(logits, dim=1)
        return prob.detach().cpu()

    # ===============================
    # DP-TSR reward coupling core
    # ===============================
    def _compute_and_cache_coupled_rewards(self):
        """Compute local/neighbor/global rewards once per simulation step and cache on world."""
        t = float(self.world.get_current_time())
        cache = getattr(self.world, "_dptsr_reward_cache", None)
        if isinstance(cache, dict) and cache.get("t") == t:
            return cache

        agents = self.agents if self.agents is not None else [self]
        m = len(agents)

        # ---- local rewards (include stay bonus) ----
        # Robust to agents list order: index by rank.
        local = [0.0 for _ in range(m)]
        for ag in agents:
            j = int(getattr(ag, "rank", 0))
            if not (0 <= j < m):
                continue
            r = _to_scalar(ag.reward_generator.generate())
            r += float((ag.action == ag.last_action)) * float(getattr(ag, "stay_bonus", 0.0))
            local[j] = float(r)
        # sync last_action update (exactly once per env step)
        for ag in agents:
            ag.last_action = ag.action

        # ---- global reward (for routing policy / optional mixing) ----
        r_glo_sum = float(np.sum(local))
        if self.global_reward_norm == "mean" and m > 0:
            r_glo = r_glo_sum / float(m)
        else:
            r_glo = r_glo_sum
        # expose on world for the routing policy component
        self.world.last_global_reward = r_glo

        # ---- neighborhood coupling ----
        gamma_w = float(self.gamma_w) if self.reward_coop_mode in ("nei", "nei_glo") else 0.0
        # Rank-indexed neighborhood rewards
        nei = [0.0 for _ in range(m)]
        for ag in agents:
            j = int(getattr(ag, "rank", 0))
            if not (0 <= j < m):
                continue
            s = local[j]
            if gamma_w != 0.0:
                for i in getattr(ag, "neighbor_ranks", []) or []:
                    ii = int(i)
                    if 0 <= ii < m:
                        s += gamma_w * local[ii]
            nei[j] = float(s)

        # ---- final reward per agent ----
        if self.reward_coop_mode == "glo":
            final = [r_glo for _ in range(m)]
        elif self.reward_coop_mode == "nei_glo":
            eta = float(np.clip(self.global_mix_eta, 0.0, 1.0))
            final = [(1.0 - eta) * nei[j] + eta * r_glo for j in range(m)]
        elif self.reward_coop_mode == "nei":
            final = nei
        else:
            final = local

        cache = {
            "t": t,
            "local": local,
            "nei": nei,
            "glo": r_glo,
            "final": final,
        }
        self.world._dptsr_reward_cache = cache
        return cache

    def get_reward(self):
        cache = self._compute_and_cache_coupled_rewards()
        r = float(cache["final"][int(self.rank)])
        # keep trainer interface: shape (1,)
        return np.array([r], dtype=np.float64)

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards, obs, cur_phase, done, key):
        s = self._build_feature(last_obs, last_phase)
        sp = self._build_feature(obs, cur_phase)

        if isinstance(actions, np.ndarray):
            a = int(np.reshape(actions, (-1,))[0])
        else:
            a = int(actions)

        if isinstance(rewards, np.ndarray):
            r = float(np.reshape(rewards, (-1,))[0])
        else:
            r = float(rewards)
        r *= self.reward_scale
        d = bool(done)

        if torch.is_tensor(actions_prob):
            p = actions_prob.detach().cpu().numpy()
        else:
            p = np.asarray(actions_prob)
        p = np.reshape(p, (1, -1))
        p_a = float(p[0, a])
        p_a = max(p_a, 1e-8)
        old_logp = float(np.log(p_a))

        self.buffer.add(
            s=np.squeeze(s, axis=0),
            a=a,
            old_logp=old_logp,
            r=r,
            d=d,
            sp=np.squeeze(sp, axis=0),
        )

    def _compute_gae(self, rewards, dones, values, next_values):
        T = rewards.shape[0]
        adv = torch.zeros(T, dtype=torch.float32, device=self.device)
        gae = 0.0
        for t in reversed(range(T)):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_values[t] * nonterminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            adv[t] = gae
        ret = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return adv, ret

    def _ppo_update_local(self):
        if not self.buffer.ready():
            return 0.0

        s = torch.tensor(np.asarray(self.buffer.s), dtype=torch.float32, device=self.device)
        sp = torch.tensor(np.asarray(self.buffer.sp), dtype=torch.float32, device=self.device)
        a = torch.tensor(np.asarray(self.buffer.a), dtype=torch.int64, device=self.device)
        old_logp = torch.tensor(np.asarray(self.buffer.old_logp), dtype=torch.float32, device=self.device)
        r = torch.tensor(np.asarray(self.buffer.r), dtype=torch.float32, device=self.device)
        d = torch.tensor(np.asarray(self.buffer.d), dtype=torch.float32, device=self.device)

        with torch.no_grad():
            v = self.critic(s, train=False).squeeze(1)
            vp = self.critic(sp, train=False).squeeze(1)
            adv, ret = self._compute_gae(r, d, v, vp)
            adv = adv.detach()
            ret = ret.detach()

        T = s.shape[0]
        mb = max(1, min(self.batch_size, T))
        total_loss = 0.0

        for _ in range(self.ppo_epochs):
            idx = torch.randperm(T, device=self.device)
            for st in range(0, T, mb):
                j = idx[st:st + mb]

                s_b = s[j]
                a_b = a[j]
                adv_b = adv[j]
                ret_b = ret[j]
                old_logp_b = old_logp[j]

                logits = self.actor(s_b, train=True)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(a_b)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - old_logp_b)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                v_pred = self.critic(s_b, train=True).squeeze(1)
                value_loss = F.mse_loss(v_pred, ret_b)

                loss = policy_loss + self.value_coef * value_loss

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()

                if self.grad_clip and self.grad_clip > 0:
                    clip_grad_norm_(self.actor.parameters(), self.grad_clip)
                    clip_grad_norm_(self.critic.parameters(), self.grad_clip)

                self.actor_opt.step()
                self.critic_opt.step()

                total_loss += float(loss.detach().cpu().item())

        self.buffer.clear()
        return total_loss / max(1, self.ppo_epochs)

    def _ppo_update_global(self):
        if not self.global_critic or self.agents is None:
            return self._ppo_update_local()

        if self.rank != 0:
            return 0.0

        for ag in self.agents:
            if not ag.buffer.ready():
                return 0.0

        T = min(len(ag.buffer) for ag in self.agents)

        pad_dim = int(getattr(self, 'max_ob_length', 0) or 0)
        if pad_dim <= 0:
            pad_dim = max(int(getattr(ag, 'ob_length', 0)) for ag in self.agents)
            self.max_ob_length = pad_dim
            for ag in self.agents:
                ag.max_ob_length = pad_dim

        s_list = [self._pad_batch(np.asarray(ag.buffer.s[:T]), pad_dim) for ag in self.agents]
        sp_list = [self._pad_batch(np.asarray(ag.buffer.sp[:T]), pad_dim) for ag in self.agents]

        s_global_np = np.concatenate(s_list, axis=1)
        sp_global_np = np.concatenate(sp_list, axis=1)

        if s_global_np.shape[1] != int(getattr(self, 'global_state_dim', 0) or 0):
            self.global_state_dim = int(s_global_np.shape[1])
        if getattr(self.critic, 'fc1', None) is not None and self.critic.fc1.in_features != self.global_state_dim:
            self.critic = CriticNet(self.global_state_dim, self.hidden_dim).to(self.device)
            self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)

        s_global = torch.tensor(s_global_np, dtype=torch.float32, device=self.device)
        sp_global = torch.tensor(sp_global_np, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            v_all = self.critic(s_global, train=False).squeeze(1)
            vp_all = self.critic(sp_global, train=False).squeeze(1)

        s_local_all, a_all, old_logp_all, adv_all, ret_all = [], [], [], [], []
        for ag in self.agents:
            s_local = torch.tensor(np.asarray(ag.buffer.s[:T]), dtype=torch.float32, device=self.device)
            a = torch.tensor(np.asarray(ag.buffer.a[:T]), dtype=torch.int64, device=self.device)
            old_logp = torch.tensor(np.asarray(ag.buffer.old_logp[:T]), dtype=torch.float32, device=self.device)
            r = torch.tensor(np.asarray(ag.buffer.r[:T]), dtype=torch.float32, device=self.device)
            d = torch.tensor(np.asarray(ag.buffer.d[:T]), dtype=torch.float32, device=self.device)

            adv, ret = ag._compute_gae(r, d, v_all, vp_all)

            s_local_all.append(s_local)
            a_all.append(a)
            old_logp_all.append(old_logp)
            adv_all.append(adv.detach())
            ret_all.append(ret.detach())

        mb = max(1, min(self.batch_size, T))
        total_loss = 0.0

        for _ in range(self.ppo_epochs):
            idx = torch.randperm(T, device=self.device)
            for st in range(0, T, mb):
                j = idx[st:st + mb]

                s_global_b = s_global[j]
                v_pred_b = self.critic(s_global_b, train=True).squeeze(1)

                actor_losses = []
                critic_losses = []

                for k, ag in enumerate(self.agents):
                    s_b = s_local_all[k][j]
                    a_b = a_all[k][j]
                    old_logp_b = old_logp_all[k][j]
                    adv_b = adv_all[k][j]
                    ret_b = ret_all[k][j]

                    logits = ag.actor(s_b, train=True)
                    dist = Categorical(logits=logits)
                    new_logp = dist.log_prob(a_b)
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logp - old_logp_b)
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - ag.clip_range, 1.0 + ag.clip_range) * adv_b
                    actor_losses.append(-torch.min(surr1, surr2).mean() - ag.entropy_coef * entropy)

                    critic_losses.append(F.mse_loss(v_pred_b, ret_b))

                actor_loss = torch.stack(actor_losses).mean()
                critic_loss = torch.stack(critic_losses).mean()
                loss = actor_loss + self.value_coef * critic_loss

                for ag in self.agents:
                    ag.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)

                loss.backward()

                if self.grad_clip and self.grad_clip > 0:
                    clip_grad_norm_(self.critic.parameters(), self.grad_clip)
                    for ag in self.agents:
                        clip_grad_norm_(ag.actor.parameters(), ag.grad_clip)

                self.critic_opt.step()
                for ag in self.agents:
                    ag.actor_opt.step()

                total_loss += float(loss.detach().cpu().item())

        for ag in self.agents:
            ag.buffer.clear()

        return total_loss / max(1, self.ppo_epochs)

    def train(self):
        return float(self._ppo_update_global())

    def update_target_network(self):
        return

    def save_model(self, e):
        root = Registry.mapping['logger_mapping']['path'].path
        path = os.path.join(root, 'model')
        os.makedirs(path, exist_ok=True)
        model_name = os.path.join(path, f'{e}_{self.rank}.pt')
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "global_critic": self.global_critic,
                "phase": self.phase,
                "one_hot": self.one_hot,
                "ob_length": self.ob_length,
                "max_ob_length": self.max_ob_length,
            },
            model_name
        )

    def load_model(self, e):
        root = Registry.mapping['logger_mapping']['path'].path
        model_name = os.path.join(root, 'model', f'{e}_{self.rank}.pt')
        ckpt = torch.load(model_name, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "global_critic" in ckpt:
            self.global_critic = bool(ckpt["global_critic"])
        if "phase" in ckpt:
            self.phase = bool(ckpt["phase"])
        if "one_hot" in ckpt:
            self.one_hot = bool(ckpt["one_hot"])
        if "max_ob_length" in ckpt:
            self.max_ob_length = ckpt["max_ob_length"]

    def load_best_model(self):
        self.load_model(self.best_epoch)
