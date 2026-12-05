# -*- coding: utf-8 -*-
"""
MADDPG (Discrete) for LibSignal TSC

- Multi-agent: one agent per intersection (as in MA2C).
- Centralized training with decentralized execution.
- Discrete action space (traffic signal phases):
    * Actor outputs logits over phases.
    * Training uses Gumbel-Softmax (straight-through) to backprop through discrete actions.

This implementation is designed to "drop in" with LibSignal's TSCTrainer:
  - get_ob(), get_phase(), get_reward()
  - sample(), get_action(), get_action_prob()
  - remember(...), train(), update_target_network()
  - save_model(), load_model(), load_best_model()
  - link_agents() (optional but recommended; enables centralized critic + shared replay)

Put this file at:  agent/maddpg.py
And ensure agent/__init__.py imports it so the Registry decorator executes:
  from .maddpg import MADDPGAgent
"""

from generator import CustomRewardGenerator
from . import RLAgent
from common.registry import Registry

import os
import numpy as np
import gym

import torch
from torch import nn
from torch.nn import functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_

from generator.lane_vehicle import LaneVehicleGenerator
from generator.intersection_phase import IntersectionPhaseGenerator
from agent import utils


def _get_param(mapping: dict, primary: str = "setting", fallback: str = None):
    if primary in mapping:
        return mapping[primary].param
    if fallback is not None and fallback in mapping:
        return mapping[fallback].param
    raise KeyError(f"Cannot find param key '{primary}' or '{fallback}' in mapping keys={list(mapping.keys())}")


def _soft_update(target: nn.Module, source: nn.Module, tau: float):
    tau = float(tau)
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def _hard_update(target: nn.Module, source: nn.Module):
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(sp.data)


class _LocalBuffer:
    """Temporary per-agent buffer to align transitions across agents before pushing to joint replay."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.s, self.a, self.r, self.d, self.sp = [], [], [], [], []

    def add(self, s, a, r, d, sp):
        self.s.append(s)
        self.a.append(a)
        self.r.append(r)
        self.d.append(d)
        self.sp.append(sp)

    def __len__(self):
        return len(self.s)

    def pop_n(self, n: int):
        n = int(n)
        n = min(n, len(self.s))
        s = self.s[:n]; a = self.a[:n]; r = self.r[:n]; d = self.d[:n]; sp = self.sp[:n]
        self.s = self.s[n:]; self.a = self.a[n:]; self.r = self.r[n:]; self.d = self.d[n:]; self.sp = self.sp[n:]
        return s, a, r, d, sp


class _JointReplayBuffer:
    """
    Joint replay buffer storing (S_global, A_global_onehot, R_vec, S'_global, done).
    S_global: (global_obs_dim,)
    A_global: (global_act_dim,)
    R_vec: (n_agents,)
    """
    def __init__(self, capacity: int, global_obs_dim: int, global_act_dim: int, n_agents: int):
        self.capacity = int(capacity)
        self.global_obs_dim = int(global_obs_dim)
        self.global_act_dim = int(global_act_dim)
        self.n_agents = int(n_agents)

        self.s = np.zeros((self.capacity, self.global_obs_dim), dtype=np.float32)
        self.a = np.zeros((self.capacity, self.global_act_dim), dtype=np.float32)
        self.r = np.zeros((self.capacity, self.n_agents), dtype=np.float32)
        self.sp = np.zeros((self.capacity, self.global_obs_dim), dtype=np.float32)
        self.d = np.zeros((self.capacity, 1), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(self, s, a, r_vec, sp, done):
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r_vec
        self.sp[i] = sp
        self.d[i] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        bs = int(batch_size)
        idx = np.random.randint(0, self.size, size=bs)
        return self.s[idx], self.a[idx], self.r[idx], self.sp[idx], self.d[idx]

    def __len__(self):
        return int(self.size)


class ActorNet(nn.Module):
    """Policy network producing logits over discrete phases."""
    def __init__(self, input_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)  # logits


class CriticNet(nn.Module):
    """Centralized Q(s_global, a_global) -> scalar."""
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


@Registry.register_model('maddpg')
class MADDPGAgent(RLAgent):
    """
    Discrete MADDPG.

    Notes:
      - Use link_agents() to enable centralized critics + shared joint replay buffer.
      - Supports heterogeneous intersections by padding:
          max_ob_length = max(ob_length)
          max_action_dim = max(action_space.n)
    """

    def __init__(self, world, rank):
        super().__init__(world, world.intersection_ids[rank])

        self.world = world
        self.rank = rank
        self.sub_agents = 1

        model_param = _get_param(Registry.mapping['model_mapping'], primary="setting", fallback="model_setting")
        trainer_param = _get_param(Registry.mapping['trainer_mapping'], primary="setting", fallback="trainer_setting")

        # optional phase features
        self.phase = bool(model_param.get('phase', True))
        self.one_hot = bool(model_param.get('one_hot', True))

        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        # configurable state features (recommended for DDPG stability in SUMO)
        self.state_fns = model_param.get('state_fns', ['lane_waiting_count', 'lane_delay'])
        self.state_in_only = bool(model_param.get('state_in_only', True))
        self.state_average = model_param.get('state_average', None)

        self.ob_generator = LaneVehicleGenerator(self.world, self.inter, self.state_fns, in_only=self.state_in_only, average=self.state_average)
        self.phase_generator = IntersectionPhaseGenerator(self.world, self.inter, ["phase"],
                                                         targets=["cur_phase"], negative=False)
        self.reward_generator = CustomRewardGenerator(self.world, self.inter, scheme="scheme_a")

        self.action_space = gym.spaces.Discrete(len(self.inter.phases))

        if self.phase:
            if self.one_hot:
                self.ob_length = self.ob_generator.ob_length + self.action_space.n
            else:
                self.ob_length = self.ob_generator.ob_length + 1
        else:
            self.ob_length = self.ob_generator.ob_length

        # ===== hyperparams =====
        self.gamma = float(model_param.get('gamma', 0.99))

        self.lr_actor = float(model_param.get('learning_rate_actor', model_param.get('learning_rate', 5e-4)))
        self.lr_critic = float(model_param.get('learning_rate_critic', model_param.get('learning_rate', 1e-3)))

        self.hidden_dim = int(model_param.get('hidden_dim', 256))
        self.batch_size = int(model_param.get('batch_size', 256))

        self.grad_clip = float(model_param.get('grad_clip', 0.5))
        self.tau = float(model_param.get('tau', 0.01))  # soft update factor

        self.update_interval = int(model_param.get('update_interval', trainer_param.get('buffer_size', 1024)))
        self.updates_per_train = int(model_param.get('updates_per_train', 1))

        self.replay_size = int(model_param.get('replay_size', 50000))

        self.gumbel_tau = float(model_param.get('gumbel_tau', 1.0))

        self.epsilon = float(model_param.get('epsilon', 0.3))
        self.epsilon_decay = float(model_param.get('epsilon_decay', 0.995))
        self.epsilon_min = float(model_param.get('epsilon_min', 0.05))

        self.reward_scale = float(model_param.get('reward_scale', 1.0))
        self.stay_bonus = float(model_param.get('stay_bonus', 0.0))

        self.global_critic = bool(model_param.get('global_critic', True))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ===== nets (actor is always local) =====
        self.actor = ActorNet(self.ob_length, self.action_space.n, self.hidden_dim).to(self.device)
        self.target_actor = ActorNet(self.ob_length, self.action_space.n, self.hidden_dim).to(self.device)
        _hard_update(self.target_actor, self.actor)

        # critic will be (re)built in link_agents() when centralized dims are known
        local_critic_in = self.ob_length + self.action_space.n
        self.critic = CriticNet(local_critic_in, self.hidden_dim).to(self.device)
        self.target_critic = CriticNet(local_critic_in, self.hidden_dim).to(self.device)
        _hard_update(self.target_critic, self.critic)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.lr_actor, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.lr_critic, eps=1e-7)

        # ===== buffers =====
        self.local_buffer = _LocalBuffer()
        self.joint_replay = None  # created by agent0 in link_agents()

        # ===== for padding / centralized =====
        self.agents = None
        self.n_agents = None
        self.max_ob_length = None
        self.max_action_dim = None
        self.global_obs_dim = None
        self.global_act_dim = None

        self.action = 0
        self.last_action = 0
        self.best_epoch = 0

    @staticmethod
    def _pad_batch(x: np.ndarray, target_dim: int) -> np.ndarray:
        """Pad a batch on feature dim with zeros: (T, d) -> (T, target_dim)."""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        d = x.shape[1]
        if d == target_dim:
            return x
        if d > target_dim:
            return x[:, :target_dim]
        pad = np.zeros((x.shape[0], target_dim - d), dtype=x.dtype)
        return np.concatenate([x, pad], axis=1)

    @staticmethod
    def _pad_onehot(x: np.ndarray, target_dim: int) -> np.ndarray:
        """Pad one-hot vectors to target_dim."""
        return MADDPGAgent._pad_batch(x, target_dim)

    def link_agents(self, agents):
        """
        Called by trainer after all agents are created.

        Build padding sizes and (if enabled) centralized critics for *this* agent.
        Agent 0 additionally creates a shared joint replay buffer.

        This function is safe to be called once per agent (as in tsc_trainer.py).
        """
        self.agents = agents
        self.n_agents = len(agents)

        # padding sizes for heterogeneous intersections
        self.max_ob_length = max(int(getattr(ag, 'ob_length', 0)) for ag in agents)
        self.max_action_dim = max(int(getattr(ag.action_space, 'n', 0)) for ag in agents)

        # broadcast shared sizes/pointers (same style as MA2C in this project)
        for ag in agents:
            ag.max_ob_length = self.max_ob_length
            ag.max_action_dim = self.max_action_dim
            ag.n_agents = self.n_agents
            ag.agents = agents

        self.global_obs_dim = self.n_agents * self.max_ob_length
        self.global_act_dim = self.n_agents * self.max_action_dim

        # build centralized critic for THIS agent only
        if self.global_critic:
            critic_in_dim = self.global_obs_dim + self.global_act_dim
            self.critic = CriticNet(critic_in_dim, self.hidden_dim).to(self.device)
            self.target_critic = CriticNet(critic_in_dim, self.hidden_dim).to(self.device)
            _hard_update(self.target_critic, self.critic)
            self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.lr_critic, eps=1e-7)

        # shared replay buffer: create once on agent0, then share reference
        if agents[0].joint_replay is None and self.rank == 0:
            joint = _JointReplayBuffer(self.replay_size, self.global_obs_dim, self.global_act_dim, self.n_agents)
            agents[0].joint_replay = joint
            for ag in agents:
                ag.joint_replay = joint
        else:
            # agent0 may not be linked yet (if trainer changes call order); handle gracefully
            self.joint_replay = agents[0].joint_replay

    def reset(self):
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        self.ob_generator = LaneVehicleGenerator(self.world, self.inter, self.state_fns, in_only=self.state_in_only, average=self.state_average)
        self.phase_generator = IntersectionPhaseGenerator(self.world, self.inter, ["phase"],
                                                         targets=["cur_phase"], negative=False)
        self.reward_generator = CustomRewardGenerator(self.world, self.inter, scheme="scheme_a")
        self.action = 0
        self.last_action = 0

    def get_ob(self):
        return np.array([self.ob_generator.generate()], dtype=np.float32)

    def get_phase(self):
        phase = [self.phase_generator.generate()]
        return np.concatenate(phase, dtype=np.int8)

    def get_reward(self):
        rewards = [self.reward_generator.generate()]
        rewards = np.squeeze(np.array(rewards))
        rewards = rewards + (self.action == self.last_action) * self.stay_bonus
        if isinstance(rewards, np.float64):
            rewards = np.array(rewards, dtype=np.float64)[np.newaxis]
        self.last_action = self.action
        return rewards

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

    def get_action_prob(self, ob, phase):
        feature = self._build_feature(ob, phase)
        s = torch.tensor(feature, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.actor(s)
            prob = F.softmax(logits, dim=1)
        return prob.detach().cpu()

    def get_action(self, ob, phase, test=False):
        feature = self._build_feature(ob, phase)
        s = torch.tensor(feature, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            logits = self.actor(s)
            prob = F.softmax(logits, dim=1).cpu().numpy().reshape(-1)

        if test:
            act = int(np.argmax(prob))
        else:
            # epsilon-greedy: random phase with prob epsilon, else sample from policy distribution
            if np.random.rand() < self.epsilon:
                act = int(np.random.randint(0, self.action_space.n))
            else:
                act = int(np.random.choice(self.action_space.n, p=prob))

        a_np = np.array([act], dtype=np.int64)
        self.last_action = self.action
        self.action = a_np
        return a_np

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

        self.local_buffer.add(
            s=np.squeeze(s, axis=0),
            a=a,
            r=r,
            d=d,
            sp=np.squeeze(sp, axis=0),
        )

    def _maybe_push_to_joint_replay(self):
        """Agent0: when all agents have enough aligned transitions, push into joint replay."""
        if self.rank != 0 or self.agents is None or self.joint_replay is None:
            return 0

        # need enough transitions on ALL agents to keep alignment
        if any(len(ag.local_buffer) < self.update_interval for ag in self.agents):
            return 0

        T = self.update_interval

        pad_obs = int(self.max_ob_length or max(ag.ob_length for ag in self.agents))
        pad_act = int(self.max_action_dim or max(ag.action_space.n for ag in self.agents))

        # pop aligned chunks
        chunks = [ag.local_buffer.pop_n(T) for ag in self.agents]
        s_list = [np.asarray(c[0], dtype=np.float32) for c in chunks]
        a_list = [np.asarray(c[1], dtype=np.int64) for c in chunks]
        r_list = [np.asarray(c[2], dtype=np.float32) for c in chunks]
        d_list = [np.asarray(c[3], dtype=np.float32) for c in chunks]
        sp_list = [np.asarray(c[4], dtype=np.float32) for c in chunks]

        # pad and concat global obs
        s_pad = [self._pad_batch(s_list[i], pad_obs) for i in range(self.n_agents)]
        sp_pad = [self._pad_batch(sp_list[i], pad_obs) for i in range(self.n_agents)]
        s_global = np.concatenate(s_pad, axis=1)
        sp_global = np.concatenate(sp_pad, axis=1)

        # one-hot actions (pad to pad_act)
        a_onehots = []
        for i, ag in enumerate(self.agents):
            ai = a_list[i].reshape(-1)
            one = np.eye(ag.action_space.n, dtype=np.float32)[ai]
            a_onehots.append(self._pad_onehot(one, pad_act))
        a_global = np.concatenate(a_onehots, axis=1)

        # reward vector (T, n_agents)
        r_vec = np.stack([r_list[i].reshape(-1) for i in range(self.n_agents)], axis=1)

        # done: if any agent done (usually False in TSCEnv)
        done_any = (np.stack([d_list[i].reshape(-1) for i in range(self.n_agents)], axis=1).max(axis=1) > 0).astype(np.float32)

        # push each transition
        for t in range(T):
            self.joint_replay.add(
                s=s_global[t],
                a=a_global[t],
                r_vec=r_vec[t],
                sp=sp_global[t],
                done=bool(done_any[t]),
            )
        return T

    def _split_local_obs(self, global_obs: torch.Tensor, agent_idx: int) -> torch.Tensor:
        """Slice padded local obs from global_obs and then crop to agent ob_length."""
        pad_obs = int(self.max_ob_length)
        st = agent_idx * pad_obs
        ed = st + pad_obs
        x = global_obs[:, st:ed]
        ob_len = int(self.agents[agent_idx].ob_length)
        return x[:, :ob_len]

    def _gumbel_onehot(self, logits: torch.Tensor, action_dim: int, hard: bool = True) -> torch.Tensor:
        """
        Straight-through Gumbel-Softmax one-hot (B, action_dim).
        """
        y = F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=hard, dim=1)
        # y is already action_dim, keep it
        return y

    def _pad_action_tensor(self, a: torch.Tensor, target_dim: int) -> torch.Tensor:
        if a.shape[1] == target_dim:
            return a
        if a.shape[1] > target_dim:
            return a[:, :target_dim]
        pad = torch.zeros((a.shape[0], target_dim - a.shape[1]), dtype=a.dtype, device=a.device)
        return torch.cat([a, pad], dim=1)

    def _build_global_action_from_actors(self, global_obs: torch.Tensor, detach_others: bool, focus_idx: int = -1):
        """
        Build padded concatenated one-hot actions for all agents from their current actors.
        If detach_others=True, only the focus_idx branch keeps gradients.
        """
        pad_act = int(self.max_action_dim)
        onehots = []
        for j, ag in enumerate(self.agents):
            local_obs = self._split_local_obs(global_obs, j)
            logits = ag.actor(local_obs)
            oh = self._gumbel_onehot(logits, ag.action_space.n, hard=False)
            oh = self._pad_action_tensor(oh, pad_act)
            if detach_others and (j != focus_idx):
                oh = oh.detach()
            onehots.append(oh)
        return torch.cat(onehots, dim=1)

    def _train_global(self):
        if self.agents is None or self.joint_replay is None or not self.global_critic:
            return self._train_local()

        if self.rank != 0:
            return 0.0

        pushed = self._maybe_push_to_joint_replay()

        # need enough samples to train
        if len(self.joint_replay) < max(self.batch_size, 1):
            return 0.0

        total_loss = 0.0

        for _ in range(max(1, self.updates_per_train)):
            s_np, a_np, r_np, sp_np, d_np = self.joint_replay.sample(self.batch_size)

            s = torch.tensor(s_np, dtype=torch.float32, device=self.device)
            a = torch.tensor(a_np, dtype=torch.float32, device=self.device)
            r = torch.tensor(r_np, dtype=torch.float32, device=self.device)  # (B, n_agents)
            sp = torch.tensor(sp_np, dtype=torch.float32, device=self.device)
            d = torch.tensor(d_np, dtype=torch.float32, device=self.device)  # (B, 1)

            # ===== Critic update (each agent separately) =====
            with torch.no_grad():
                # next actions from target actors
                a_next = []
                pad_act = int(self.max_action_dim)
                for j, ag in enumerate(self.agents):
                    local_sp = self._split_local_obs(sp, j)
                    logits_tp = ag.target_actor(local_sp)
                    oh = F.gumbel_softmax(logits_tp, tau=self.gumbel_tau, hard=False, dim=1)
                    oh = self._pad_action_tensor(oh, pad_act)
                    a_next.append(oh)
                a_next = torch.cat(a_next, dim=1)
                sa_next = torch.cat([sp, a_next], dim=1)

            critic_losses = []
            for i, ag in enumerate(self.agents):
                # target Q
                with torch.no_grad():
                    q_tp = ag.target_critic(sa_next).squeeze(1)
                    y = r[:, i] + self.gamma * (1.0 - d.squeeze(1)) * q_tp

                sa = torch.cat([s, a], dim=1)
                q = ag.critic(sa).squeeze(1)
                critic_loss = F.mse_loss(q, y)

                ag.critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                if ag.grad_clip and ag.grad_clip > 0:
                    clip_grad_norm_(ag.critic.parameters(), ag.grad_clip)
                ag.critic_opt.step()

                critic_losses.append(critic_loss.detach())

            # ===== Actor update (each agent separately) =====
            actor_losses = []
            for i, ag in enumerate(self.agents):
                # build global action from current actors; only agent i keeps grads
                a_pred = self._build_global_action_from_actors(s, detach_others=True, focus_idx=i)
                sa_pred = torch.cat([s, a_pred], dim=1)

                actor_loss = -ag.critic(sa_pred).mean()

                ag.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                if ag.grad_clip and ag.grad_clip > 0:
                    clip_grad_norm_(ag.actor.parameters(), ag.grad_clip)
                ag.actor_opt.step()

                actor_losses.append(actor_loss.detach())

            # ===== soft update targets =====
            for ag in self.agents:
                _soft_update(ag.target_actor, ag.actor, ag.tau)
                _soft_update(ag.target_critic, ag.critic, ag.tau)

            # epsilon decay (shared schedule; do it on agent0 only)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            for ag in self.agents:
                ag.epsilon = self.epsilon

            total_loss += float(torch.stack(critic_losses).mean().cpu().item()) + float(torch.stack(actor_losses).mean().cpu().item())

        return total_loss / max(1, self.updates_per_train)

    def _train_local(self):
        """
        Fallback training without centralized critic (not recommended for MADDPG).
        Uses a local critic Q(s, onehot(a)). Still works if you forget to call link_agents().
        """
        # push local transitions into a tiny local replay (reuse joint replay structure with n_agents=1)
        if self.joint_replay is None:
            # local dims
            local_obs_dim = int(self.ob_length)
            local_act_dim = int(self.action_space.n)
            self.joint_replay = _JointReplayBuffer(self.replay_size, local_obs_dim, local_act_dim, 1)

        # move some transitions in
        if len(self.local_buffer) >= self.update_interval:
            s_list, a_list, r_list, d_list, sp_list = self.local_buffer.pop_n(self.update_interval)
            s_arr = np.asarray(s_list, dtype=np.float32)
            sp_arr = np.asarray(sp_list, dtype=np.float32)
            a_idx = np.asarray(a_list, dtype=np.int64).reshape(-1)
            a_one = np.eye(self.action_space.n, dtype=np.float32)[a_idx]
            r_vec = np.asarray(r_list, dtype=np.float32).reshape(-1, 1)
            d_any = np.asarray(d_list, dtype=np.float32).reshape(-1, 1)
            for t in range(s_arr.shape[0]):
                self.joint_replay.add(s_arr[t], a_one[t], r_vec[t], sp_arr[t], bool(d_any[t]))

        if len(self.joint_replay) < max(self.batch_size, 1):
            return 0.0

        s_np, a_np, r_np, sp_np, d_np = self.joint_replay.sample(self.batch_size)
        s = torch.tensor(s_np, dtype=torch.float32, device=self.device)
        a = torch.tensor(a_np, dtype=torch.float32, device=self.device)
        r = torch.tensor(r_np, dtype=torch.float32, device=self.device).squeeze(1)
        sp = torch.tensor(sp_np, dtype=torch.float32, device=self.device)
        d = torch.tensor(d_np, dtype=torch.float32, device=self.device).squeeze(1)

        with torch.no_grad():
            logits_tp = self.target_actor(sp)
            a_next = F.gumbel_softmax(logits_tp, tau=self.gumbel_tau, hard=False, dim=1)
            sa_next = torch.cat([sp, a_next], dim=1)
            q_tp = self.target_critic(sa_next).squeeze(1)
            y = r + self.gamma * (1.0 - d) * q_tp

        sa = torch.cat([s, a], dim=1)
        q = self.critic(sa).squeeze(1)
        critic_loss = F.mse_loss(q, y)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if self.grad_clip and self.grad_clip > 0:
            clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_opt.step()

        logits = self.actor(s)
        a_pred = F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=False, dim=1)
        sa_pred = torch.cat([s, a_pred], dim=1)
        actor_loss = -self.critic(sa_pred).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        if self.grad_clip and self.grad_clip > 0:
            clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.actor_opt.step()

        _soft_update(self.target_actor, self.actor, self.tau)
        _soft_update(self.target_critic, self.critic, self.tau)

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return float(critic_loss.detach().cpu().item() + actor_loss.detach().cpu().item())

    def train(self):
        if self.global_critic:
            return float(self._train_global())
        return float(self._train_local())

    def update_target_network(self):
        """
        Trainer calls this periodically. For MADDPG we already do soft updates after training.
        We keep this as a no-op or an extra soft-update (safe).
        """
        if self.global_critic and self.agents is not None:
            if self.rank != 0:
                return
            for ag in self.agents:
                _soft_update(ag.target_actor, ag.actor, ag.tau)
                _soft_update(ag.target_critic, ag.critic, ag.tau)
        else:
            _soft_update(self.target_actor, self.actor, self.tau)
            _soft_update(self.target_critic, self.critic, self.tau)

    def save_model(self, e):
        root = Registry.mapping['logger_mapping']['path'].path
        path = os.path.join(root, 'model')
        os.makedirs(path, exist_ok=True)
        model_name = os.path.join(path, f'{e}_{self.rank}.pt')
        torch.save(
            {
                'actor': self.actor.state_dict(),
                'critic': self.critic.state_dict(),
                'target_actor': self.target_actor.state_dict(),
                'target_critic': self.target_critic.state_dict(),
                'epsilon': float(self.epsilon),
                'phase': bool(self.phase),
                'one_hot': bool(self.one_hot),
                'ob_length': int(self.ob_length),
                'max_ob_length': self.max_ob_length,
                'max_action_dim': self.max_action_dim,
                'global_critic': bool(self.global_critic),
            },
            model_name
        )

    def load_model(self, e):
        root = Registry.mapping['logger_mapping']['path'].path
        model_name = os.path.join(root, 'model', f'{e}_{self.rank}.pt')
        ckpt = torch.load(model_name, map_location=self.device)

        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        if 'target_actor' in ckpt:
            self.target_actor.load_state_dict(ckpt['target_actor'])
        else:
            _hard_update(self.target_actor, self.actor)
        if 'target_critic' in ckpt:
            self.target_critic.load_state_dict(ckpt['target_critic'])
        else:
            _hard_update(self.target_critic, self.critic)

        if 'epsilon' in ckpt:
            self.epsilon = float(ckpt['epsilon'])
        if 'phase' in ckpt:
            self.phase = bool(ckpt['phase'])
        if 'one_hot' in ckpt:
            self.one_hot = bool(ckpt['one_hot'])
        if 'max_ob_length' in ckpt:
            self.max_ob_length = ckpt['max_ob_length']
        if 'max_action_dim' in ckpt:
            self.max_action_dim = ckpt['max_action_dim']
        if 'global_critic' in ckpt:
            self.global_critic = bool(ckpt['global_critic'])

    def load_best_model(self):
        self.load_model(self.best_epoch)
