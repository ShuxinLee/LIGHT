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
        return self.out(x)  # logits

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


@Registry.register_model('smoke_screen_5_mappo_bs')
@Registry.register_model('smoke_screen_4_mappo')
@Registry.register_model('exp_screen_5_mappo_bs')
@Registry.register_model('exp_screen_4_mappo')
@Registry.register_model('mappo')
class MAPPOAgent(RLAgent):
    """
    MAPPO (discrete) compatible with your tsc_trainer.py:
      - get_action(), get_action_prob()
      - remember(... action_prob ...) uses prob to compute old_logp
      - train(): frequent calls, update only when rollout ready
      - link_agents(): centralized critic if global_critic=True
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
        self.phase_generator = IntersectionPhaseGenerator(self.world, self.inter, ["phase"],
                                                         targets=["cur_phase"], negative=False)

        self.reward_generator = CustomRewardGenerator(self.world, self.inter, scheme="scheme_a")

        # self.reward_generator = LaneVehicleGenerator(self.world, self.inter, ["lane_waiting_count"],
        #                                              in_only=True, average='all', negative=True)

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
        self.max_ob_length = None  # padding dim for heterogeneous intersections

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
        """Pad a batch on feature dim with zeros: (T, d) -> (T, target_dim)."""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        d = x.shape[1]
        if d == target_dim:
            return x
        if d > target_dim:
            # avoid crash if dim unexpectedly larger
            return x[:, :target_dim]
        pad = np.zeros((x.shape[0], target_dim - d), dtype=x.dtype)
        return np.concatenate([x, pad], axis=1)

    def link_agents(self, agents):
        """
        Called by trainer after all agents are created.

        For heterogeneous intersections:
          - Use max_ob_length across agents and pad each local feature before concatenation.
          - global_state_dim = n_agents * max_ob_length
        """
        self.agents = agents
        self.n_agents = len(agents)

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
        self.reward_generator = CustomRewardGenerator(self.world, self.inter, scheme="scheme_a")
        # self.reward_generator = LaneVehicleGenerator(self.world, self.inter, ["lane_waiting_count"],
        #                                              in_only=True, average='all', negative=True)
        self.action = 0
        self.last_action = 0
        # 不要在 reset() 里 clear buffer（否则每集决策数 < update_interval 时永远不更新）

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

        # ===== 关键修复：adv/ret 必须 detach（否则多次 backward 会报错）=====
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

        # ===== Build padded global state for heterogeneous intersections =====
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

        # Safety: ensure critic input dim matches
        if s_global_np.shape[1] != int(getattr(self, 'global_state_dim', 0) or 0):
            self.global_state_dim = int(s_global_np.shape[1])
        if getattr(self.critic, 'fc1', None) is not None and self.critic.fc1.in_features != self.global_state_dim:
            self.critic = CriticNet(self.global_state_dim, self.hidden_dim).to(self.device)
            self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)

        s_global = torch.tensor(s_global_np, dtype=torch.float32, device=self.device)
        sp_global = torch.tensor(sp_global_np, dtype=torch.float32, device=self.device)

        # ===== 关键修复：用 no_grad 计算 baseline/adv/ret；训练时按 batch 重新前向 critic =====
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
