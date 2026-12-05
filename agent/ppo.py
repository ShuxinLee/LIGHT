import os
import numpy as np
import gym

import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from torch.distributions import Categorical

from . import RLAgent
from common.registry import Registry
from agent import utils

from generator import LaneVehicleGenerator, IntersectionPhaseGenerator, CustomRewardGenerator


def _get_param(mapping: dict, primary: str = "setting", fallback: str = None):
    if primary in mapping:
        return mapping[primary].param
    if fallback is not None and fallback in mapping:
        return mapping[fallback].param
    raise KeyError(f"Cannot find param key '{primary}' or '{fallback}' in mapping keys={list(mapping.keys())}")


class _RolloutBuffer:
    """On-policy buffer for PPO."""
    def __init__(self, max_size: int):
        self.max_size = int(max_size)
        self.clear()

    def clear(self):
        self.s = []         # state feature [D]
        self.a = []         # action int
        self.old_logp = []  # float
        self.r = []         # reward float
        self.d = []         # done bool
        self.sp = []        # next state feature [D]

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


class PPOActor(nn.Module):
    """Policy network for discrete actions: output logits."""
    def __init__(self, input_dim: int, act_dim: int, hidden1=128, hidden2=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, act_dim)

    def _forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

    def forward(self, x, train=True):
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


class PPOCritic(nn.Module):
    """Value network: V(s)."""
    def __init__(self, input_dim: int, hidden1=128, hidden2=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, 1)

    def _forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

    def forward(self, x, train=True):
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


# 7G sensitivity config aliases. These only route experiment-specific YAML names
# to the existing PPO implementation; PPO objective/action/reward logic is unchanged.
@Registry.register_model('exp_7g_behavior_smoke_spatially_heterogeneous_dbh_drl_ppo')
@Registry.register_model('exp_7g_behavior_smoke_spatially_heterogeneous_ppo')
@Registry.register_model('exp_7g_behavior_smoke_aggressive_dominant_dbh_drl_ppo')
@Registry.register_model('exp_7g_behavior_smoke_aggressive_dominant_ppo')
@Registry.register_model('exp_7g_behavior_smoke_balanced_high_entropy_dbh_drl_ppo')
@Registry.register_model('exp_7g_behavior_smoke_balanced_high_entropy_ppo')
@Registry.register_model('exp_7g_behavior_smoke_calm_dominant_dbh_drl_ppo')
@Registry.register_model('exp_7g_behavior_smoke_calm_dominant_ppo')
@Registry.register_model('exp_7g_behavior_200ep_spatially_heterogeneous_dbh_drl_ppo')
@Registry.register_model('exp_7g_behavior_200ep_spatially_heterogeneous_ppo')
@Registry.register_model('exp_7g_behavior_200ep_aggressive_dominant_dbh_drl_ppo')
@Registry.register_model('exp_7g_behavior_200ep_aggressive_dominant_ppo')
@Registry.register_model('exp_7g_behavior_200ep_balanced_high_entropy_dbh_drl_ppo')
@Registry.register_model('exp_7g_behavior_200ep_balanced_high_entropy_ppo')
@Registry.register_model('exp_7g_behavior_200ep_calm_dominant_dbh_drl_ppo')
@Registry.register_model('exp_7g_behavior_200ep_calm_dominant_ppo')
@Registry.register_model('exp_7g_demand_200ep_demand_14_dbh_drl_ppo')
@Registry.register_model('exp_7g_demand_200ep_demand_14_ppo')
@Registry.register_model('exp_7g_demand_200ep_demand_12_dbh_drl_ppo')
@Registry.register_model('exp_7g_demand_200ep_demand_12_ppo')
@Registry.register_model('exp_7g_demand_200ep_demand_08_dbh_drl_ppo')
@Registry.register_model('exp_7g_demand_200ep_demand_08_ppo')
@Registry.register_model('exp_7g_coverage_coverage_100_dbh_drl_ppo_smoke')
@Registry.register_model('exp_7g_coverage_coverage_100_ppo_smoke')
@Registry.register_model('exp_7g_coverage_coverage_75_dbh_drl_ppo_smoke')
@Registry.register_model('exp_7g_coverage_coverage_75_ppo_smoke')
@Registry.register_model('exp_7g_coverage_coverage_50_dbh_drl_ppo_smoke')
@Registry.register_model('exp_7g_coverage_coverage_50_ppo_smoke')
@Registry.register_model('exp_7g_coverage_coverage_25_dbh_drl_ppo_smoke')
@Registry.register_model('exp_7g_coverage_coverage_25_ppo_smoke')
@Registry.register_model('exp_7g_coverage_coverage_100_dbh_drl_ppo')
@Registry.register_model('exp_7g_coverage_coverage_100_ppo')
@Registry.register_model('exp_7g_coverage_coverage_75_dbh_drl_ppo')
@Registry.register_model('exp_7g_coverage_coverage_75_ppo')
@Registry.register_model('exp_7g_coverage_coverage_50_dbh_drl_ppo')
@Registry.register_model('exp_7g_coverage_coverage_50_ppo')
@Registry.register_model('exp_7g_coverage_coverage_25_dbh_drl_ppo')
@Registry.register_model('exp_7g_coverage_coverage_25_ppo')
@Registry.register_model('exp_7g_demand_demand_14_dbh_drl_ppo_smoke')
@Registry.register_model('exp_7g_demand_demand_14_ppo_smoke')
@Registry.register_model('exp_7g_demand_demand_12_dbh_drl_ppo_smoke')
@Registry.register_model('exp_7g_demand_demand_12_ppo_smoke')
@Registry.register_model('exp_7g_demand_demand_10_dbh_drl_ppo_smoke')
@Registry.register_model('exp_7g_demand_demand_10_ppo_smoke')
@Registry.register_model('exp_7g_demand_demand_08_dbh_drl_ppo_smoke')
@Registry.register_model('exp_7g_demand_demand_08_ppo_smoke')
@Registry.register_model('exp_7g_demand_demand_14_dbh_drl_ppo')
@Registry.register_model('exp_7g_demand_demand_14_ppo')
@Registry.register_model('exp_7g_demand_demand_12_dbh_drl_ppo')
@Registry.register_model('exp_7g_demand_demand_12_ppo')
@Registry.register_model('exp_7g_demand_demand_10_dbh_drl_ppo')
@Registry.register_model('exp_7g_demand_demand_10_ppo')
@Registry.register_model('exp_7g_demand_demand_08_dbh_drl_ppo')
@Registry.register_model('exp_7g_demand_demand_08_ppo')
@Registry.register_model('smoke_screen_3_ppo_bs')
@Registry.register_model('smoke_screen_2_ppo')
@Registry.register_model('smoke_redesign_01_ppo_lc')
@Registry.register_model('exp_redesign_01_ppo_lc')
@Registry.register_model('smoke_redesign_h5_ppo_lc')
@Registry.register_model('exp_redesign_h5_ppo_lc')
@Registry.register_model('confirm_redesign_h5_ppo_lc')
@Registry.register_model('smoke_redesign_h4_ppo_lc')
@Registry.register_model('exp_redesign_h4_ppo_lc')
@Registry.register_model('confirm_redesign_h4_ppo_lc')
@Registry.register_model('smoke_bg_02_ppo_concat_bs_200ep')
@Registry.register_model('smoke_bg_01_ppo_base_200ep')
@Registry.register_model('exp_bg_02_ppo_concat_bs_200ep')
@Registry.register_model('exp_bg_01_ppo_base_200ep')
@Registry.register_model('smoke_bcg_02_ppo_concat_bs')
@Registry.register_model('smoke_bcg_01_ppo_base')
@Registry.register_model('exp_bcg_02_ppo_concat_bs')
@Registry.register_model('exp_bcg_01_ppo_base')
@Registry.register_model('exp_ppo_base_200ep')
@Registry.register_model('exp_top_200ep_4_ppo_bs')
@Registry.register_model('exp_screen_3_ppo_bs')
@Registry.register_model('exp_screen_2_ppo')
@Registry.register_model('ppo')
class PPOAgent(RLAgent):
    """
    PPO (discrete) compatible with your tsc_trainer.py interface:
      - get_action()
      - get_action_prob()
      - remember(last_obs, last_phase, action, action_prob, reward, obs, cur_phase, done, key)
      - train(): called frequently by trainer; update only when buffer is ready
      - update_target_network(): no-op
    """

    def __init__(self, world, rank):
        super().__init__(world, world.intersection_ids[rank])

        self.world = world
        self.rank = rank
        self.sub_agents = 1

        # ---- IMPORTANT: your project stores phase/one_hot in model setting (base.yml) ----
        model_param = _get_param(Registry.mapping['model_mapping'], primary="setting", fallback="model_setting")
        trainer_param = _get_param(Registry.mapping['trainer_mapping'], primary="setting", fallback="trainer_setting")

        self.phase = bool(model_param.get('phase', False))
        self.one_hot = bool(model_param.get('one_hot', True))

        # ---- generators (same style as your other agents) ----
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]

        self.ob_generator = LaneVehicleGenerator(self.world, self.inter, ['lane_count'], in_only=True, average=None)
        self.phase_generator = IntersectionPhaseGenerator(self.world, self.inter, ["phase"],
                                                          targets=["cur_phase"], negative=False)
        self.reward_generator = CustomRewardGenerator(self.world, self.inter, scheme="scheme_a")
        # self.reward_generator = LaneVehicleGenerator(self.world, self.inter, ["lane_waiting_count"],
        #                                              in_only=True, average='all', negative=True)

        self.action_space = gym.spaces.Discrete(len(self.inter.phases))

        # ---- obs length ----
        if self.phase:
            if self.one_hot:
                self.ob_length = self.ob_generator.ob_length + self.action_space.n
            else:
                self.ob_length = self.ob_generator.ob_length + 1
        else:
            self.ob_length = self.ob_generator.ob_length

        # ---- device ----
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- PPO hyperparameters (read from model section; fallback defaults) ----
        self.learning_rate = float(model_param.get('learning_rate', 3e-4))
        self.gamma = float(model_param.get('gamma', 0.99))
        self.gae_lambda = float(model_param.get('gae_lambda', 0.95))

        self.clip_range = float(model_param.get('clip_range', 0.2))
        self.ppo_epochs = int(model_param.get('ppo_epochs', 4))
        self.batch_size = int(model_param.get('batch_size', 64))

        self.entropy_coef = float(model_param.get('entropy_coef', 0.01))
        self.value_coef = float(model_param.get('value_coef', 0.5))
        self.grad_clip = float(model_param.get('grad_clip', 0.5))

        # rollout length (on-policy)
        self.update_interval = int(model_param.get('update_interval', trainer_param.get('buffer_size', 1024)))

        # reward scaling/shaping (optional)
        self.reward_scale = float(model_param.get('reward_scale', 1.0))
        self.stay_bonus = float(model_param.get('stay_bonus', 0.0))
        self.action = 0
        self.last_action = 0

        # optional epsilon exploration (for compatibility; trainer also random-samples before learning_start)
        self.epsilon = float(model_param.get('epsilon', 0.0))
        self.epsilon_decay = float(model_param.get('epsilon_decay', 1.0))
        self.epsilon_min = float(model_param.get('epsilon_min', 0.0))

        # network widths
        hidden1 = int(model_param.get('hidden1', model_param.get('hidden_dim', 128)))
        hidden2 = int(model_param.get('hidden2', model_param.get('hidden_dim', 128)))

        # ---- networks ----
        self.actor = PPOActor(self.ob_length, self.action_space.n, hidden1, hidden2).to(self.device)
        self.critic = PPOCritic(self.ob_length, hidden1, hidden2).to(self.device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)

        self.buffer = _RolloutBuffer(self.update_interval)
        self.best_epoch = 0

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
        # self.buffer.clear()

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
        if (not test) and (self.epsilon > 0.0) and (np.random.rand() < self.epsilon):
            a = self.sample()
            self.last_action = self.action
            self.action = a
            return a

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
        """
        Required by your trainer.
        Return: torch.Tensor on CPU with shape [1, action_dim]
        """
        feature = self._build_feature(ob, phase)
        s = torch.tensor(feature, dtype=torch.float32, device=self.device)
        logits = self.actor(s, train=False)
        prob = F.softmax(logits, dim=1)
        return prob.detach().cpu()

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards, obs, cur_phase, done, key):
        """
        Must match your trainer's signature exactly.
        actions_prob is used to compute old_logp for PPO ratio.
        """
        s = self._build_feature(last_obs, last_phase)
        sp = self._build_feature(obs, cur_phase)

        # action -> int
        if isinstance(actions, np.ndarray):
            a = int(np.reshape(actions, (-1,))[0])
        else:
            a = int(actions)

        # reward -> float
        if isinstance(rewards, np.ndarray):
            r = float(np.reshape(rewards, (-1,))[0])
        else:
            r = float(rewards)
        r *= self.reward_scale

        d = bool(done)

        # actions_prob can be torch.Tensor([1,A]) or numpy-like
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

    def train(self):
        """
        Trainer calls frequently; update only when rollout buffer is ready.
        Return a scalar loss for logging.
        """
        if not self.buffer.ready():
            return 0.0

        # decay epsilon (optional)
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        s = torch.tensor(np.asarray(self.buffer.s), dtype=torch.float32, device=self.device)       # [T,D]
        sp = torch.tensor(np.asarray(self.buffer.sp), dtype=torch.float32, device=self.device)     # [T,D]
        a = torch.tensor(np.asarray(self.buffer.a), dtype=torch.int64, device=self.device)         # [T]
        old_logp = torch.tensor(np.asarray(self.buffer.old_logp), dtype=torch.float32, device=self.device)  # [T]
        r = torch.tensor(np.asarray(self.buffer.r), dtype=torch.float32, device=self.device)       # [T]
        d = torch.tensor(np.asarray(self.buffer.d), dtype=torch.float32, device=self.device)       # [T]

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
                value_loss = F.mse_loss(v_pred, ret_b.detach())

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

    def update_target_network(self):
        return

    def save_model(self, e):
        # your project uses logger_mapping['path'].path (not output_path)
        root = Registry.mapping['logger_mapping']['path'].path
        path = os.path.join(root, 'model')
        os.makedirs(path, exist_ok=True)
        model_name = os.path.join(path, f'{e}_{self.rank}.pt')
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "epsilon": self.epsilon,
                "phase": self.phase,
                "one_hot": self.one_hot,
            },
            model_name
        )

    def load_model(self, e):
        root = Registry.mapping['logger_mapping']['path'].path
        model_name = os.path.join(root, 'model', f'{e}_{self.rank}.pt')
        ckpt = torch.load(model_name, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "epsilon" in ckpt:
            self.epsilon = float(ckpt["epsilon"])
        if "phase" in ckpt:
            self.phase = bool(ckpt["phase"])
        if "one_hot" in ckpt:
            self.one_hot = bool(ckpt["one_hot"])

    def load_best_model(self):
        self.load_model(self.best_epoch)
