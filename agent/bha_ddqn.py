"""Behavior Heterogeneity Aware Double DQN agent.

Stage 4A adds a minimal BHA-DDQN implementation without changing the existing
DQN/DDQN defaults, action space, reward, observation construction, or training
loop structure.
"""

from __future__ import annotations

import os
import warnings
import importlib.util
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from common.registry import Registry
from torch import nn
from torch.nn.utils import clip_grad_norm_

try:
    from .replay_buffer import RingReplayBuffer
except Exception:  # pragma: no cover - used by isolated module tests.
    _replay_spec = importlib.util.spec_from_file_location(
        "_bha_replay_buffer", Path(__file__).with_name("replay_buffer.py")
    )
    _replay_module = importlib.util.module_from_spec(_replay_spec)
    _replay_spec.loader.exec_module(_replay_module)
    RingReplayBuffer = _replay_module.RingReplayBuffer

try:
    from . import RLAgent
except Exception:  # pragma: no cover - used only for isolated module tests.
    class RLAgent(object):
        def __init__(self, world=None, intersection_ids=None):
            self.world = world
            self.id = intersection_ids


def split_behavior_observation(
    observation: torch.Tensor,
    behavior_dim: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Split observation into traffic and behavior parts."""
    if behavior_dim <= 0:
        return observation, None
    if observation.shape[-1] < behavior_dim:
        raise ValueError(
            "BHA-DDQN observation dimension {} is smaller than behavior_dim {}.".format(
                observation.shape[-1], behavior_dim
            )
        )
    return observation[..., :-behavior_dim], observation[..., -behavior_dim:]


class BHADDQNNet(nn.Module):
    """Two-branch Q network with traffic and behavior encoders."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        behavior_dim: int = 4,
        hidden_size: int = 64,
        behavior_hidden_size: int = 16,
        behavior_fusion: str = "concat",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.behavior_dim = max(0, int(behavior_dim))
        self.hidden_size = int(hidden_size)
        self.behavior_hidden_size = int(behavior_hidden_size)
        self.behavior_fusion = behavior_fusion or "concat"

        if self.behavior_dim > 0 and self.input_dim < self.behavior_dim:
            raise ValueError(
                "BHA-DDQN input_dim {} is smaller than behavior_dim {}.".format(
                    self.input_dim, self.behavior_dim
                )
            )
        traffic_dim = self.input_dim - self.behavior_dim
        if traffic_dim <= 0:
            raise ValueError("BHA-DDQN traffic observation dimension must be positive.")
        if self.behavior_fusion != "concat":
            warnings.warn(
                "Unsupported behavior_fusion={!r}; falling back to concat.".format(
                    self.behavior_fusion
                ),
                RuntimeWarning,
            )
            self.behavior_fusion = "concat"

        self.traffic_encoder = nn.Sequential(
            nn.Linear(traffic_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
        )
        if self.behavior_dim > 0:
            self.behavior_encoder = nn.Sequential(
                nn.Linear(self.behavior_dim, self.behavior_hidden_size),
                nn.ReLU(),
                nn.Linear(self.behavior_hidden_size, self.behavior_hidden_size),
                nn.ReLU(),
            )
            q_input_dim = self.hidden_size + self.behavior_hidden_size
        else:
            self.behavior_encoder = None
            q_input_dim = self.hidden_size
        self.q_head = nn.Sequential(
            nn.Linear(q_input_dim, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.output_dim),
        )

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        traffic_obs, behavior_obs = split_behavior_observation(x, self.behavior_dim)
        traffic_hidden = self.traffic_encoder(traffic_obs)
        if self.behavior_encoder is not None and behavior_obs is not None:
            behavior_hidden = self.behavior_encoder(behavior_obs)
            fused = torch.cat([traffic_hidden, behavior_hidden], dim=-1)
        else:
            fused = traffic_hidden
        return self.q_head(fused)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


def compute_double_dqn_target(
    online_net: nn.Module,
    target_net: nn.Module,
    next_states: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Compute Double DQN targets using online argmax and target evaluation."""
    with torch.no_grad():
        next_actions = online_net(next_states, train=False).argmax(dim=1, keepdim=True)
        next_q = target_net(next_states, train=False).gather(1, next_actions).squeeze(1)
        rewards = rewards.reshape(-1).to(next_q.dtype)
        dones = dones.reshape(-1).to(next_q.dtype)
        return rewards + float(gamma) * (1.0 - dones) * next_q


@Registry.register_model("behavior_signal_bha_ddqn")
@Registry.register_model("behavior_signal_bha_ddqn_smoke")
@Registry.register_model("preflight_changsha_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_filtered_smoke_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_filtered_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_formal_subset_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_formal_main_preflight_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_formal_main_libsumo_preflight_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_formal_main_libsumo_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_formal_main_libsumo_extend_200ep_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_formal_main_fast_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_formal_main_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_6_bha_ddqn_full")
@Registry.register_model("exp_changsha_gpu_benchmark_6_bha_ddqn")
@Registry.register_model("exp_changsha_gpu_smoke_6_bha_ddqn")
@Registry.register_model("gpu_benchmark_changsha_6_bha_ddqn")
@Registry.register_model("gpu_smoke_changsha_6_bha_ddqn")
@Registry.register_model("exp_changsha_6_bha_ddqn_full")
@Registry.register_model("exp_6_bha_ddqn_full")
@Registry.register_model("bha_ddqn")
class BHADDQNAgent(RLAgent):
    """Minimal BHA-DDQN agent compatible with the existing TSC trainer."""

    def __init__(self, world, rank):
        super().__init__(world, world.intersection_ids[rank])
        import gym
        from agent import utils
        from generator import CustomRewardGenerator, IntersectionPhaseGenerator, LaneVehicleGenerator

        self._agent_utils = utils
        self.buffer_size = Registry.mapping["trainer_mapping"]["setting"].param["buffer_size"]
        self.replay_buffer = RingReplayBuffer(self.buffer_size)
        self.world = world
        self.sub_agents = 1
        self.rank = rank

        model_param = Registry.mapping["model_mapping"]["setting"].param
        self.device = self._resolve_device(model_param)
        self.phase = bool(model_param.get("phase", True))
        self.one_hot = bool(model_param.get("one_hot", True))

        inter_id = self.world.intersection_ids[self.rank]
        inter_obj = self.world.id2intersection[inter_id]
        self.inter = inter_obj
        self.ob_generator = LaneVehicleGenerator(
            self.world, self.inter, ["lane_count"], in_only=True, average=None
        )
        self.phase_generator = IntersectionPhaseGenerator(
            world, self.inter, ["phase"], targets=["cur_phase"], negative=False
        )
        self.reward_generator = CustomRewardGenerator(self.world, inter_obj, scheme="scheme_a")
        self.action_space = gym.spaces.Discrete(len(self.world.id2intersection[inter_id].phases))

        self.behavior_dim = self._resolve_behavior_dim(model_param)
        if self.phase:
            if self.one_hot:
                self.ob_length = self.ob_generator.ob_length + len(
                    self.world.id2intersection[inter_id].phases
                )
            else:
                self.ob_length = self.ob_generator.ob_length + 1
        else:
            self.ob_length = self.ob_generator.ob_length
        if self.ob_length < self.behavior_dim:
            raise ValueError(
                "BHA-DDQN input dimension {} is smaller than behavior_dim {}.".format(
                    self.ob_length, self.behavior_dim
                )
            )

        self.gamma = float(model_param.get("gamma", 0.99))
        self.grad_clip = float(model_param.get("grad_clip", 5.0))
        self.epsilon = float(model_param.get("epsilon_start", model_param.get("epsilon", 1.0)))
        self.epsilon_decay = float(model_param.get("epsilon_decay", 0.995))
        self.epsilon_min = float(model_param.get("epsilon_end", model_param.get("epsilon_min", 0.05)))
        self.learning_rate = float(model_param.get("learning_rate", 0.0003))
        self.batch_size = int(model_param.get("batch_size", 64))
        self.hidden_size = int(model_param.get("hidden_size", 64))
        self.behavior_hidden_size = int(model_param.get("behavior_hidden_size", 16))
        self.behavior_fusion = str(model_param.get("behavior_fusion", "concat"))
        self.double_dqn = bool(model_param.get("double_dqn", True))

        self.model = self._build_model().to(self.device)
        self.target_model = self._build_model().to(self.device)
        self.update_target_network()
        self.criterion = nn.MSELoss(reduction="mean")
        self.optimizer = torch.optim.RMSprop(
            self.model.parameters(), lr=self.learning_rate, alpha=0.9, centered=False, eps=1e-7
        )

    def _resolve_device(self, model_param) -> torch.device:
        use_gpu = bool(model_param.get("use_gpu", False))
        configured_device = str(model_param.get("device", "cuda" if use_gpu else "cpu")).lower()
        if use_gpu and torch.cuda.is_available():
            device_name = configured_device if configured_device.startswith("cuda") else "cuda"
        else:
            if use_gpu and not torch.cuda.is_available():
                print("[BHADDQNDevice] use_gpu=true but CUDA is unavailable; falling back to cpu.")
            device_name = "cpu"
        device = torch.device(device_name)
        print("[BHADDQNDevice] rank={} use_gpu={} device={}".format(self.rank, use_gpu, device))
        return device

    def _resolve_behavior_dim(self, model_param) -> int:
        configured_dim = int(model_param.get("behavior_dim", 4))
        checker = getattr(self.world, "is_behavior_state_enabled", None)
        behavior_enabled = bool(checker()) if callable(checker) else False
        if not behavior_enabled:
            warnings.warn(
                "BHA-DDQN is selected but behavior_state.enabled=false; "
                "the model will run without behavior-aware inputs.",
                RuntimeWarning,
            )
            return 0
        return configured_dim

    def __repr__(self):
        return self.model.__repr__()

    def reset(self):
        from generator import CustomRewardGenerator, IntersectionPhaseGenerator, LaneVehicleGenerator

        inter_id = self.world.intersection_ids[self.rank]
        inter_obj = self.world.id2intersection[inter_id]
        self.inter = inter_obj
        self.ob_generator = LaneVehicleGenerator(
            self.world, inter_obj, ["lane_count"], in_only=True, average=None
        )
        self.phase_generator = IntersectionPhaseGenerator(
            self.world, inter_obj, ["phase"], targets=["cur_phase"], negative=False
        )
        self.reward_generator = CustomRewardGenerator(self.world, inter_obj, scheme="scheme_a")

    def get_ob(self):
        return np.array([self.ob_generator.generate()], dtype=np.float32)

    def get_reward(self):
        return np.squeeze(np.array([self.reward_generator.generate()]))

    def get_phase(self):
        phase = [self.phase_generator.generate()]
        return np.concatenate(phase).astype(np.int8)

    def get_action(self, ob, phase, test=False):
        if not test and np.random.rand() <= self.epsilon:
            return self.sample()
        feature = self._build_feature(ob, phase)
        observation = torch.as_tensor(feature, dtype=torch.float32, device=self.device)
        actions = self.model(observation, train=False).detach().cpu().numpy()
        return np.argmax(actions, axis=1)

    def get_action_prob(self, ob, phase):
        return np.ones(self.sub_agents, dtype=np.float32)

    def sample(self):
        return np.random.randint(0, self.action_space.n, self.sub_agents)

    def _build_feature(self, ob, phase):
        if self.phase:
            if self.one_hot:
                phase_feature = self._agent_utils.idx2onehot(phase, self.action_space.n)
            else:
                phase_feature = phase
            return np.concatenate([ob, phase_feature], axis=1)
        return ob

    def _build_model(self):
        return BHADDQNNet(
            input_dim=self.ob_length,
            output_dim=self.action_space.n,
            behavior_dim=self.behavior_dim,
            hidden_size=self.hidden_size,
            behavior_hidden_size=self.behavior_hidden_size,
            behavior_fusion=self.behavior_fusion,
        )

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards, obs, cur_phase, done, key):
        self.replay_buffer.append((key, (last_obs, last_phase, actions, rewards, obs, cur_phase, done)))

    def _batchwise(self, samples):
        obs_t = np.concatenate([item[1][0] for item in samples])
        obs_tp = np.concatenate([item[1][4] for item in samples])
        phase_t = np.concatenate([item[1][1] for item in samples])
        phase_tp = np.concatenate([item[1][5] for item in samples])
        feature_t = self._build_feature(obs_t, phase_t)
        feature_tp = self._build_feature(obs_tp, phase_tp)
        state_t = torch.as_tensor(feature_t, dtype=torch.float32, device=self.device)
        state_tp = torch.as_tensor(feature_tp, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(
            np.array([item[1][3] for item in samples]), dtype=torch.float32, device=self.device
        ).reshape(-1)
        actions = torch.as_tensor(
            np.array([item[1][2] for item in samples]), dtype=torch.long, device=self.device
        ).reshape(-1)
        dones = torch.as_tensor(
            np.array([item[1][6] for item in samples]), dtype=torch.float32, device=self.device
        ).reshape(-1)
        return state_t, state_tp, rewards, actions, dones

    def train(self):
        samples = self.replay_buffer.sample(self.batch_size)
        b_t, b_tp, rewards, actions, dones = self._batchwise(samples)
        if self.double_dqn:
            target = compute_double_dqn_target(
                self.model, self.target_model, b_tp, rewards, dones, self.gamma
            )
        else:
            with torch.no_grad():
                target = rewards + self.gamma * (1.0 - dones) * torch.max(
                    self.target_model(b_tp, train=False), dim=1
                )[0]
        target_f = self.model(b_t, train=False).clone()
        for i, action in enumerate(actions):
            target_f[i][action.item()] = target[i]
        loss = self.criterion(self.model(b_t, train=True), target_f)
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return loss.detach().cpu().numpy()

    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def load_model(self, e):
        model_name = os.path.join(
            Registry.mapping["logger_mapping"]["path"].path,
            "model",
            "{}_{}.pt".format(e, self.rank),
        )
        self.model = self._build_model().to(self.device)
        self.model.load_state_dict(torch.load(model_name, map_location=self.device))
        self.target_model = self._build_model().to(self.device)
        self.target_model.load_state_dict(torch.load(model_name, map_location=self.device))

    def save_model(self, e):
        path = os.path.join(Registry.mapping["logger_mapping"]["path"].path, "model")
        if not os.path.exists(path):
            os.makedirs(path)
        model_name = os.path.join(path, "{}_{}.pt".format(e, self.rank))
        torch.save(self.target_model.state_dict(), model_name)
