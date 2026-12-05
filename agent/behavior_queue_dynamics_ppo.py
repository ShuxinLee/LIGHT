"""H18: supervised action-wise queue forecasts with a bounded PPO policy bias.

Imported by the isolated H18 launcher, not the frozen global agent initializer.
"""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common.registry import Registry
from utils.behavior.action_queue_provider import ActionQueueProvider
from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent


class QueueDynamicsActor(PPOActor):
    """The dynamics predictor receives supervised gradients only."""

    def __init__(
        self, control_dim: int, actions: int, hidden1: int = 128,
        hidden2: int = 128, predictor_hidden: int = 32,
        bias_limit: float = 0.25, min_action_samples: int = 16,
    ) -> None:
        super().__init__(control_dim, actions, hidden1, hidden2)
        if not 0 <= bias_limit <= 1 or min_action_samples < 1:
            raise ValueError("invalid forecast bias settings")
        self.control_dim, self.actions = int(control_dim), int(actions)
        self.bias_limit, self.min_action_samples = float(bias_limit), int(min_action_samples)
        self.predictor = nn.Sequential(
            nn.Linear(ActionQueueProvider.feature_dim, predictor_hidden), nn.ReLU(),
            nn.Linear(predictor_hidden, predictor_hidden), nn.ReLU(),
            nn.Linear(predictor_hidden, 1),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        self.register_buffer("action_samples", torch.zeros(actions, dtype=torch.long))

    def split(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        width = self.control_dim + self.actions * ActionQueueProvider.feature_dim
        if state.ndim != 2 or state.shape[1] != width:
            raise ValueError(f"H18 expects a [batch,{width}] state")
        if not bool(torch.isfinite(state).all()):
            raise ValueError("nonfinite H18 state")
        return state[:, :self.control_dim], state[:, self.control_dim:].reshape(
            -1, self.actions, ActionQueueProvider.feature_dim
        )

    def forecast(self, state: torch.Tensor) -> torch.Tensor:
        _, phase = self.split(state)
        return F.softplus(phase[:, :, 1] + self.predictor(phase).squeeze(-1))

    def forecast_bias(self, state: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            prediction = self.forecast(state)
            centered = prediction - prediction.mean(dim=1, keepdim=True)
            supported = (self.action_samples >= self.min_action_samples).to(prediction.dtype)
            return -self.bias_limit * torch.tanh(centered) * supported

    def _forward(self, state: torch.Tensor) -> torch.Tensor:
        control, _ = self.split(state)
        return super()._forward(control) + self.forecast_bias(state)

    def control_parameters(self) -> list[nn.Parameter]:
        return list(self.fc1.parameters()) + list(self.fc2.parameters()) + list(self.out.parameters())


class QueueDynamicsCritic(PPOCritic):
    def __init__(self, control_dim: int, hidden1: int = 128, hidden2: int = 128) -> None:
        super().__init__(control_dim, hidden1, hidden2)
        self.control_dim = control_dim

    def _forward(self, state: torch.Tensor) -> torch.Tensor:
        return super()._forward(state[:, :self.control_dim])


def chosen_action_loss(
    forecasts: torch.Tensor, actions: torch.Tensor, targets: torch.Tensor,
) -> torch.Tensor:
    if forecasts.ndim != 2 or actions.shape != targets.shape or actions.ndim != 1:
        raise ValueError("invalid supervised transition shapes")
    if len(actions) != len(forecasts) or not len(actions):
        raise ValueError("missing chosen-action targets")
    if torch.any(actions < 0) or torch.any(actions >= forecasts.shape[1]):
        raise ValueError("action target out of range")
    if not torch.isfinite(targets).all() or torch.any(targets < 0):
        raise ValueError("invalid next-queue label")
    chosen = forecasts.gather(1, actions[:, None]).squeeze(1)
    return F.smooth_l1_loss(chosen, targets)


def fit_dynamics(
    actor: QueueDynamicsActor, optimizer: torch.optim.Optimizer,
    states: torch.Tensor, actions: torch.Tensor, targets: torch.Tensor,
    *, epochs: int = 4, batch_size: int = 64, max_kl: float = 0.01,
) -> dict[str, float | bool | int]:
    """Fit only observed transitions; roll back parameters AND Adam on rejection."""
    if epochs < 1 or batch_size < 1 or not np.isfinite(max_kl) or max_kl < 0:
        raise ValueError("invalid supervised optimizer settings")
    chosen_action_loss(actor.forecast(states), actions, targets)
    before = deepcopy(actor.predictor.state_dict())
    optimizer_before = deepcopy(optimizer.state_dict())
    support_before = actor.action_samples.clone()
    accepted = False
    diagnostic: dict[str, float | bool | int] = {}
    try:
        with torch.no_grad():
            pre_logits = actor(states, train=False)
            pre_logp = F.log_softmax(pre_logits, dim=1)
            pre_prediction = actor.forecast(states).gather(1, actions[:, None]).squeeze(1)
            pre_mse = float(F.mse_loss(pre_prediction, targets).cpu())
            persistence = actor.split(states)[1][:, 0, 1]
            persistence_mse = float(F.mse_loss(persistence, targets).cpu())
        for _ in range(epochs):
            for start in range(0, len(states), batch_size):
                end = start + batch_size
                loss = chosen_action_loss(
                    actor.forecast(states[start:end]), actions[start:end], targets[start:end],
                )
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite queue prediction loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.predictor.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        with torch.no_grad():
            if not all(bool(torch.isfinite(p).all()) for p in actor.predictor.parameters()):
                raise ValueError("nonfinite queue predictor parameters")
            actor.action_samples.add_(torch.bincount(actions, minlength=actor.actions))
            post_logp = F.log_softmax(actor(states, train=False), dim=1)
            kl = float((pre_logp.exp() * (pre_logp - post_logp)).sum(dim=1).mean().cpu())
            accepted = bool(np.isfinite(kl) and kl <= max_kl)
            diagnostic = {
                "prequential_mse": pre_mse, "persistence_mse": persistence_mse,
                "forecast_update_kl": kl, "update_accepted": accepted,
                "transitions": len(states), "chosen_action_labels_only": True,
            }
    finally:
        if not accepted:
            actor.predictor.load_state_dict(before)
            optimizer.load_state_dict(optimizer_before)
            actor.action_samples.copy_(support_before)
        optimizer.zero_grad(set_to_none=True)
    return diagnostic


@Registry.register_model("smoke_redesign_h18_count")
@Registry.register_model("smoke_redesign_h18_behavior")
@Registry.register_model("smoke_redesign_h18_shuffled")
class BehaviorQueueDynamicsPPOAgent(SharedPPOAgent):
    def __init__(self, world: Any, rank: int) -> None:
        super().__init__(world, rank)
        if not getattr(world, "only_signal_control", False) or not getattr(world, "disable_route_guidance", False):
            raise ValueError("H18 requires fixed-route signal-only world")
        if self.epsilon != 0:
            raise ValueError("H18 uses the on-policy categorical policy; epsilon must be zero")
        param = _get_param(Registry.mapping["model_mapping"], "setting", "model_setting")
        self.mode = str(param["h18_behavior_mode"])
        self.control_dim = self.ob_length
        hidden1, hidden2 = self.actor.fc1.out_features, self.actor.fc2.out_features
        with torch.random.fork_rng(devices=[]):
            actor = QueueDynamicsActor(self.control_dim, self.action_space.n, hidden1, hidden2)
            critic = QueueDynamicsCritic(self.control_dim, hidden1, hidden2)
        for name in ("fc1", "fc2", "out"):
            getattr(actor, name).load_state_dict(getattr(self.actor, name).state_dict())
        critic.load_state_dict(self.critic.state_dict())
        self.actor, self.critic = actor.to(self.device), critic.to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.control_parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)
        self.predictor_opt = torch.optim.Adam(self.actor.predictor.parameters(), lr=0.001)
        self.side_dim = self.action_space.n * ActionQueueProvider.feature_dim
        self.ob_length = self.control_dim + self.side_dim
        self.provider = ActionQueueProvider(
            world, self.inter, mode=self.mode, count_scale=20.0,
            mask_seed=351, type_map=param.get("h18_type_map"),
        )
        self._cached_state: np.ndarray | None = None
        self._cached_time: float | None = None
        self._cached_phase: int | None = None
        self._queue_targets: list[float] = []
        self._dynamics_updates = 0

    def reset(self) -> None:
        super().reset()
        self.provider = ActionQueueProvider(
            self.world, self.inter, mode=self.mode, count_scale=20.0,
            mask_seed=351, type_map=self.provider.type_map,
        )
        self._cached_state = None
        self._cached_time = None
        self._cached_phase = None

    def _build_feature(self, ob: Any, phase: Any) -> np.ndarray:
        control = PPOAgent._build_feature(self, ob, phase)
        timestamp = self.provider.time()
        phase_index = int(np.asarray(phase).reshape(-1)[0])
        if self._cached_time == timestamp and self._cached_state is not None:
            if not np.array_equal(control, self._cached_state[:, :self.control_dim]) or phase_index != self._cached_phase:
                raise ValueError("inconsistent observations within one decision snapshot")
            return self._cached_state.copy()
        side = self.provider.observe(phase_index).reshape(1, -1)
        self._cached_state = np.concatenate([control, side], axis=1).astype(np.float32)
        self._cached_time, self._cached_phase = timestamp, phase_index
        return self._cached_state.copy()

    def remember(
        self, last_obs: Any, last_phase: Any, actions: Any, actions_prob: Any,
        rewards: Any, obs: Any, cur_phase: Any, done: Any, key: Any,
    ) -> None:
        del key
        if self._cached_state is None or self._cached_time is None:
            raise RuntimeError("decision features must precede the transition target")
        if self.provider.time() <= self._cached_time:
            raise ValueError("queue label must come from a later environment step")
        control = PPOAgent._build_feature(self, last_obs, last_phase)
        if not np.array_equal(control, self._cached_state[:, :self.control_dim]):
            raise ValueError("cached state does not match the acted-on observation")
        next_control = PPOAgent._build_feature(self, obs, cur_phase)
        next_state = np.concatenate([next_control, np.zeros((1, self.side_dim), dtype=np.float32)], axis=1)
        action = int(np.asarray(actions).reshape(-1)[0])
        prob = actions_prob.detach().cpu().numpy() if torch.is_tensor(actions_prob) else np.asarray(actions_prob)
        prob = np.asarray(prob).reshape(-1)
        if action not in range(self.action_space.n) or len(prob) != self.action_space.n:
            raise ValueError("invalid H18 phase action/probability shape")
        if not np.all(np.isfinite(prob)) or prob[action] <= 0 or not np.isclose(prob.sum(), 1.0):
            raise ValueError("invalid H18 behavior-policy probabilities")
        target = self.provider.queue_target()
        self.buffer.add(
            s=self._cached_state.squeeze(0).copy(), a=action,
            old_logp=float(np.log(max(float(prob[action]), 1e-8))),
            r=float(np.asarray(rewards).reshape(-1)[0]) * self.reward_scale,
            d=bool(done), sp=next_state.squeeze(0),
        )
        self._queue_targets.append(target)
        self._cached_state, self._cached_time = None, None

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        if any(not isinstance(a, BehaviorQueueDynamicsPPOAgent) or a.mode != self.mode for a in agents):
            raise ValueError("H18 linking requires one consistent experimental method")
        super().link_agents(agents)
        for agent in self._linked_agents:
            agent.predictor_opt = self._shared_leader.predictor_opt
        if self is self._shared_leader:
            print("[H18QueueDynamics] " + json.dumps({
                "mode": self.mode, "intersections": len(agents), "feature_dim": 11,
                "critic_control_only": True, "future_inputs": False,
                "reward_changed": False, "action_changed": False,
                "route_changed": False, "profile": "SYNTHETIC_CONTROLLED_UPPER_BOUND",
            }, sort_keys=True))

    def train(self) -> float:
        if self is not self._shared_leader or not self._shared_link_complete or not all(a.buffer.ready() for a in self._linked_agents):
            return super().train()
        for a in self._linked_agents:
            if len(a._queue_targets) != len(a.buffer):
                raise ValueError("supervised labels and PPO transitions do not align")
        states = torch.tensor(np.concatenate([np.asarray(a.buffer.s) for a in self._linked_agents]), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.concatenate([np.asarray(a.buffer.a) for a in self._linked_agents]), dtype=torch.long, device=self.device)
        targets = torch.tensor(np.concatenate([np.asarray(a._queue_targets) for a in self._linked_agents]), dtype=torch.float32, device=self.device)
        self.predictor_opt.zero_grad(set_to_none=True)
        loss = super().train()
        diagnostic = fit_dynamics(self.actor, self.predictor_opt, states, actions, targets)
        for a in self._linked_agents:
            a._queue_targets.clear()
        self._dynamics_updates += 1
        diagnostic.update({
            "update": self._dynamics_updates, "mode": self.mode,
            "action_samples": self.actor.action_samples.detach().cpu().tolist(),
            "bias_abs_max": float(self.actor.forecast_bias(states).abs().max().cpu()),
            "provider_snapshots": [a.provider.last_diagnostics for a in self._linked_agents],
        })
        print("[H18QueueDynamicsDiagnostic] " + json.dumps(diagnostic, sort_keys=True, separators=(",", ":")))
        return loss


Registry.register_model("smoke_redesign_h18_base")(SharedPPOAgent)
