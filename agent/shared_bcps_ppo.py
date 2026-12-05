"""H19 behavior-conditioned phase-service PPO with capacity-matched controls."""

from __future__ import annotations

from collections.abc import Sequence
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.optim as optim

from common.registry import Registry
from utils.behavior.phase_service_provider import PhaseServiceProvider
from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent


def split_h19(state: torch.Tensor, control_dim: int, actions: int) -> tuple[torch.Tensor, torch.Tensor]:
    expected = control_dim + actions * PhaseServiceProvider.feature_dim
    if state.ndim != 2 or state.shape[1] != expected:
        raise ValueError(f"H19 expects [batch,{expected}] state")
    return state[:, :control_dim], state[:, control_dim:].reshape(
        -1, actions, PhaseServiceProvider.feature_dim
    )


class BCPSActor(PPOActor):
    def __init__(self, control_dim: int, actions: int, hidden1: int, hidden2: int,
                 service_hidden: int = 24, residual_limit: float = 0.25) -> None:
        super().__init__(control_dim, actions, hidden1, hidden2)
        self.control_dim = control_dim
        self.actions = actions
        self.residual_limit = float(residual_limit)
        self.service_hidden = nn.Linear(PhaseServiceProvider.feature_dim, service_hidden)
        self.service_out = nn.Linear(service_hidden, 1)
        nn.init.zeros_(self.service_out.weight)
        nn.init.zeros_(self.service_out.bias)
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, state: torch.Tensor) -> torch.Tensor:
        control, service = split_h19(state, self.control_dim, self.actions)
        base = super()._forward(control)
        raw = self.service_out(F.silu(self.service_hidden(service))).squeeze(-1)
        residual = self.residual_limit * torch.tanh(raw)
        with torch.no_grad():
            self.last_diagnostics = {
                "residual_abs_mean": float(residual.abs().mean().cpu()),
                "residual_abs_max": float(residual.abs().max().cpu()),
                "service_std": float(service.std(unbiased=False).cpu()),
            }
        return base + residual


class H19ControlOnlyCritic(PPOCritic):
    def __init__(self, control_dim: int, actions: int, hidden1: int, hidden2: int) -> None:
        super().__init__(control_dim, hidden1, hidden2)
        self.control_dim = control_dim
        self.actions = actions

    def _forward(self, state: torch.Tensor) -> torch.Tensor:
        control, _ = split_h19(state, self.control_dim, self.actions)
        return super()._forward(control)


@Registry.register_model("smoke_h19_phase_service_ppo")
@Registry.register_model("smoke_h19_bcps_ppo")
@Registry.register_model("smoke_h19_bcps_ppo_shuffled")
class SharedBCPSPPOAgent(SharedPPOAgent):
    """Shared PPO with bounded action-wise phase-service residuals."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        param = _get_param(Registry.mapping["model_mapping"], primary="setting", fallback="model_setting")
        self.h19_mode = str(param.get("h19_mode", "aligned"))
        self.control_dim = int(self.ob_length)
        hidden1 = int(param.get("hidden1", param.get("hidden_dim", 128)))
        hidden2 = int(param.get("hidden2", param.get("hidden_dim", 128)))
        base_actor = {k: v.detach().clone() for k, v in self.actor.state_dict().items()}
        base_critic = {k: v.detach().clone() for k, v in self.critic.state_dict().items()}
        rng = torch.get_rng_state().clone()
        actor = BCPSActor(self.control_dim, self.action_space.n, hidden1, hidden2)
        critic = H19ControlOnlyCritic(self.control_dim, self.action_space.n, hidden1, hidden2)
        actor.load_state_dict({**actor.state_dict(), **base_actor})
        critic.load_state_dict(base_critic)
        torch.set_rng_state(rng)
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)
        self.service_dim = self.action_space.n * PhaseServiceProvider.feature_dim
        self.ob_length = self.control_dim + self.service_dim
        self.provider = PhaseServiceProvider(world, self.inter, mode=self.h19_mode, count_scale=20.0)
        self._cached: np.ndarray | None = None
        self._updates = 0

    def _control(self, ob, phase) -> np.ndarray:
        return PPOAgent._build_feature(self, ob, phase)

    def _build_feature(self, ob, phase) -> np.ndarray:
        service = self.provider.get_features().reshape(1, -1)
        self._cached = service.copy()
        return np.concatenate([self._control(ob, phase), service], axis=1).astype(np.float32)

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards, obs,
                 cur_phase, done, key) -> None:
        del key
        if self._cached is None:
            raise RuntimeError("H19 service state missing before remember")
        state = np.concatenate([self._control(last_obs, last_phase), self._cached], axis=1)
        next_state = np.concatenate([
            self._control(obs, cur_phase), np.zeros((1, self.service_dim), dtype=np.float32)
        ], axis=1)
        action = int(np.asarray(actions).reshape(-1)[0])
        probabilities = actions_prob.detach().cpu().numpy() if torch.is_tensor(actions_prob) else np.asarray(actions_prob)
        probability = max(float(probabilities.reshape(1, -1)[0, action]), 1e-8)
        self.buffer.add(s=state.squeeze(0), a=action, old_logp=float(np.log(probability)),
                        r=float(np.asarray(rewards).reshape(-1)[0]) * self.reward_scale,
                        d=bool(done), sp=next_state.squeeze(0))
        self._cached = None

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        super().link_agents(agents)
        if self is self._shared_leader:
            print(f"[H19BCPS] mode={self.h19_mode} intersections={len(self._linked_agents)} "
                  "zero_init=True residual_limit=0.25 critic_control_only=True "
                  f"only_signal_control={getattr(self.world, 'only_signal_control', None)}")

    def train(self) -> float:
        ready = self is self._shared_leader and self._shared_link_complete and all(
            agent.buffer.ready() for agent in self._linked_agents
        )
        loss = super().train()
        if ready:
            self._updates += 1
            snapshots = [agent.provider.snapshot() for agent in self._linked_agents]
            print("[H19Diagnostic] " + json.dumps({
                "update": self._updates,
                "mode": self.h19_mode,
                **self.actor.last_diagnostics,
                "observed_intersections": sum(x["observed_query_count"] > 0 for x in snapshots),
                "nonconstant_intersections": sum(x["nonconstant_query_count"] > 0 for x in snapshots),
                "shuffled_changed_queries": sum(x["shuffled_changed_query_count"] for x in snapshots),
            }, sort_keys=True))
        return loss
