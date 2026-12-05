"""Critic-only behavior-conditioned shared PPO for the frozen H8 protocol.

The actor is the exact H4 shared control actor and never reads behavior. Only the
critic receives the audited six-dimensional behavior context through an
identity-initialized, reliability-gated FiLM path.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.optim as optim

from common.registry import Registry

from . import utils
from .dbh_ppo_v2 import LaneCountBehaviorObservation, _split_control_behavior
from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent, trajectory_gae


class ControlOnlyPPOActor(nn.Module):
    """H4 actor accepting an augmented tensor while ignoring behavior columns."""

    def __init__(
        self,
        control_dim: int,
        behavior_dim: int,
        act_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
    ) -> None:
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.fc1 = nn.Linear(self.control_dim, int(hidden1))
        self.fc2 = nn.Linear(int(hidden1), int(hidden2))
        self.out = nn.Linear(int(hidden2), int(act_dim))

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        control, _ = _split_control_behavior(
            x, self.control_dim, self.behavior_dim
        )
        hidden = F.relu(self.fc1(control))
        hidden = F.relu(self.fc2(hidden))
        return self.out(hidden)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


class CriticOnlyFiLMPPOCritic(nn.Module):
    """H4 critic with identity-initialized behavior FiLM on its second hidden layer."""

    def __init__(
        self,
        control_dim: int,
        behavior_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
        film_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.film_scale = float(film_scale)
        self.fc1 = nn.Linear(self.control_dim, int(hidden1))
        self.fc2 = nn.Linear(int(hidden1), int(hidden2))
        self.out = nn.Linear(int(hidden2), 1)
        self.behavior_encoder = nn.Sequential(
            nn.LayerNorm(self.behavior_dim),
            nn.Linear(self.behavior_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.film = nn.Linear(32, int(hidden2) * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.last_diagnostics: dict[str, float] = {}

    def _base_hidden(self, control: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc2(F.relu(self.fc1(control))))

    def base_value(self, x: torch.Tensor) -> torch.Tensor:
        control, _ = _split_control_behavior(
            x, self.control_dim, self.behavior_dim
        )
        return self.out(self._base_hidden(control))

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        control, behavior = _split_control_behavior(
            x, self.control_dim, self.behavior_dim
        )
        hidden = self._base_hidden(control)
        gamma, beta = self.film(self.behavior_encoder(behavior)).chunk(2, dim=-1)
        reliability = behavior[..., 4:5].clamp(0.0, 1.0)
        observed = behavior[..., 5:6].clamp(0.0, 1.0)
        gamma = self.film_scale * reliability * torch.tanh(gamma)
        beta = self.film_scale * reliability * torch.tanh(beta)
        base_value = self.out(hidden)
        value = self.out(hidden * (1.0 + gamma) + beta)

        with torch.no_grad():
            value_shift = value - base_value
            fallback = reliability.squeeze(-1) <= 0.0
            observed_mask = reliability.squeeze(-1) > 0.0
            fallback_abs_max = (
                value_shift[fallback].abs().max()
                if bool(fallback.any())
                else torch.zeros((), dtype=value.dtype, device=value.device)
            )
            observed_abs_mean = (
                value_shift[observed_mask].abs().mean()
                if bool(observed_mask.any())
                else torch.zeros((), dtype=value.dtype, device=value.device)
            )
            self.last_diagnostics = {
                "reliability_mean": float(reliability.mean().cpu()),
                "observed_fraction": float(observed.mean().cpu()),
                "gamma_abs_mean": float(gamma.abs().mean().cpu()),
                "beta_abs_mean": float(beta.abs().mean().cpu()),
                "value_shift_abs_mean": float(value_shift.abs().mean().cpu()),
                "observed_value_shift_abs_mean": float(observed_abs_mean.cpu()),
                "fallback_value_shift_abs_max": float(fallback_abs_max.cpu()),
            }
        return value

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


@Registry.register_model("smoke_redesign_h8_shared_dbh_critic_film_ppo")
@Registry.register_model("exp_redesign_h8_shared_dbh_critic_film_ppo")
@Registry.register_model("confirm_redesign_h8_shared_dbh_critic_film_ppo")
@Registry.register_model("shared_dbh_critic_film_ppo")
class SharedDBHCriticFiLMPPOAgent(SharedPPOAgent):
    """Shared PPO with a behavior-blind actor and behavior-conditioned critic."""

    def __init__(self, world, rank):
        initial_cpu_rng_state = torch.get_rng_state()
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        self._h8_model_param = model_param
        self._rebuild_h8_observation()
        phase_dim = self.action_space.n if self.phase and self.one_hot else int(self.phase)
        self.control_dim = self.ob_generator.traffic_dim + phase_dim
        self.behavior_dim = self.ob_generator.behavior_dim
        self.ob_length = self.control_dim + self.behavior_dim
        hidden1 = int(model_param.get("hidden1", model_param.get("hidden_dim", 128)))
        hidden2 = int(model_param.get("hidden2", model_param.get("hidden_dim", 128)))
        film_scale = float(model_param.get("film_scale", 0.25))
        if film_scale != 0.25:
            raise ValueError("H8 critic FiLM scale is frozen at 0.25")

        torch.set_rng_state(initial_cpu_rng_state)
        baseline_actor = PPOActor(
            self.control_dim, self.action_space.n, hidden1, hidden2
        )
        baseline_critic = PPOCritic(self.control_dim, hidden1, hidden2)
        with torch.random.fork_rng(devices=[]):
            candidate_actor = ControlOnlyPPOActor(
                self.control_dim,
                self.behavior_dim,
                self.action_space.n,
                hidden1,
                hidden2,
            )
            candidate_critic = CriticOnlyFiLMPPOCritic(
                self.control_dim,
                self.behavior_dim,
                hidden1,
                hidden2,
                film_scale,
            )
        self.actor = candidate_actor.to(self.device)
        self.critic = candidate_critic.to(self.device)
        for name in ("fc1", "fc2", "out"):
            getattr(self.actor, name).load_state_dict(
                getattr(baseline_actor, name).state_dict()
            )
            getattr(self.critic, name).load_state_dict(
                getattr(baseline_critic, name).state_dict()
            )
        self.actor_opt = optim.Adam(
            self.actor.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self._h8_update_count = 0
        self._h8_diagnostic_interval = max(
            1, int(model_param.get("h8_diagnostic_interval_updates", 20))
        )

    def _rebuild_h8_observation(self) -> None:
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        self.ob_generator = LaneCountBehaviorObservation(
            self.world, self.inter, self._h8_model_param
        )

    def reset(self):
        super().reset()
        self._rebuild_h8_observation()

    def _build_feature(self, ob, phase):
        observation = np.asarray(ob, dtype=np.float32).reshape(1, -1)
        traffic = observation[:, : self.ob_generator.traffic_dim]
        behavior = observation[:, self.ob_generator.traffic_dim :]
        if self.phase:
            phase_array = np.asarray(phase).reshape(1, -1)
            if self.one_hot:
                phase_feature = utils.idx2onehot(
                    phase_array, self.action_space.n
                ).astype(np.float32)
            else:
                phase_feature = phase_array.astype(np.float32)
            control = np.concatenate([traffic, phase_feature], axis=1)
        else:
            control = traffic
        return np.concatenate([control, behavior], axis=1).astype(np.float32)

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        super().link_agents(agents)
        if self is self._shared_leader:
            print(
                "[SharedDBHCriticFiLMPPOH8] linked_intersections={} "
                "traffic_dim={} behavior_dim={} actor_behavior_path=False "
                "critic_behavior_path=True pooled_rollouts=True "
                "per_intersection_gae=True identity_initialized_film=True "
                "only_signal_control={} disable_route_guidance={}".format(
                    len(self._linked_agents),
                    self.control_dim,
                    self.behavior_dim,
                    getattr(self.world, "only_signal_control", None),
                    getattr(self.world, "disable_route_guidance", None),
                )
            )

    @staticmethod
    def _masked_stats(values: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
        selected = values[mask]
        if selected.numel() == 0:
            return 0.0, 0.0
        return (
            float(selected.mean().cpu()),
            float(selected.std(unbiased=False).cpu()),
        )

    def _diagnostic_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        states: list[torch.Tensor] = []
        advantages: list[torch.Tensor] = []
        returns: list[torch.Tensor] = []
        with torch.no_grad():
            for agent in self._linked_agents:
                buffer = agent.buffer
                state = torch.tensor(
                    np.asarray(buffer.s), dtype=torch.float32, device=self.device
                )
                next_state = torch.tensor(
                    np.asarray(buffer.sp), dtype=torch.float32, device=self.device
                )
                reward = torch.tensor(
                    np.asarray(buffer.r), dtype=torch.float32, device=self.device
                )
                done = torch.tensor(
                    np.asarray(buffer.d), dtype=torch.float32, device=self.device
                )
                value = self.critic(state, train=False).squeeze(1)
                next_value = self.critic(next_state, train=False).squeeze(1)
                advantage, return_value = trajectory_gae(
                    reward,
                    done,
                    value,
                    next_value,
                    self.gamma,
                    self.gae_lambda,
                )
                states.append(state)
                advantages.append(advantage)
                returns.append(return_value)
        return (
            torch.cat(states, dim=0),
            torch.cat(advantages, dim=0),
            torch.cat(returns, dim=0),
        )

    def train(self) -> float:
        ready = bool(
            self is self._shared_leader
            and self._shared_link_complete
            and all(agent.buffer.ready() for agent in self._linked_agents)
        )
        diagnostic_batch = self._diagnostic_batch() if ready else None
        loss = super().train()
        if not ready or diagnostic_batch is None:
            return loss

        self._h8_update_count += 1
        if not (
            self._h8_update_count == 1
            or self._h8_update_count % self._h8_diagnostic_interval == 0
        ):
            return loss

        state, raw_advantage, return_value = diagnostic_batch
        with torch.no_grad():
            value_prediction = self.critic(state, train=False).squeeze(1)
            value_error = F.mse_loss(value_prediction, return_value)
            return_variance = return_value.var(unbiased=False)
            residual_variance = (return_value - value_prediction).var(unbiased=False)
            explained_variance = (
                1.0 - residual_variance / return_variance
                if float(return_variance) > 1e-12
                else torch.zeros((), device=self.device)
            )
            reliability = state[:, self.control_dim + 4]
            observed_mask = reliability > 0.0
            fallback_mask = ~observed_mask
            observed_adv_mean, observed_adv_std = self._masked_stats(
                raw_advantage, observed_mask
            )
            fallback_adv_mean, fallback_adv_std = self._masked_stats(
                raw_advantage, fallback_mask
            )
            diagnostic = self.critic.last_diagnostics
        print(
            "[SharedDBHCriticFiLMPPOH8Diagnostic] update={} "
            "reliability_mean={:.6f} observed_fraction={:.6f} "
            "gamma_abs_mean={:.6f} beta_abs_mean={:.6f} "
            "value_shift_abs_mean={:.6f} observed_value_shift_abs_mean={:.6f} "
            "fallback_value_shift_abs_max={:.6f} value_mse={:.6f} "
            "explained_variance={:.6f} observed_adv_mean={:.6f} "
            "observed_adv_std={:.6f} fallback_adv_mean={:.6f} "
            "fallback_adv_std={:.6f}".format(
                self._h8_update_count,
                float(diagnostic.get("reliability_mean", 0.0)),
                float(diagnostic.get("observed_fraction", 0.0)),
                float(diagnostic.get("gamma_abs_mean", 0.0)),
                float(diagnostic.get("beta_abs_mean", 0.0)),
                float(diagnostic.get("value_shift_abs_mean", 0.0)),
                float(diagnostic.get("observed_value_shift_abs_mean", 0.0)),
                float(diagnostic.get("fallback_value_shift_abs_max", 0.0)),
                float(value_error.cpu()),
                float(explained_variance.cpu()),
                observed_adv_mean,
                observed_adv_std,
                fallback_adv_mean,
                fallback_adv_std,
            )
        )
        return loss

