"""Phase-structured pressure-residual shared PPO for frozen H10."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.optim as optim

from common.registry import Registry
from utils.traffic import PhasePressureProvider

from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent


def _split_control_pressure(
    feature: torch.Tensor, control_dim: int, pressure_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    expected = int(control_dim) + int(pressure_dim)
    if feature.shape[-1] != expected:
        raise ValueError(
            f"H10 feature width mismatch: expected {expected}, got {feature.shape[-1]}"
        )
    return feature[..., :control_dim], feature[..., control_dim:]


class PhasePressureResidualPPOActor(PPOActor):
    """H4 actor plus one zero-initialized shared pressure coefficient."""

    def __init__(
        self,
        control_dim: int,
        pressure_dim: int,
        act_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
    ) -> None:
        if int(pressure_dim) != int(act_dim):
            raise ValueError("H10 requires exactly one pressure value per action")
        super().__init__(int(control_dim), int(act_dim), hidden1, hidden2)
        self.control_dim = int(control_dim)
        self.pressure_dim = int(pressure_dim)
        self.alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        control, pressure = _split_control_pressure(
            feature, self.control_dim, self.pressure_dim
        )
        base_logits = super()._forward(control)
        residual = self.alpha * pressure
        logits = base_logits + residual
        with torch.no_grad():
            base_log_prob = F.log_softmax(base_logits, dim=-1)
            candidate_log_prob = F.log_softmax(logits, dim=-1)
            base_prob = base_log_prob.exp()
            action_kl = torch.sum(
                base_prob * (base_log_prob - candidate_log_prob), dim=-1
            ).mean()
            self.last_diagnostics = {
                "alpha": float(self.alpha.detach().cpu()),
                "pressure_abs_mean": float(pressure.abs().mean().cpu()),
                "pressure_std": float(pressure.std(unbiased=False).cpu()),
                "residual_abs_mean": float(residual.abs().mean().cpu()),
                "residual_abs_max": float(residual.abs().max().cpu()),
                "action_kl_from_base": float(action_kl.cpu()),
            }
        return logits


class ControlOnlyPressurePPOCritic(PPOCritic):
    """Exact H4 critic while accepting the actor's augmented feature tensor."""

    def __init__(
        self,
        control_dim: int,
        pressure_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
    ) -> None:
        super().__init__(int(control_dim), hidden1, hidden2)
        self.control_dim = int(control_dim)
        self.pressure_dim = int(pressure_dim)

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        control, _ = _split_control_pressure(
            feature, self.control_dim, self.pressure_dim
        )
        return super()._forward(control)


@Registry.register_model("smoke_redesign_h10_shared_pressure_residual_ppo")
@Registry.register_model("exp_redesign_h10_shared_pressure_residual_ppo")
@Registry.register_model("confirm_redesign_h10_shared_pressure_residual_ppo")
@Registry.register_model("shared_pressure_residual_ppo")
class SharedPressureResidualPPOAgent(SharedPPOAgent):
    """Shared PPO with a read-only action-specific pressure logit residual."""

    def __init__(self, world, rank):
        initial_cpu_rng_state = torch.get_rng_state()
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        self.control_dim = int(self.ob_length)
        self.pressure_dim = int(self.action_space.n)
        hidden1 = int(model_param.get("hidden1", model_param.get("hidden_dim", 128)))
        hidden2 = int(model_param.get("hidden2", model_param.get("hidden_dim", 128)))
        normalization = str(model_param.get("h10_pressure_normalization", ""))
        if normalization != "per_intersection_max_abs_floor_1":
            raise ValueError("H10 pressure normalization must match the frozen transform")

        torch.set_rng_state(initial_cpu_rng_state)
        self.actor = PhasePressureResidualPPOActor(
            self.control_dim,
            self.pressure_dim,
            self.action_space.n,
            hidden1,
            hidden2,
        ).to(self.device)
        self.critic = ControlOnlyPressurePPOCritic(
            self.control_dim, self.pressure_dim, hidden1, hidden2
        ).to(self.device)
        self.actor_opt = optim.Adam(
            self.actor.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.ob_length = self.control_dim + self.pressure_dim
        self.pressure_provider = PhasePressureProvider(
            self.world,
            self.inter,
            log_interval_queries=int(
                model_param.get("h10_provider_log_interval_queries", 30)
            ),
        )
        self._cached_action_pressure: np.ndarray | None = None
        self._h10_update_count = 0
        self._h10_diagnostic_interval = max(
            1, int(model_param.get("h10_diagnostic_interval_updates", 20))
        )

    def _build_control_feature(self, ob, phase) -> np.ndarray:
        return PPOAgent._build_feature(self, ob, phase)

    def _build_feature(self, ob, phase) -> np.ndarray:
        control = self._build_control_feature(ob, phase)
        pressure = self.pressure_provider.get_pressure().reshape(1, -1)
        self._cached_action_pressure = pressure.reshape(-1).copy()
        return np.concatenate([control, pressure], axis=1).astype(np.float32)

    def remember(
        self,
        last_obs,
        last_phase,
        actions,
        actions_prob,
        rewards,
        obs,
        cur_phase,
        done,
        key,
    ) -> None:
        del key
        if self._cached_action_pressure is None:
            raise RuntimeError("H10 action pressure was not cached before remember")
        control = self._build_control_feature(last_obs, last_phase)
        state = np.concatenate(
            [control, self._cached_action_pressure.reshape(1, -1)], axis=1
        ).astype(np.float32)
        next_control = self._build_control_feature(obs, cur_phase)
        next_state = np.concatenate(
            [next_control, np.zeros((1, self.pressure_dim), dtype=np.float32)],
            axis=1,
        )

        action = int(np.asarray(actions).reshape(-1)[0])
        reward = float(np.asarray(rewards).reshape(-1)[0]) * self.reward_scale
        probabilities = (
            actions_prob.detach().cpu().numpy()
            if torch.is_tensor(actions_prob)
            else np.asarray(actions_prob)
        )
        probability = max(
            float(np.asarray(probabilities).reshape(1, -1)[0, action]), 1e-8
        )
        self.buffer.add(
            s=state.squeeze(0),
            a=action,
            old_logp=float(np.log(probability)),
            r=reward,
            d=bool(done),
            sp=next_state.squeeze(0),
        )
        self._cached_action_pressure = None

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        super().link_agents(agents)
        if self is self._shared_leader:
            print(
                "[SharedPressureResidualPPOH10] linked_intersections={} "
                "control_dim={} pressure_dim={} normalization={} "
                "zero_initialized_alpha=True critic_control_only=True "
                "pooled_rollouts=True per_intersection_gae=True "
                "only_signal_control={} disable_route_guidance={}".format(
                    len(self._linked_agents),
                    self.control_dim,
                    self.pressure_dim,
                    "per_intersection_max_abs_floor_1",
                    getattr(self.world, "only_signal_control", None),
                    getattr(self.world, "disable_route_guidance", None),
                )
            )

    def train(self) -> float:
        ready = bool(
            self is self._shared_leader
            and self._shared_link_complete
            and all(agent.buffer.ready() for agent in self._linked_agents)
        )
        loss = super().train()
        if ready:
            self._h10_update_count += 1
            if (
                self._h10_update_count == 1
                or self._h10_update_count % self._h10_diagnostic_interval == 0
            ):
                actor_diagnostic = getattr(self.actor, "last_diagnostics", {})
                providers = [agent.pressure_provider.snapshot() for agent in self._linked_agents]
                observed_intersections = sum(
                    int(item["query_count"] > 0) for item in providers
                )
                nonconstant_intersections = sum(
                    int(item["nonconstant_query_count"] > 0) for item in providers
                )
                preferred_phases = sorted(
                    {
                        phase
                        for item in providers
                        for phase in item["preferred_phases"]
                    }
                )
                print(
                    "[SharedPressureResidualPPOH10Diagnostic] update={} "
                    "alpha={:.9f} pressure_abs_mean={:.6f} "
                    "pressure_std={:.6f} residual_abs_mean={:.9f} "
                    "residual_abs_max={:.9f} action_kl_from_base={:.9f} "
                    "observed_intersections={} nonconstant_intersections={} "
                    "preferred_phases={}".format(
                        self._h10_update_count,
                        float(actor_diagnostic.get("alpha", 0.0)),
                        float(actor_diagnostic.get("pressure_abs_mean", 0.0)),
                        float(actor_diagnostic.get("pressure_std", 0.0)),
                        float(actor_diagnostic.get("residual_abs_mean", 0.0)),
                        float(actor_diagnostic.get("residual_abs_max", 0.0)),
                        float(actor_diagnostic.get("action_kl_from_base", 0.0)),
                        observed_intersections,
                        nonconstant_intersections,
                        preferred_phases,
                    )
                )
        return loss
