"""Phase-conditioned behavior-service residual for frozen H17."""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.optim as optim

from common.registry import Registry
from utils.behavior.phase_vtype_provider import PhaseVTypeBehaviorProvider

from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent


def split_control_phase_behavior(
    feature: torch.Tensor,
    control_dim: int,
    action_count: int,
    phase_feature_dim: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected = int(control_dim) + int(action_count) * int(phase_feature_dim)
    if feature.shape[-1] != expected:
        raise ValueError(
            f"H17 feature width mismatch: expected {expected}, got {feature.shape[-1]}"
        )
    control = feature[..., :control_dim]
    phase_behavior = feature[..., control_dim:].reshape(
        *feature.shape[:-1], int(action_count), int(phase_feature_dim)
    )
    return control, phase_behavior


class PhaseBehaviorResidualPPOActor(PPOActor):
    """Exact H4 actor plus one shared zero-initialized phase residual head."""

    def __init__(
        self,
        control_dim: int,
        action_count: int,
        hidden1: int = 128,
        hidden2: int = 128,
        phase_hidden: int = 16,
        phase_feature_dim: int = 4,
    ) -> None:
        super().__init__(int(control_dim), int(action_count), hidden1, hidden2)
        self.control_dim = int(control_dim)
        self.action_count = int(action_count)
        self.phase_feature_dim = int(phase_feature_dim)
        self.phase_hidden = nn.Linear(self.phase_feature_dim, int(phase_hidden))
        self.phase_out = nn.Linear(int(phase_hidden), 1)
        nn.init.zeros_(self.phase_out.weight)
        nn.init.zeros_(self.phase_out.bias)
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        control, phase_behavior = split_control_phase_behavior(
            feature,
            self.control_dim,
            self.action_count,
            self.phase_feature_dim,
        )
        base_logits = super()._forward(control)
        hidden = F.relu(self.phase_hidden(phase_behavior))
        residual = self.phase_out(hidden).squeeze(-1)
        logits = base_logits + residual
        with torch.no_grad():
            base_log_prob = F.log_softmax(base_logits, dim=-1)
            candidate_log_prob = F.log_softmax(logits, dim=-1)
            action_kl = torch.sum(
                base_log_prob.exp() * (base_log_prob - candidate_log_prob), dim=-1
            ).mean()
            self.last_diagnostics = {
                "phase_behavior_abs_mean": float(phase_behavior.abs().mean().cpu()),
                "phase_behavior_std": float(
                    phase_behavior.std(unbiased=False).cpu()
                ),
                "residual_abs_mean": float(residual.abs().mean().cpu()),
                "residual_abs_max": float(residual.abs().max().cpu()),
                "residual_std": float(residual.std(unbiased=False).cpu()),
                "action_kl_from_base": float(action_kl.cpu()),
                "phase_out_weight_norm": float(self.phase_out.weight.norm().cpu()),
                "phase_out_bias_abs": float(self.phase_out.bias.abs().mean().cpu()),
            }
        return logits


class ControlOnlyPhaseBehaviorPPOCritic(PPOCritic):
    """Exact H4 critic that ignores the appended H17 actor features."""

    def __init__(
        self,
        control_dim: int,
        action_count: int,
        hidden1: int = 128,
        hidden2: int = 128,
        phase_feature_dim: int = 4,
    ) -> None:
        super().__init__(int(control_dim), hidden1, hidden2)
        self.control_dim = int(control_dim)
        self.action_count = int(action_count)
        self.phase_feature_dim = int(phase_feature_dim)

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        control, _ = split_control_phase_behavior(
            feature,
            self.control_dim,
            self.action_count,
            self.phase_feature_dim,
        )
        return super()._forward(control)


@Registry.register_model("smoke_redesign_h17_shared_phase_behavior_residual_ppo")
@Registry.register_model("exp_redesign_h17_shared_phase_behavior_residual_ppo")
@Registry.register_model("confirm_redesign_h17_shared_phase_behavior_residual_ppo")
@Registry.register_model("shared_phase_behavior_residual_ppo")
class SharedPhaseBehaviorResidualPPOAgent(SharedPPOAgent):
    """Shared PPO with current phase-aligned vType logit residuals."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        count_scale = float(model_param.get("h17_count_scale", 0.0))
        phase_hidden = int(model_param.get("h17_phase_hidden", 0))
        if count_scale != 20.0:
            raise ValueError("H17 count scale must match the frozen value 20.0")
        if phase_hidden != 16:
            raise ValueError("H17 phase hidden width must match the frozen value 16")

        self.control_dim = int(self.ob_length)
        self.phase_feature_dim = 4
        self.phase_behavior_dim = int(self.action_space.n) * self.phase_feature_dim
        hidden1 = int(model_param.get("hidden1", model_param.get("hidden_dim", 128)))
        hidden2 = int(model_param.get("hidden2", model_param.get("hidden_dim", 128)))

        base_actor_state = {
            name: value.detach().clone() for name, value in self.actor.state_dict().items()
        }
        base_critic_state = {
            name: value.detach().clone() for name, value in self.critic.state_dict().items()
        }
        rng_after_h4 = torch.get_rng_state().clone()
        actor = PhaseBehaviorResidualPPOActor(
            self.control_dim,
            self.action_space.n,
            hidden1,
            hidden2,
            phase_hidden,
            self.phase_feature_dim,
        )
        critic = ControlOnlyPhaseBehaviorPPOCritic(
            self.control_dim,
            self.action_space.n,
            hidden1,
            hidden2,
            self.phase_feature_dim,
        )
        actor.fc1.load_state_dict(
            {key.removeprefix("fc1."): value for key, value in base_actor_state.items() if key.startswith("fc1.")}
        )
        actor.fc2.load_state_dict(
            {key.removeprefix("fc2."): value for key, value in base_actor_state.items() if key.startswith("fc2.")}
        )
        actor.out.load_state_dict(
            {key.removeprefix("out."): value for key, value in base_actor_state.items() if key.startswith("out.")}
        )
        critic.load_state_dict(base_critic_state)
        torch.set_rng_state(rng_after_h4)

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.actor_opt = optim.Adam(
            self.actor.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.ob_length = self.control_dim + self.phase_behavior_dim
        self.phase_behavior_provider = PhaseVTypeBehaviorProvider(
            self.world,
            self.inter,
            type_map=model_param.get("h17_online_vtype_type_map"),
            count_scale=count_scale,
            strict_unknown_types=bool(
                model_param.get("h17_strict_unknown_types", True)
            ),
            log_interval_queries=int(
                model_param.get("h17_provider_log_interval_queries", 240)
            ),
        )
        self._cached_phase_behavior: np.ndarray | None = None
        self._h17_update_count = 0
        self._h17_diagnostic_interval = max(
            1, int(model_param.get("h17_diagnostic_interval_updates", 20))
        )

    def _build_control_feature(self, ob, phase) -> np.ndarray:
        return PPOAgent._build_feature(self, ob, phase)

    def _build_feature(self, ob, phase) -> np.ndarray:
        control = self._build_control_feature(ob, phase)
        phase_behavior = self.phase_behavior_provider.get_phase_behavior()
        self._cached_phase_behavior = phase_behavior.reshape(-1).copy()
        return np.concatenate(
            [control, phase_behavior.reshape(1, -1)], axis=1
        ).astype(np.float32)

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
        if self._cached_phase_behavior is None:
            raise RuntimeError("H17 phase behavior was not cached before remember")
        control = self._build_control_feature(last_obs, last_phase)
        state = np.concatenate(
            [control, self._cached_phase_behavior.reshape(1, -1)], axis=1
        ).astype(np.float32)
        next_control = self._build_control_feature(obs, cur_phase)
        next_state = np.concatenate(
            [next_control, np.zeros((1, self.phase_behavior_dim), dtype=np.float32)],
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
        self._cached_phase_behavior = None

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        super().link_agents(agents)
        if self is self._shared_leader:
            print(
                "[SharedPhaseBehaviorResidualPPOH17] linked_intersections={} "
                "control_dim={} actions={} phase_feature_dim={} phase_hidden=16 "
                "zero_initialized_residual=True critic_control_only=True "
                "pooled_rollouts=True per_intersection_gae=True "
                "source=ONLINE_CURRENT_PHASE_VTYPE only_signal_control={} "
                "disable_route_guidance={}".format(
                    len(self._linked_agents),
                    self.control_dim,
                    self.action_space.n,
                    self.phase_feature_dim,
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
            self._h17_update_count += 1
            if (
                self._h17_update_count == 1
                or self._h17_update_count % self._h17_diagnostic_interval == 0
            ):
                actor_diagnostic = dict(getattr(self.actor, "last_diagnostics", {}))
                provider_snapshots = [
                    agent.phase_behavior_provider.snapshot()
                    for agent in self._linked_agents
                ]
                labels = ("calm", "neutral", "aggressive")
                type_totals = {
                    label: sum(
                        int(item["type_counts"].get(label, 0))
                        for item in provider_snapshots
                    )
                    for label in labels
                }
                spatial_mixtures = set()
                for item in provider_snapshots:
                    total = sum(
                        int(item["type_counts"].get(label, 0)) for label in labels
                    )
                    if total > 0:
                        spatial_mixtures.add(
                            tuple(
                                round(
                                    int(item["type_counts"].get(label, 0)) / total,
                                    4,
                                )
                                for label in labels
                            )
                        )
                topology_valid = all(
                    agent.phase_behavior_provider.topology_snapshot()["topology_valid"]
                    for agent in self._linked_agents
                )
                diagnostic = {
                    "update": self._h17_update_count,
                    **actor_diagnostic,
                    "provider_count": len(provider_snapshots),
                    "observed_intersections": sum(
                        int(item["observed_query_count"] > 0)
                        for item in provider_snapshots
                    ),
                    "nonconstant_action_intersections": sum(
                        int(item["nonconstant_action_query_count"] > 0)
                        for item in provider_snapshots
                    ),
                    "all_three_labels_intersections": sum(
                        int(item["all_three_labels_observed"])
                        for item in provider_snapshots
                    ),
                    "all_three_labels_observed": all(
                        type_totals[label] > 0 for label in labels
                    ),
                    "calm_count": type_totals["calm"],
                    "neutral_count": type_totals["neutral"],
                    "aggressive_count": type_totals["aggressive"],
                    "temporal_variation_intersections": sum(
                        int(item["temporal_variation"])
                        for item in provider_snapshots
                    ),
                    "spatial_mixture_count": len(spatial_mixtures),
                    "spatial_variation": len(spatial_mixtures) > 1,
                    "reconciliation_failures": sum(
                        int(item["reconciliation_failures"])
                        for item in provider_snapshots
                    ),
                    "unknown_type_count": sum(
                        sum(int(value) for value in item["unknown_type_counts"].values())
                        for item in provider_snapshots
                    ),
                    "read_only_all": all(
                        item["read_only"] for item in provider_snapshots
                    ),
                    "current_step_only_all": all(
                        item["current_step_only"] for item in provider_snapshots
                    ),
                    "query_count_min": min(
                        int(item["query_count"]) for item in provider_snapshots
                    ),
                    "query_count_max": max(
                        int(item["query_count"]) for item in provider_snapshots
                    ),
                    "topology_valid": topology_valid,
                }
                print(
                    "[SharedPhaseBehaviorResidualPPOH17Diagnostic] "
                    + json.dumps(diagnostic, sort_keys=True, separators=(",", ":"))
                )
        return loss
