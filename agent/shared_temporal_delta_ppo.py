"""Causal temporal-delta shared PPO for the frozen H11 experiment."""

from __future__ import annotations

from collections.abc import Sequence
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.optim as optim

from common.registry import Registry

from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent


def causal_lane_count_delta(
    current: np.ndarray,
    previous: np.ndarray | None,
    scale: float = 20.0,
) -> np.ndarray:
    """Return the frozen bounded one-step causal lane-count difference."""
    current_array = np.asarray(current, dtype=np.float32).reshape(-1)
    if not np.isfinite(current_array).all():
        raise ValueError("H11 current lane count contains a non-finite value")
    if float(scale) != 20.0:
        raise ValueError("H11 delta scale is frozen at 20.0")
    if previous is None:
        return np.zeros_like(current_array, dtype=np.float32)
    previous_array = np.asarray(previous, dtype=np.float32).reshape(-1)
    if previous_array.shape != current_array.shape:
        raise ValueError(
            "H11 previous/current lane-count shapes differ: "
            f"{previous_array.shape} != {current_array.shape}"
        )
    if not np.isfinite(previous_array).all():
        raise ValueError("H11 previous lane count contains a non-finite value")
    delta = np.clip(
        (current_array - previous_array) / float(scale), -1.0, 1.0
    )
    return delta.astype(np.float32, copy=False)


def _split_control_delta(
    feature: torch.Tensor, control_dim: int, delta_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    expected = int(control_dim) + int(delta_dim)
    if feature.shape[-1] != expected:
        raise ValueError(
            f"H11 feature width mismatch: expected {expected}, got {feature.shape[-1]}"
        )
    return feature[..., :control_dim], feature[..., control_dim:]


class TemporalDeltaPPOActor(PPOActor):
    """H4 actor with zero-initialized logical first-layer delta columns."""

    def __init__(
        self,
        control_dim: int,
        delta_dim: int,
        act_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
    ) -> None:
        super().__init__(int(control_dim), int(act_dim), hidden1, hidden2)
        self.control_dim = int(control_dim)
        self.delta_dim = int(delta_dim)
        rng_after_base = torch.get_rng_state()
        self.delta_fc1 = nn.Linear(self.delta_dim, hidden1, bias=False)
        nn.init.zeros_(self.delta_fc1.weight)
        torch.set_rng_state(rng_after_base)
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        control, delta = _split_control_delta(
            feature, self.control_dim, self.delta_dim
        )
        base_hidden = self.fc1(control)
        delta_hidden = self.delta_fc1(delta)
        base_logits = self.out(F.relu(self.fc2(F.relu(base_hidden))))
        logits = self.out(F.relu(self.fc2(F.relu(base_hidden + delta_hidden))))
        with torch.no_grad():
            base_log_prob = F.log_softmax(base_logits, dim=-1)
            candidate_log_prob = F.log_softmax(logits, dim=-1)
            base_prob = base_log_prob.exp()
            action_kl = torch.sum(
                base_prob * (base_log_prob - candidate_log_prob), dim=-1
            ).mean()
            self.last_diagnostics = {
                "delta_abs_mean": float(delta.abs().mean().cpu()),
                "delta_std": float(delta.std(unbiased=False).cpu()),
                "temporal_column_norm": float(
                    self.delta_fc1.weight.norm().detach().cpu()
                ),
                "temporal_shift_abs_mean": float(
                    (logits - base_logits).abs().mean().cpu()
                ),
                "action_kl_from_control_only": float(action_kl.cpu()),
            }
        return logits


class TemporalDeltaPPOCritic(PPOCritic):
    """H4 critic with zero-initialized logical first-layer delta columns."""

    def __init__(
        self,
        control_dim: int,
        delta_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
    ) -> None:
        super().__init__(int(control_dim), hidden1, hidden2)
        self.control_dim = int(control_dim)
        self.delta_dim = int(delta_dim)
        rng_after_base = torch.get_rng_state()
        self.delta_fc1 = nn.Linear(self.delta_dim, hidden1, bias=False)
        nn.init.zeros_(self.delta_fc1.weight)
        torch.set_rng_state(rng_after_base)
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        control, delta = _split_control_delta(
            feature, self.control_dim, self.delta_dim
        )
        base_hidden = self.fc1(control)
        delta_hidden = self.delta_fc1(delta)
        base_value = self.out(F.relu(self.fc2(F.relu(base_hidden))))
        value = self.out(F.relu(self.fc2(F.relu(base_hidden + delta_hidden))))
        with torch.no_grad():
            self.last_diagnostics = {
                "delta_abs_mean": float(delta.abs().mean().cpu()),
                "delta_std": float(delta.std(unbiased=False).cpu()),
                "temporal_column_norm": float(
                    self.delta_fc1.weight.norm().detach().cpu()
                ),
                "temporal_shift_abs_mean": float(
                    (value - base_value).abs().mean().cpu()
                ),
            }
        return value


@Registry.register_model("smoke_redesign_h11_shared_temporal_delta_ppo")
@Registry.register_model("exp_redesign_h11_shared_temporal_delta_ppo")
@Registry.register_model("confirm_redesign_h11_shared_temporal_delta_ppo")
@Registry.register_model("shared_temporal_delta_ppo")
class SharedTemporalDeltaPPOAgent(SharedPPOAgent):
    """Shared PPO augmented only with one-step causal lane-count differences."""

    def __init__(self, world, rank):
        initial_cpu_rng_state = torch.get_rng_state()
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        self.control_dim = int(self.ob_length)
        self.delta_dim = int(self.ob_generator.ob_length)
        self.delta_scale = float(model_param.get("h11_delta_scale", 0.0))
        if self.delta_scale != 20.0:
            raise ValueError("H11 delta scale must match the frozen value 20.0")
        clip_bounds = list(model_param.get("h11_delta_clip", []))
        if clip_bounds != [-1.0, 1.0]:
            raise ValueError("H11 delta clip must match the frozen [-1.0, 1.0]")
        hidden1 = int(model_param.get("hidden1", model_param.get("hidden_dim", 128)))
        hidden2 = int(model_param.get("hidden2", model_param.get("hidden_dim", 128)))

        torch.set_rng_state(initial_cpu_rng_state)
        self.actor = TemporalDeltaPPOActor(
            self.control_dim,
            self.delta_dim,
            self.action_space.n,
            hidden1,
            hidden2,
        ).to(self.device)
        self.critic = TemporalDeltaPPOCritic(
            self.control_dim, self.delta_dim, hidden1, hidden2
        ).to(self.device)
        self.actor_opt = optim.Adam(
            self.actor.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.ob_length = self.control_dim + self.delta_dim
        self._previous_lane_count: np.ndarray | None = None
        self._cached_action_lane_count: np.ndarray | None = None
        self._cached_action_delta: np.ndarray | None = None
        self._delta_query_count = 0
        self._delta_finite_query_count = 0
        self._delta_nonconstant_query_count = 0
        self._delta_positive_query_count = 0
        self._delta_negative_query_count = 0
        self._h11_update_count = 0
        self._h11_log_interval_queries = max(
            1, int(model_param.get("h11_log_interval_queries", 30))
        )
        self._h11_diagnostic_interval = max(
            1, int(model_param.get("h11_diagnostic_interval_updates", 20))
        )

    @staticmethod
    def _lane_count_vector(ob) -> np.ndarray:
        values = np.asarray(ob, dtype=np.float32).reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError("H11 lane-count observation contains non-finite values")
        return values

    def _build_control_feature(self, ob, phase) -> np.ndarray:
        return PPOAgent._build_feature(self, ob, phase)

    def _record_delta(self, delta: np.ndarray) -> None:
        self._delta_query_count += 1
        self._delta_finite_query_count += int(np.isfinite(delta).all())
        self._delta_nonconstant_query_count += int(np.any(np.abs(delta) > 0.0))
        self._delta_positive_query_count += int(np.any(delta > 0.0))
        self._delta_negative_query_count += int(np.any(delta < 0.0))
        if (
            self._delta_query_count == 1
            or self._delta_query_count % self._h11_log_interval_queries == 0
        ):
            print(
                "[TemporalDeltaH11] "
                + json.dumps(self.temporal_snapshot(), sort_keys=True)
            )

    def temporal_snapshot(self) -> dict[str, object]:
        return {
            "intersection_id": str(self.inter.id),
            "query_count": self._delta_query_count,
            "finite_query_count": self._delta_finite_query_count,
            "nonconstant_query_count": self._delta_nonconstant_query_count,
            "positive_query_count": self._delta_positive_query_count,
            "negative_query_count": self._delta_negative_query_count,
            "delta_scale": self.delta_scale,
            "delta_clip": [-1.0, 1.0],
            "source": "causal_action_time_lane_count_observation",
            "read_only": True,
        }

    def _action_delta(self, ob) -> np.ndarray:
        current = self._lane_count_vector(ob)
        if (
            self._cached_action_lane_count is not None
            and self._cached_action_delta is not None
            and np.array_equal(current, self._cached_action_lane_count)
        ):
            return self._cached_action_delta.copy()
        delta = causal_lane_count_delta(
            current, self._previous_lane_count, self.delta_scale
        )
        self._cached_action_lane_count = current.copy()
        self._cached_action_delta = delta.copy()
        self._record_delta(delta)
        return delta

    def _build_feature(self, ob, phase) -> np.ndarray:
        control = self._build_control_feature(ob, phase)
        delta = self._action_delta(ob).reshape(1, -1)
        return np.concatenate([control, delta], axis=1).astype(np.float32)

    def reset(self) -> None:
        super().reset()
        self._previous_lane_count = None
        self._cached_action_lane_count = None
        self._cached_action_delta = None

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
        current = self._lane_count_vector(last_obs)
        if self._cached_action_delta is None or self._cached_action_lane_count is None:
            raise RuntimeError("H11 action-time delta was not cached before remember")
        if not np.array_equal(current, self._cached_action_lane_count):
            raise RuntimeError("H11 cached action observation does not match remember state")
        next_lane_count = self._lane_count_vector(obs)
        next_delta = causal_lane_count_delta(
            next_lane_count, current, self.delta_scale
        )
        control = self._build_control_feature(last_obs, last_phase)
        state = np.concatenate(
            [control, self._cached_action_delta.reshape(1, -1)], axis=1
        ).astype(np.float32)
        next_control = self._build_control_feature(obs, cur_phase)
        next_state = np.concatenate(
            [next_control, next_delta.reshape(1, -1)], axis=1
        ).astype(np.float32)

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
        self._previous_lane_count = current.copy()
        self._cached_action_lane_count = None
        self._cached_action_delta = None

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        super().link_agents(agents)
        if self is self._shared_leader:
            print(
                "[SharedTemporalDeltaPPOH11] linked_intersections={} "
                "control_dim={} delta_dim={} delta_scale={} delta_clip=[-1,1] "
                "zero_initialized_actor_columns=True "
                "zero_initialized_critic_columns=True causal_cache=True "
                "pooled_rollouts=True per_intersection_gae=True "
                "only_signal_control={} disable_route_guidance={}".format(
                    len(self._linked_agents),
                    self.control_dim,
                    self.delta_dim,
                    self.delta_scale,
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
            self._h11_update_count += 1
            if (
                self._h11_update_count == 1
                or self._h11_update_count % self._h11_diagnostic_interval == 0
            ):
                actor_diag = getattr(self.actor, "last_diagnostics", {})
                critic_diag = getattr(self.critic, "last_diagnostics", {})
                snapshots = [
                    agent.temporal_snapshot() for agent in self._linked_agents
                ]
                observed = sum(int(item["query_count"] > 0) for item in snapshots)
                nonconstant = sum(
                    int(item["nonconstant_query_count"] > 0) for item in snapshots
                )
                positive = sum(
                    int(item["positive_query_count"] > 0) for item in snapshots
                )
                negative = sum(
                    int(item["negative_query_count"] > 0) for item in snapshots
                )
                print(
                    "[SharedTemporalDeltaPPOH11Diagnostic] update={} "
                    "delta_abs_mean={:.6f} delta_std={:.6f} "
                    "actor_temporal_column_norm={:.9f} "
                    "critic_temporal_column_norm={:.9f} "
                    "actor_temporal_shift_abs_mean={:.9f} "
                    "critic_temporal_shift_abs_mean={:.9f} "
                    "action_kl_from_control_only={:.9f} "
                    "observed_intersections={} nonconstant_intersections={} "
                    "positive_intersections={} negative_intersections={}".format(
                        self._h11_update_count,
                        float(actor_diag.get("delta_abs_mean", 0.0)),
                        float(actor_diag.get("delta_std", 0.0)),
                        float(actor_diag.get("temporal_column_norm", 0.0)),
                        float(critic_diag.get("temporal_column_norm", 0.0)),
                        float(actor_diag.get("temporal_shift_abs_mean", 0.0)),
                        float(critic_diag.get("temporal_shift_abs_mean", 0.0)),
                        float(actor_diag.get("action_kl_from_control_only", 0.0)),
                        observed,
                        nonconstant,
                        positive,
                        negative,
                    )
                )
        return loss

