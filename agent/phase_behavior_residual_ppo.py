"""Minimal local PPO with an actor-only phase-aligned behavior residual."""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.optim as optim

from common.registry import Registry
from utils.behavior.phase_vtype_provider import PhaseVTypeBehaviorProvider

from .ppo import PPOAgent, _get_param
from .shared_phase_behavior_residual_ppo import (
    ControlOnlyPhaseBehaviorPPOCritic,
    PhaseBehaviorResidualPPOActor,
)


@Registry.register_model("phase_behavior_residual_ppo")
class PhaseBehaviorResidualPPOAgent(PPOAgent):
    """Keep local PPO intact and add one zero-initialized residual per phase."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        self.behavior_count_scale = float(model_param.get("b24_count_scale", 20.0))
        self.behavior_hidden = int(model_param.get("b24_phase_hidden", 16))
        if self.behavior_count_scale != 20.0:
            raise ValueError("B24 count scale is frozen at 20.0")
        if self.behavior_hidden != 16:
            raise ValueError("B24 phase hidden width is frozen at 16")

        self.control_dim = int(self.ob_length)
        self.phase_feature_dim = 4
        self.phase_behavior_dim = self.action_space.n * self.phase_feature_dim
        hidden1 = int(model_param.get("hidden1", model_param.get("hidden_dim", 128)))
        hidden2 = int(model_param.get("hidden2", model_param.get("hidden_dim", 128)))

        actor_state = {
            name: value.detach().clone() for name, value in self.actor.state_dict().items()
        }
        critic_state = {
            name: value.detach().clone() for name, value in self.critic.state_dict().items()
        }
        rng_after_ppo = torch.get_rng_state().clone()
        actor = PhaseBehaviorResidualPPOActor(
            self.control_dim,
            self.action_space.n,
            hidden1,
            hidden2,
            self.behavior_hidden,
            self.phase_feature_dim,
        )
        critic = ControlOnlyPhaseBehaviorPPOCritic(
            self.control_dim,
            self.action_space.n,
            hidden1,
            hidden2,
            self.phase_feature_dim,
        )
        actor.fc1.load_state_dict({
            key.removeprefix("fc1."): value
            for key, value in actor_state.items() if key.startswith("fc1.")
        })
        actor.fc2.load_state_dict({
            key.removeprefix("fc2."): value
            for key, value in actor_state.items() if key.startswith("fc2.")
        })
        actor.out.load_state_dict({
            key.removeprefix("out."): value
            for key, value in actor_state.items() if key.startswith("out.")
        })
        critic.load_state_dict(critic_state)
        torch.set_rng_state(rng_after_ppo)

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)
        self.ob_length = self.control_dim + self.phase_behavior_dim
        self._cached_phase_behavior: np.ndarray | None = None
        self._diagnostic_updates = 0
        self._diagnostic_interval = max(
            1, int(model_param.get("b24_diagnostic_interval_updates", 20))
        )
        self._provider_settings = {
            "type_map": model_param.get("b24_online_vtype_type_map"),
            "count_scale": self.behavior_count_scale,
            "strict_unknown_types": bool(model_param.get("b24_strict_unknown_types", True)),
            "log_interval_queries": int(model_param.get("b24_provider_log_interval_queries", 0)),
        }
        self._reset_provider()

    def _reset_provider(self) -> None:
        self.phase_behavior_provider = PhaseVTypeBehaviorProvider(
            self.world,
            self.inter,
            **self._provider_settings,
        )
        self._cached_phase_behavior = None

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "_provider_settings"):
            self._reset_provider()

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
            raise RuntimeError("B24 behavior tensor was not cached before remember")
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
        probability = max(float(np.asarray(probabilities).reshape(1, -1)[0, action]), 1e-8)
        self.buffer.add(
            s=state.squeeze(0),
            a=action,
            old_logp=float(np.log(probability)),
            r=reward,
            d=bool(done),
            sp=next_state.squeeze(0),
        )
        self._cached_phase_behavior = None

    def train(self) -> float:
        ready = self.buffer.ready()
        loss = super().train()
        if ready:
            self._diagnostic_updates += 1
            if self._diagnostic_updates == 1 or self._diagnostic_updates % self._diagnostic_interval == 0:
                diagnostic = {
                    "rank": self.rank,
                    "update": self._diagnostic_updates,
                    **self.phase_behavior_provider.snapshot(),
                    **dict(getattr(self.actor, "last_diagnostics", {})),
                }
                print(
                    "[PhaseBehaviorResidualPPOB24Diagnostic] "
                    + json.dumps(diagnostic, sort_keys=True, separators=(",", ":"))
                )
        return loss
