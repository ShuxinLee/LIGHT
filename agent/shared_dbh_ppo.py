"""Behavior-conditioned parameter-shared PPO for the frozen H6 protocol.

H6 preserves the H4 shared PPO optimizer and per-intersection GAE boundaries.
It adds the H5 reliability-aware behavior context through identity-initialized
FiLM modules, without changing action, reward, OD, or route paths.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.optim as optim

from common.registry import Registry

from . import utils
from .dbh_ppo_v2 import (
    LaneCountBehaviorObservation,
    LaneCountFiLMPPOActor,
    LaneCountFiLMPPOCritic,
)
from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent


@Registry.register_model("smoke_redesign_h6_shared_dbh_film_ppo")
@Registry.register_model("exp_redesign_h6_shared_dbh_film_ppo")
@Registry.register_model("confirm_redesign_h6_shared_dbh_film_ppo")
@Registry.register_model("shared_dbh_film_ppo")
class SharedDBHFiLMPPOAgent(SharedPPOAgent):
    """Shared PPO conditioned on observed, reliability-weighted behavior context."""

    def __init__(self, world, rank):
        initial_cpu_rng_state = torch.get_rng_state()
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"], primary="setting", fallback="model_setting"
        )
        self._h6_model_param = model_param
        self._rebuild_h6_observation()
        phase_dim = self.action_space.n if self.phase and self.one_hot else int(self.phase)
        self.control_dim = self.ob_generator.traffic_dim + phase_dim
        self.behavior_dim = self.ob_generator.behavior_dim
        self.ob_length = self.control_dim + self.behavior_dim
        hidden1 = int(model_param.get("hidden1", model_param.get("hidden_dim", 128)))
        hidden2 = int(model_param.get("hidden2", model_param.get("hidden_dim", 128)))
        film_scale = float(model_param.get("film_scale", 0.25))

        # Recreate the H4 control-only initialization. PPOAgent temporarily sees
        # the globally enabled behavior append, so its first network has a wider
        # input and cannot be the paired baseline initialization.
        torch.set_rng_state(initial_cpu_rng_state)
        baseline_actor = PPOActor(
            self.control_dim, self.action_space.n, hidden1, hidden2
        )
        baseline_critic = PPOCritic(self.control_dim, hidden1, hidden2)
        # The additional behavior modules are initialized in a forked RNG scope,
        # preserving the paired baseline's action-sampling RNG stream.
        with torch.random.fork_rng(devices=[]):
            candidate_actor = LaneCountFiLMPPOActor(
                self.control_dim,
                self.behavior_dim,
                self.action_space.n,
                hidden1,
                hidden2,
                film_scale,
            )
            candidate_critic = LaneCountFiLMPPOCritic(
                self.control_dim,
                self.behavior_dim,
                hidden1,
                hidden2,
                film_scale,
            )
        self.actor = candidate_actor.to(self.device)
        self.critic = candidate_critic.to(self.device)
        for name in ("fc1", "fc2", "out"):
            getattr(self.actor, name).load_state_dict(getattr(baseline_actor, name).state_dict())
            getattr(self.critic, name).load_state_dict(getattr(baseline_critic, name).state_dict())
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)
        self._h6_update_count = 0
        self._h6_diagnostic_interval = max(
            1, int(model_param.get("h6_diagnostic_interval_updates", 20))
        )

    def _rebuild_h6_observation(self) -> None:
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        self.ob_generator = LaneCountBehaviorObservation(
            self.world, self.inter, self._h6_model_param
        )

    def reset(self):
        super().reset()
        self._rebuild_h6_observation()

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
                "[SharedDBHFiLMPPOH6] linked_intersections={} traffic_dim={} "
                "behavior_dim={} pooled_rollouts=True per_intersection_gae=True "
                "identity_initialized_film=True only_signal_control={} "
                "disable_route_guidance={}".format(
                    len(self._linked_agents),
                    self.control_dim,
                    self.behavior_dim,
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
            self._h6_update_count += 1
            if (
                self._h6_update_count == 1
                or self._h6_update_count % self._h6_diagnostic_interval == 0
            ):
                diagnostics = getattr(self.actor, "last_diagnostics", {})
                print(
                    "[SharedDBHFiLMPPOH6Diagnostic] update={} reliability_mean={:.6f} "
                    "gamma_abs_mean={:.6f} beta_abs_mean={:.6f}".format(
                        self._h6_update_count,
                        float(diagnostics.get("reliability_mean", 0.0)),
                        float(diagnostics.get("gamma_abs_mean", 0.0)),
                        float(diagnostics.get("beta_abs_mean", 0.0)),
                    )
                )
        return loss
