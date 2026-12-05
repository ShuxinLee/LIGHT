"""H9 shared FiLM PPO using current local SUMO vType composition.

H9 is a controlled information-support upper bound.  It reuses the exact H6
actor, critic, optimizer, reward, and signal action implementation.  Only the
behavior provider changes from sparse external records to current incoming-lane
vehicle types in the frozen typed-route scenario.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from torch.nn import functional as F

from common.registry import Registry
from utils.behavior.online_vtype_provider import OnlineVTypeBehaviorProvider

from .dbh_ppo_v2 import LaneCountBehaviorObservation, reliability_aware_behavior_context
from .shared_dbh_ppo import SharedDBHFiLMPPOAgent
from .shared_ppo import SharedPPOAgent


class OnlineVTypeLaneCountBehaviorObservation(LaneCountBehaviorObservation):
    """Keep H6 lane counts and use the H9 read-only current-vType provider."""

    def __init__(self, world, intersection, model_param, provider):
        super().__init__(world, intersection, model_param)
        self.provider = provider

    def generate(self) -> np.ndarray:
        counts = np.asarray(self.count_generator.generate(), dtype=np.float32).reshape(-1)
        sim_time_getter = getattr(self.world, "get_current_time", None)
        sim_time = sim_time_getter() if callable(sim_time_getter) else 0.0
        behavior = self.provider.get_behavior(self.intersection.id, sim_time)
        context = reliability_aware_behavior_context(
            behavior,
            max_trip_count=float(self.model_param.get("behavior_max_trip_count", 20.0)),
        )
        return np.concatenate([counts, context]).astype(np.float32)


@Registry.register_model("smoke_redesign_h9_shared_dbh_online_vtype_film_ppo")
@Registry.register_model("exp_redesign_h9_shared_dbh_online_vtype_film_ppo")
@Registry.register_model("confirm_redesign_h9_shared_dbh_online_vtype_film_ppo")
@Registry.register_model("shared_dbh_online_vtype_film_ppo")
class SharedDBHOnlineVTypeFiLMPPOAgent(SharedDBHFiLMPPOAgent):
    """H6 architecture conditioned on synchronized current local vType shares."""

    def _provider(self) -> OnlineVTypeBehaviorProvider:
        provider = getattr(self.world, "_h9_online_vtype_behavior_provider", None)
        if provider is None:
            provider = OnlineVTypeBehaviorProvider(
                self.world,
                type_map=self._h6_model_param.get("h9_online_vtype_type_map"),
                strict_unknown_types=bool(
                    self._h6_model_param.get("h9_strict_unknown_types", True)
                ),
                log_interval_queries=int(
                    self._h6_model_param.get("h9_provider_log_interval_queries", 240)
                ),
            )
            self.world._h9_online_vtype_behavior_provider = provider
        return provider

    def _rebuild_h6_observation(self) -> None:
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        self.ob_generator = OnlineVTypeLaneCountBehaviorObservation(
            self.world, self.inter, self._h6_model_param, self._provider()
        )

    def link_agents(self, agents) -> None:
        SharedPPOAgent.link_agents(self, agents)
        if self is self._shared_leader:
            print(
                "[SharedDBHOnlineVTypeFiLMPPOH9] linked_intersections={} "
                "source=ONLINE_CURRENT_VTYPE h6_architecture_unchanged=True "
                "pooled_rollouts=True per_intersection_gae=True "
                "only_signal_control={} disable_route_guidance={}".format(
                    len(self._linked_agents),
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
        observed_sample = None
        if ready:
            for agent in self._linked_agents:
                for state in agent.buffer.s:
                    vector = np.asarray(state, dtype=np.float32).reshape(-1)
                    if vector.size == self.ob_length and vector[self.control_dim + 4] > 0.0:
                        observed_sample = vector.copy()
                        break
                if observed_sample is not None:
                    break
        loss = SharedPPOAgent.train(self)
        if ready:
            self._h6_update_count += 1
            if (
                self._h6_update_count == 1
                or self._h6_update_count % self._h6_diagnostic_interval == 0
            ):
                film = dict(getattr(self.actor, "last_diagnostics", {}))
                exactness = self._conditioning_exactness(observed_sample)
                provider = self._provider().snapshot()
                print(
                    "[SharedDBHOnlineVTypeFiLMPPOH9Diagnostic] update={} "
                    "reliability_mean={:.6f} gamma_abs_mean={:.6f} "
                    "beta_abs_mean={:.6f} observed_actor_shift_abs_mean={:.9f} "
                    "observed_critic_shift_abs_mean={:.9f} "
                    "fallback_actor_shift_abs_max={:.9f} "
                    "fallback_critic_shift_abs_max={:.9f} provider={}".format(
                        self._h6_update_count,
                        float(film.get("reliability_mean", 0.0)),
                        float(film.get("gamma_abs_mean", 0.0)),
                        float(film.get("beta_abs_mean", 0.0)),
                        exactness["observed_actor_shift_abs_mean"],
                        exactness["observed_critic_shift_abs_mean"],
                        exactness["fallback_actor_shift_abs_max"],
                        exactness["fallback_critic_shift_abs_max"],
                        json.dumps(provider, sort_keys=True),
                    )
                )
        return loss

    def _conditioning_exactness(self, observed_sample) -> dict[str, float]:
        if observed_sample is None:
            return {
                "observed_actor_shift_abs_mean": 0.0,
                "observed_critic_shift_abs_mean": 0.0,
                "fallback_actor_shift_abs_max": 0.0,
                "fallback_critic_shift_abs_max": 0.0,
            }
        full = torch.as_tensor(
            observed_sample, dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        control = full[:, : self.control_dim]
        fallback = torch.tensor(
            [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 0.0, 0.0]],
            dtype=torch.float32,
            device=self.device,
        )
        fallback_full = torch.cat([control, fallback], dim=1)
        with torch.no_grad():
            actor_base = self.actor.out(F.relu(self.actor.fc2(F.relu(self.actor.fc1(control)))))
            critic_base = self.critic.out(F.relu(self.critic.fc2(F.relu(self.critic.fc1(control)))))
            actor_observed = self.actor(full, train=False)
            critic_observed = self.critic(full, train=False)
            actor_fallback = self.actor(fallback_full, train=False)
            critic_fallback = self.critic(fallback_full, train=False)
        return {
            "observed_actor_shift_abs_mean": float(
                (actor_observed - actor_base).abs().mean().cpu()
            ),
            "observed_critic_shift_abs_mean": float(
                (critic_observed - critic_base).abs().mean().cpu()
            ),
            "fallback_actor_shift_abs_max": float(
                (actor_fallback - actor_base).abs().max().cpu()
            ),
            "fallback_critic_shift_abs_max": float(
                (critic_fallback - critic_base).abs().max().cpu()
            ),
        }
