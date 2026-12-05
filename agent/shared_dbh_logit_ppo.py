"""Behavior-conditioned residual-logit shared PPO for the frozen H7 protocol.

H7 preserves H4's control backbone, critic, PPO objective, per-intersection GAE,
reward, phase action, OD, and route paths. The only candidate change is a
zero-initialized, reliability-gated behavior residual on the actor logits.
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
from .shared_ppo import SharedPPOAgent


class BehaviorLogitResidualPPOActor(nn.Module):
    """H4 actor plus a reliability-gated behavior residual on phase logits."""

    def __init__(
        self,
        control_dim: int,
        behavior_dim: int,
        act_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
        residual_hidden: int = 32,
    ) -> None:
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.fc1 = nn.Linear(self.control_dim, int(hidden1))
        self.fc2 = nn.Linear(int(hidden1), int(hidden2))
        self.out = nn.Linear(int(hidden2), int(act_dim))
        self.residual_in = nn.Linear(self.behavior_dim, int(residual_hidden))
        self.residual_out = nn.Linear(int(residual_hidden), int(act_dim))
        nn.init.zeros_(self.residual_out.weight)
        nn.init.zeros_(self.residual_out.bias)
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        control, behavior = _split_control_behavior(
            x, self.control_dim, self.behavior_dim
        )
        hidden = F.relu(self.fc1(control))
        hidden = F.relu(self.fc2(hidden))
        base_logits = self.out(hidden)

        delta = self.residual_out(torch.tanh(self.residual_in(behavior)))
        reliability = behavior[..., 4:5].clamp(0.0, 1.0)
        observed = behavior[..., 5:6].clamp(0.0, 1.0)
        residual = reliability * delta
        logits = base_logits + residual

        with torch.no_grad():
            base_log_prob = F.log_softmax(base_logits, dim=-1)
            candidate_log_prob = F.log_softmax(logits, dim=-1)
            base_prob = base_log_prob.exp()
            action_kl = torch.sum(
                base_prob * (base_log_prob - candidate_log_prob), dim=-1
            ).mean()
            fallback = reliability.squeeze(-1) <= 0.0
            fallback_abs_max = (
                residual[fallback].abs().max()
                if bool(fallback.any())
                else torch.zeros((), dtype=residual.dtype, device=residual.device)
            )
            observed_mask = reliability.squeeze(-1) > 0.0
            observed_abs_mean = (
                residual[observed_mask].abs().mean()
                if bool(observed_mask.any())
                else torch.zeros((), dtype=residual.dtype, device=residual.device)
            )
            self.last_diagnostics = {
                "reliability_mean": float(reliability.mean().cpu()),
                "observed_fraction": float(observed.mean().cpu()),
                "residual_abs_mean": float(residual.abs().mean().cpu()),
                "residual_std": float(residual.std(unbiased=False).cpu()),
                "residual_abs_max": float(residual.abs().max().cpu()),
                "observed_residual_abs_mean": float(observed_abs_mean.cpu()),
                "fallback_residual_abs_max": float(fallback_abs_max.cpu()),
                "action_kl_from_base": float(action_kl.cpu()),
            }
        return logits

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


class ControlOnlyPPOCritic(nn.Module):
    """H4 critic that accepts the augmented tensor but ignores behavior context."""

    def __init__(
        self,
        control_dim: int,
        behavior_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
    ) -> None:
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.fc1 = nn.Linear(self.control_dim, int(hidden1))
        self.fc2 = nn.Linear(int(hidden1), int(hidden2))
        self.out = nn.Linear(int(hidden2), 1)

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


@Registry.register_model("smoke_redesign_h7_shared_dbh_logit_residual_ppo")
@Registry.register_model("exp_redesign_h7_shared_dbh_logit_residual_ppo")
@Registry.register_model("confirm_redesign_h7_shared_dbh_logit_residual_ppo")
@Registry.register_model("shared_dbh_logit_residual_ppo")
class SharedDBHLogitResidualPPOAgent(SharedPPOAgent):
    """Shared PPO with actor-only reliability-gated behavior logit residuals."""

    def __init__(self, world, rank):
        initial_cpu_rng_state = torch.get_rng_state()
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        self._h7_model_param = model_param
        self._rebuild_h7_observation()
        phase_dim = self.action_space.n if self.phase and self.one_hot else int(self.phase)
        self.control_dim = self.ob_generator.traffic_dim + phase_dim
        self.behavior_dim = self.ob_generator.behavior_dim
        self.ob_length = self.control_dim + self.behavior_dim
        hidden1 = int(model_param.get("hidden1", model_param.get("hidden_dim", 128)))
        hidden2 = int(model_param.get("hidden2", model_param.get("hidden_dim", 128)))
        residual_hidden = int(model_param.get("h7_residual_hidden", 32))
        if residual_hidden != 32:
            raise ValueError("H7 residual hidden width is frozen at 32")

        # Recreate the exact H4 control initialization after PPOAgent temporarily
        # sees the globally enabled behavior append.
        torch.set_rng_state(initial_cpu_rng_state)
        baseline_actor = PPOActor(
            self.control_dim, self.action_space.n, hidden1, hidden2
        )
        baseline_critic = PPOCritic(self.control_dim, hidden1, hidden2)
        # Additional behavior parameters must not advance the paired action RNG.
        with torch.random.fork_rng(devices=[]):
            candidate_actor = BehaviorLogitResidualPPOActor(
                self.control_dim,
                self.behavior_dim,
                self.action_space.n,
                hidden1,
                hidden2,
                residual_hidden,
            )
            candidate_critic = ControlOnlyPPOCritic(
                self.control_dim, self.behavior_dim, hidden1, hidden2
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
        self._h7_update_count = 0
        self._h7_diagnostic_interval = max(
            1, int(model_param.get("h7_diagnostic_interval_updates", 20))
        )

    def _rebuild_h7_observation(self) -> None:
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        self.ob_generator = LaneCountBehaviorObservation(
            self.world, self.inter, self._h7_model_param
        )

    def reset(self):
        super().reset()
        self._rebuild_h7_observation()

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
                "[SharedDBHLogitResidualPPOH7] linked_intersections={} "
                "traffic_dim={} behavior_dim={} residual_hidden=32 "
                "actor_only_behavior_path=True pooled_rollouts=True "
                "per_intersection_gae=True zero_initialized_residual=True "
                "only_signal_control={} disable_route_guidance={}".format(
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
            self._h7_update_count += 1
            if (
                self._h7_update_count == 1
                or self._h7_update_count % self._h7_diagnostic_interval == 0
            ):
                diagnostic = getattr(self.actor, "last_diagnostics", {})
                print(
                    "[SharedDBHLogitResidualPPOH7Diagnostic] update={} "
                    "reliability_mean={:.6f} observed_fraction={:.6f} "
                    "residual_abs_mean={:.6f} residual_std={:.6f} "
                    "residual_abs_max={:.6f} observed_residual_abs_mean={:.6f} "
                    "fallback_residual_abs_max={:.6f} action_kl_from_base={:.6f}".format(
                        self._h7_update_count,
                        float(diagnostic.get("reliability_mean", 0.0)),
                        float(diagnostic.get("observed_fraction", 0.0)),
                        float(diagnostic.get("residual_abs_mean", 0.0)),
                        float(diagnostic.get("residual_std", 0.0)),
                        float(diagnostic.get("residual_abs_max", 0.0)),
                        float(diagnostic.get("observed_residual_abs_mean", 0.0)),
                        float(diagnostic.get("fallback_residual_abs_max", 0.0)),
                        float(diagnostic.get("action_kl_from_base", 0.0)),
                    )
                )
        return loss
