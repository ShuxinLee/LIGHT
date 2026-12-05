"""Training-only centralized critic for the frozen H12 experiment."""

from __future__ import annotations

from collections.abc import Sequence
import json

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
import torch.optim as optim

from common.registry import Registry

from .ppo import PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent, trajectory_gae


def synchronized_global_mean(states: torch.Tensor) -> torch.Tensor:
    """Return the frozen elementwise mean for a [N, T, D] state tensor."""
    if states.ndim != 3:
        raise ValueError(
            f"H12 synchronized state tensor must be [N,T,D], got {tuple(states.shape)}"
        )
    if states.shape[0] < 2 or states.shape[1] < 1 or states.shape[2] < 1:
        raise ValueError(f"H12 synchronized state tensor is empty: {tuple(states.shape)}")
    if not torch.isfinite(states).all():
        raise ValueError("H12 synchronized state tensor contains non-finite values")
    return states.mean(dim=0)


def _split_local_global(
    feature: torch.Tensor, local_dim: int, global_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    expected = int(local_dim) + int(global_dim)
    if feature.shape[-1] != expected:
        raise ValueError(
            f"H12 critic feature width mismatch: expected {expected}, "
            f"got {feature.shape[-1]}"
        )
    return feature[..., :local_dim], feature[..., local_dim:]


class CentralizedPPOCritic(PPOCritic):
    """H4 critic plus zero-initialized global-context first-layer columns."""

    def __init__(self, base_critic: PPOCritic, global_dim: int) -> None:
        nn.Module.__init__(self)
        self.local_dim = int(base_critic.fc1.in_features)
        self.global_dim = int(global_dim)
        if self.global_dim != self.local_dim:
            raise ValueError("H12 global context must match the frozen local feature width")
        self.fc1 = base_critic.fc1
        self.fc2 = base_critic.fc2
        self.out = base_critic.out
        rng_after_base = torch.get_rng_state()
        self.global_fc1 = nn.Linear(
            self.global_dim, self.fc1.out_features, bias=False
        )
        nn.init.zeros_(self.global_fc1.weight)
        torch.set_rng_state(rng_after_base)
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        local, global_context = _split_local_global(
            feature, self.local_dim, self.global_dim
        )
        local_hidden = self.fc1(local)
        context_hidden = self.global_fc1(global_context)
        base_value = self.out(F.relu(self.fc2(F.relu(local_hidden))))
        value = self.out(F.relu(self.fc2(F.relu(local_hidden + context_hidden))))
        with torch.no_grad():
            self.last_diagnostics = {
                "global_context_abs_mean": float(global_context.abs().mean().cpu()),
                "global_context_std": float(
                    global_context.std(unbiased=False).cpu()
                ),
                "global_column_norm": float(
                    self.global_fc1.weight.norm().detach().cpu()
                ),
                "value_shift_abs_mean": float(
                    (value - base_value).abs().mean().cpu()
                ),
            }
        return value


@Registry.register_model("smoke_redesign_h12_shared_centralized_critic_ppo")
@Registry.register_model("exp_redesign_h12_shared_centralized_critic_ppo")
@Registry.register_model("confirm_redesign_h12_shared_centralized_critic_ppo")
@Registry.register_model("shared_centralized_critic_ppo")
class SharedCentralizedCriticPPOAgent(SharedPPOAgent):
    """H4 actor with a synchronized network context available only to the critic."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        aggregation = str(model_param.get("h12_global_aggregation", ""))
        if aggregation != "synchronized_elementwise_mean":
            raise ValueError(
                "H12 global aggregation must be synchronized_elementwise_mean"
            )
        self.local_dim = int(self.ob_length)
        self.global_dim = self.local_dim
        self.critic = CentralizedPPOCritic(self.critic, self.global_dim).to(self.device)
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self._h12_update_count = 0
        self._h12_diagnostic_interval = max(
            1, int(model_param.get("h12_diagnostic_interval_updates", 20))
        )
        self._last_global_snapshot: dict[str, object] = {}

    @staticmethod
    def _stack_linked_buffers(
        agents: Sequence["SharedCentralizedCriticPPOAgent"],
        field: str,
        device: torch.device,
    ) -> torch.Tensor:
        lengths = [len(getattr(agent.buffer, field)) for agent in agents]
        if len(set(lengths)) != 1:
            raise RuntimeError(
                f"H12 linked rollout lengths are not synchronized for {field}: {lengths}"
            )
        array = np.stack(
            [np.asarray(getattr(agent.buffer, field)) for agent in agents], axis=0
        )
        tensor = torch.tensor(array, dtype=torch.float32, device=device)
        if not torch.isfinite(tensor).all():
            raise ValueError(f"H12 linked rollout {field} contains non-finite values")
        return tensor

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        super().link_agents(agents)
        if self is self._shared_leader:
            print(
                "[SharedCentralizedCriticPPOH12] linked_intersections={} "
                "local_dim={} global_dim={} aggregation={} "
                "actor_global_context=False critic_global_context=True "
                "zero_initialized_global_columns=True pooled_rollouts=True "
                "per_intersection_gae=True only_signal_control={} "
                "disable_route_guidance={}".format(
                    len(self._linked_agents),
                    self.local_dim,
                    self.global_dim,
                    "synchronized_elementwise_mean",
                    getattr(self.world, "only_signal_control", None),
                    getattr(self.world, "disable_route_guidance", None),
                )
            )

    def global_snapshot(self) -> dict[str, object]:
        return dict(self._last_global_snapshot)

    def train(self) -> float:
        if self is not self._shared_leader:
            return 0.0
        if not self._shared_link_complete:
            raise RuntimeError(
                "SharedCentralizedCriticPPOAgent must link all agents before training"
            )
        if not all(agent.buffer.ready() for agent in self._linked_agents):
            return 0.0

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        linked = list(self._linked_agents)
        states_by_agent = self._stack_linked_buffers(linked, "s", self.device)
        next_states_by_agent = self._stack_linked_buffers(linked, "sp", self.device)
        if states_by_agent.shape != next_states_by_agent.shape:
            raise RuntimeError(
                "H12 current/next synchronized rollout shapes differ: "
                f"{tuple(states_by_agent.shape)} != {tuple(next_states_by_agent.shape)}"
            )
        if states_by_agent.shape[0] != len(linked):
            raise RuntimeError("H12 synchronized rollout lost an intersection")

        global_state = synchronized_global_mean(states_by_agent)
        global_next_state = synchronized_global_mean(next_states_by_agent)
        temporal_std = float(global_state.std(dim=0, unbiased=False).mean().cpu())
        self._last_global_snapshot = {
            "update": self._h12_update_count + 1,
            "linked_intersections": int(states_by_agent.shape[0]),
            "rollout_length": int(states_by_agent.shape[1]),
            "feature_dim": int(states_by_agent.shape[2]),
            "finite": bool(
                torch.isfinite(global_state).all()
                and torch.isfinite(global_next_state).all()
            ),
            "nonconstant": temporal_std > 0.0,
            "temporal_std_mean": temporal_std,
            "aggregation": "synchronized_elementwise_mean",
            "actor_global_context": False,
            "critic_global_context": True,
            "read_only": True,
        }
        print(
            "[GlobalContextH12] "
            + json.dumps(self._last_global_snapshot, sort_keys=True)
        )

        actor_states: list[torch.Tensor] = []
        critic_states: list[torch.Tensor] = []
        actions: list[torch.Tensor] = []
        old_logps: list[torch.Tensor] = []
        advantages: list[torch.Tensor] = []
        returns: list[torch.Tensor] = []
        for index, agent in enumerate(linked):
            state = states_by_agent[index]
            next_state = next_states_by_agent[index]
            critic_state = torch.cat([state, global_state], dim=1)
            critic_next_state = torch.cat([next_state, global_next_state], dim=1)
            action = torch.tensor(
                np.asarray(agent.buffer.a), dtype=torch.int64, device=self.device
            )
            old_logp = torch.tensor(
                np.asarray(agent.buffer.old_logp),
                dtype=torch.float32,
                device=self.device,
            )
            reward = torch.tensor(
                np.asarray(agent.buffer.r), dtype=torch.float32, device=self.device
            )
            done = torch.tensor(
                np.asarray(agent.buffer.d), dtype=torch.float32, device=self.device
            )
            with torch.no_grad():
                value = self.critic(critic_state, train=False).squeeze(1)
                next_value = self.critic(critic_next_state, train=False).squeeze(1)
                advantage, return_value = trajectory_gae(
                    reward,
                    done,
                    value,
                    next_value,
                    self.gamma,
                    self.gae_lambda,
                )
            actor_states.append(state)
            critic_states.append(critic_state)
            actions.append(action)
            old_logps.append(old_logp)
            advantages.append(advantage)
            returns.append(return_value)

        actor_state = torch.cat(actor_states, dim=0)
        critic_state = torch.cat(critic_states, dim=0)
        action = torch.cat(actions, dim=0)
        old_logp = torch.cat(old_logps, dim=0)
        advantage = torch.cat(advantages, dim=0)
        return_value = torch.cat(returns, dim=0)
        advantage = (advantage - advantage.mean()) / (
            advantage.std(unbiased=False) + 1e-8
        )

        sample_count = actor_state.shape[0]
        minibatch_size = max(1, min(self.batch_size, sample_count))
        total_loss = 0.0
        for _ in range(self.ppo_epochs):
            indices = torch.randperm(sample_count, device=self.device)
            for start in range(0, sample_count, minibatch_size):
                batch = indices[start : start + minibatch_size]
                logits = self.actor(actor_state[batch], train=True)
                distribution = Categorical(logits=logits)
                new_logp = distribution.log_prob(action[batch])
                entropy = distribution.entropy().mean()
                ratio = torch.exp(new_logp - old_logp[batch])
                surrogate = ratio * advantage[batch]
                clipped_surrogate = (
                    torch.clamp(
                        ratio, 1.0 - self.clip_range, 1.0 + self.clip_range
                    )
                    * advantage[batch]
                )
                policy_loss = -torch.min(surrogate, clipped_surrogate).mean()
                policy_loss = policy_loss - self.entropy_coef * entropy

                value_prediction = self.critic(
                    critic_state[batch], train=True
                ).squeeze(1)
                value_loss = F.mse_loss(value_prediction, return_value[batch])
                loss = policy_loss + self.value_coef * value_loss

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip and self.grad_clip > 0:
                    clip_grad_norm_(self.actor.parameters(), self.grad_clip)
                    clip_grad_norm_(self.critic.parameters(), self.grad_clip)
                self.actor_opt.step()
                self.critic_opt.step()
                total_loss += float(loss.detach().cpu().item())

        for agent in linked:
            agent.buffer.clear()
        self._h12_update_count += 1
        if (
            self._h12_update_count == 1
            or self._h12_update_count % self._h12_diagnostic_interval == 0
        ):
            diagnostic = self.critic.last_diagnostics
            print(
                "[SharedCentralizedCriticPPOH12Diagnostic] update={} "
                "global_context_abs_mean={:.6f} global_context_std={:.6f} "
                "global_context_temporal_std={:.6f} "
                "critic_global_column_norm={:.9f} "
                "critic_value_shift_abs_mean={:.9f} "
                "synchronized_intersections={} actor_global_context=False "
                "critic_global_context=True".format(
                    self._h12_update_count,
                    float(diagnostic.get("global_context_abs_mean", 0.0)),
                    float(diagnostic.get("global_context_std", 0.0)),
                    temporal_std,
                    float(self.critic.global_fc1.weight.norm().detach().cpu()),
                    float(diagnostic.get("value_shift_abs_mean", 0.0)),
                    len(linked),
                )
            )
        return total_loss / max(1, self.ppo_epochs)
