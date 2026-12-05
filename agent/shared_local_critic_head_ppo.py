"""Intersection-specific critic heads for the frozen H16 experiment.

The actor is the exact H4 shared policy. The critic keeps the H4 shared hidden
trunk and routes each intersection through a copied scalar value head. No
observation, action, reward, OD, or route input is changed.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Sequence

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


class LocalHeadPPOCritic(nn.Module):
    """H4 critic trunk with one intersection-specific copied scalar head."""

    def __init__(self, base_critic: PPOCritic):
        super().__init__()
        self.fc1 = base_critic.fc1
        self.fc2 = base_critic.fc2
        self.local_head = copy.deepcopy(base_critic.out)
        self.register_buffer(
            "initial_head_weight", self.local_head.weight.detach().clone()
        )
        self.register_buffer(
            "initial_head_bias", self.local_head.bias.detach().clone()
        )

    def capture_initial_head(self) -> None:
        self.initial_head_weight.copy_(self.local_head.weight.detach())
        self.initial_head_bias.copy_(self.local_head.bias.detach())

    def hidden(self, state: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc2(F.relu(self.fc1(state))))

    def _forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.local_head(self.hidden(state))

    def forward(self, state: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(state)
        with torch.no_grad():
            return self._forward(state)

    def head_parameter_delta_norm(self) -> float:
        weight_delta = self.local_head.weight - self.initial_head_weight
        bias_delta = self.local_head.bias - self.initial_head_bias
        return float(torch.sqrt(weight_delta.square().sum() + bias_delta.square().sum()).detach().cpu())


def unique_parameters(modules: Iterable[nn.Module]) -> list[nn.Parameter]:
    """Return shared and local parameters exactly once."""
    result: list[nn.Parameter] = []
    seen: set[int] = set()
    for module in modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                result.append(parameter)
                seen.add(id(parameter))
    return result


def routed_critic_forward(
    critics: Sequence[LocalHeadPPOCritic],
    states: torch.Tensor,
    head_indices: torch.Tensor,
    train: bool,
) -> torch.Tensor:
    """Route pooled states through their originating intersection value head."""
    if states.shape[0] != head_indices.shape[0]:
        raise ValueError("states and critic-head indices must have equal length")
    if head_indices.dtype != torch.int64:
        raise TypeError("critic-head indices must be int64")
    if head_indices.numel() and (
        int(head_indices.min()) < 0 or int(head_indices.max()) >= len(critics)
    ):
        raise IndexError("critic-head index outside linked-agent range")

    output = torch.zeros(
        (states.shape[0], 1), dtype=states.dtype, device=states.device
    )
    assigned = torch.zeros(states.shape[0], dtype=torch.bool, device=states.device)
    for index, critic in enumerate(critics):
        positions = torch.nonzero(head_indices == index, as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        values = critic(states.index_select(0, positions), train=train)
        output = output.index_copy(0, positions, values)
        assigned = assigned.index_fill(0, positions, True)
    if not bool(assigned.all()):
        raise RuntimeError("not every pooled sample was routed to a critic head")
    return output


@Registry.register_model("smoke_redesign_h16_shared_local_critic_heads_ppo")
@Registry.register_model("exp_redesign_h16_shared_local_critic_heads_ppo")
@Registry.register_model("confirm_redesign_h16_shared_local_critic_heads_ppo")
@Registry.register_model("shared_local_critic_heads_ppo")
class SharedLocalCriticHeadsPPOAgent(SharedPPOAgent):
    """Exact H4 shared actor with a shared critic trunk and local value heads."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        base_critic = self.critic
        # deepcopy of the output layer consumes no random numbers and preserves
        # exact H4 initialization for paired action sampling.
        self.critic = LocalHeadPPOCritic(base_critic).to(self.device)
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self._critic_modules: list[LocalHeadPPOCritic] = [self.critic]
        self._critic_parameters = unique_parameters(self._critic_modules)
        self._h16_update_count = 0
        self._h16_diagnostic_interval = max(
            1, int(model_param.get("h16_diagnostic_interval_updates", 1))
        )
        self._h16_last_rollout_head_rank = self.rank
        self._h16_last_next_value_head_rank = self.rank

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        if not agents:
            raise ValueError("H16 requires at least one linked agent")
        leader = agents[0]
        if not isinstance(leader, SharedLocalCriticHeadsPPOAgent):
            raise TypeError("the H16 leader must use local critic heads")
        if leader._shared_link_complete:
            return

        linked: list[SharedLocalCriticHeadsPPOAgent] = []
        for index, agent in enumerate(agents):
            if not isinstance(agent, SharedLocalCriticHeadsPPOAgent):
                raise TypeError("all linked H16 agents must use local critic heads")
            if agent.rank != index:
                raise ValueError("H16 agent order must match intersection rank")
            if agent.ob_length != leader.ob_length:
                raise ValueError("H16 requires equal observation dimensions")
            if agent.action_space.n != leader.action_space.n:
                raise ValueError("H16 requires equal action dimensions")
            if agent.update_interval != leader.update_interval:
                raise ValueError("H16 requires equal rollout intervals")
            linked.append(agent)

        initial_head_state = copy.deepcopy(leader.critic.local_head.state_dict())
        for agent in linked:
            agent.actor = leader.actor
            agent.critic.fc1 = leader.critic.fc1
            agent.critic.fc2 = leader.critic.fc2
            agent.critic.local_head.load_state_dict(initial_head_state)
            agent.critic.capture_initial_head()

        critic_modules = [agent.critic for agent in linked]
        critic_parameters = unique_parameters(critic_modules)
        actor_opt = leader.actor_opt
        critic_opt = optim.Adam(
            critic_parameters, lr=leader.learning_rate, eps=1e-7
        )
        for agent in linked:
            agent._shared_leader = leader
            agent._linked_agents = linked
            agent._critic_modules = critic_modules
            agent._critic_parameters = critic_parameters
            agent.actor_opt = actor_opt
            agent.critic_opt = critic_opt
            agent._shared_link_complete = True

        print(
            "[SharedLocalCriticHeadsPPOH16] linked_intersections={} "
            "shared_actor=True shared_critic_trunk=True distinct_critic_heads={} "
            "pooled_rollouts=True per_intersection_gae=True "
            "global_advantage_normalization=True behavior_input=False".format(
                len(linked),
                len({id(agent.critic.local_head) for agent in linked}),
            )
        )

    def _diagnostics(self, agent_data: list[dict[str, torch.Tensor]]) -> None:
        learned_deltas: list[float] = []
        value_means: list[float] = []
        routing_errors: list[int] = []
        head_vectors: list[torch.Tensor] = []
        snapshots: list[dict[str, object]] = []
        with torch.no_grad():
            for index, (agent, data) in enumerate(zip(self._linked_agents, agent_data)):
                state = data["state"][: min(32, data["state"].shape[0])]
                value_mean = float(agent.critic(state, train=False).mean().cpu())
                learned_delta = agent.critic.head_parameter_delta_norm()
                routing_error = max(
                    abs(index - int(agent.rank)),
                    abs(index - int(agent._h16_last_rollout_head_rank)),
                    abs(index - int(agent._h16_last_next_value_head_rank)),
                )
                vector = torch.cat(
                    [
                        agent.critic.local_head.weight.detach().flatten(),
                        agent.critic.local_head.bias.detach().flatten(),
                    ]
                )
                head_vectors.append(vector)
                learned_deltas.append(learned_delta)
                value_means.append(value_mean)
                routing_errors.append(routing_error)
                snapshot = {
                    "update": self._h16_update_count,
                    "intersection_id": self.world.intersection_ids[index],
                    "intersection_rank": index,
                    "head_parameter_delta_norm": learned_delta,
                    "value_mean": value_mean,
                    "routing_consistency_error": routing_error,
                    "finite": bool(np.isfinite([learned_delta, value_mean]).all()),
                    "shared_actor": True,
                    "shared_critic_trunk": True,
                    "local_scalar_critic_head": True,
                    "read_only_observation": True,
                    "behavior_input": False,
                }
                snapshots.append(snapshot)
                print("[LocalCriticHeadH16] " + json.dumps(snapshot, sort_keys=True))

        stacked = torch.stack(head_vectors, dim=0)
        divergence = float(
            (stacked - stacked.mean(dim=0, keepdim=True)).norm(dim=1).mean().cpu()
        )
        print(
            "[SharedLocalCriticHeadsPPOH16Diagnostic] update={} "
            "head_parameter_delta_min={:.9f} head_parameter_delta_mean={:.9f} "
            "head_divergence_mean={:.9f} value_across_intersection_std={:.9f} "
            "routing_consistency_max_abs={} linked_intersections={} "
            "distinct_critic_heads={} finite_intersections={} shared_actor=True "
            "shared_critic_trunk=True behavior_input=False".format(
                self._h16_update_count,
                min(learned_deltas),
                float(np.mean(learned_deltas)),
                divergence,
                float(np.std(value_means)),
                max(routing_errors),
                len(snapshots),
                len({id(agent.critic.local_head) for agent in self._linked_agents}),
                sum(bool(item["finite"]) for item in snapshots),
            )
        )

    def train(self) -> float:
        if self is not self._shared_leader:
            return 0.0
        if not self._shared_link_complete:
            raise RuntimeError("H16 agents must be linked before training")
        if not all(agent.buffer.ready() for agent in self._linked_agents):
            return 0.0

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        agent_data: list[dict[str, torch.Tensor]] = []
        advantages: list[torch.Tensor] = []
        returns: list[torch.Tensor] = []
        head_indices: list[torch.Tensor] = []
        for index, agent in enumerate(self._linked_agents):
            buffer = agent.buffer
            state = torch.tensor(
                np.asarray(buffer.s), dtype=torch.float32, device=self.device
            )
            next_state = torch.tensor(
                np.asarray(buffer.sp), dtype=torch.float32, device=self.device
            )
            action = torch.tensor(
                np.asarray(buffer.a), dtype=torch.int64, device=self.device
            )
            old_logp = torch.tensor(
                np.asarray(buffer.old_logp), dtype=torch.float32, device=self.device
            )
            reward = torch.tensor(
                np.asarray(buffer.r), dtype=torch.float32, device=self.device
            )
            done = torch.tensor(
                np.asarray(buffer.d), dtype=torch.float32, device=self.device
            )
            agent._h16_last_rollout_head_rank = index
            agent._h16_last_next_value_head_rank = index
            with torch.no_grad():
                value = agent.critic(state, train=False).squeeze(1)
                next_value = agent.critic(next_state, train=False).squeeze(1)
                advantage, return_value = trajectory_gae(
                    reward,
                    done,
                    value,
                    next_value,
                    self.gamma,
                    self.gae_lambda,
                )
            agent_data.append(
                {"state": state, "action": action, "old_logp": old_logp}
            )
            advantages.append(advantage)
            returns.append(return_value)
            head_indices.append(
                torch.full(
                    (state.shape[0],),
                    index,
                    dtype=torch.int64,
                    device=self.device,
                )
            )

        state = torch.cat([item["state"] for item in agent_data], dim=0)
        action = torch.cat([item["action"] for item in agent_data], dim=0)
        old_logp = torch.cat([item["old_logp"] for item in agent_data], dim=0)
        head_index = torch.cat(head_indices, dim=0)
        advantage = torch.cat(advantages, dim=0)
        return_value = torch.cat(returns, dim=0)
        advantage = (advantage - advantage.mean()) / (
            advantage.std(unbiased=False) + 1e-8
        )

        sample_count = state.shape[0]
        minibatch_size = max(1, min(self.batch_size, sample_count))
        total_loss = 0.0
        for _ in range(self.ppo_epochs):
            indices = torch.randperm(sample_count, device=self.device)
            for start in range(0, sample_count, minibatch_size):
                batch = indices[start : start + minibatch_size]
                logits = self.actor(state[batch], train=True)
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

                value_prediction = routed_critic_forward(
                    self._critic_modules,
                    state[batch],
                    head_index[batch],
                    train=True,
                ).squeeze(1)
                value_loss = F.mse_loss(value_prediction, return_value[batch])
                loss = policy_loss + self.value_coef * value_loss

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip and self.grad_clip > 0:
                    clip_grad_norm_(self.actor.parameters(), self.grad_clip)
                    clip_grad_norm_(self._critic_parameters, self.grad_clip)
                self.actor_opt.step()
                self.critic_opt.step()
                total_loss += float(loss.detach().cpu())

        self._h16_update_count += 1
        if (
            self._h16_update_count == 1
            or self._h16_update_count % self._h16_diagnostic_interval == 0
        ):
            self._diagnostics(agent_data)
        for agent in self._linked_agents:
            agent.buffer.clear()
        return total_loss / max(1, self.ppo_epochs)
