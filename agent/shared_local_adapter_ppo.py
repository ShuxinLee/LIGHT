"""Partially shared PPO for the frozen H15 experiment.

The H4 actor and critic trunks remain shared across intersections. Each
intersection owns a small rank-4 residual adapter at the actor-logit and critic-
value outputs. No observation, action, reward, OD, or route input is changed.
"""

from __future__ import annotations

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

from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent, trajectory_gae


class LocalResidualAdapter(nn.Module):
    """Bias-free low-rank residual with an exactly closed output projection."""

    def __init__(self, hidden_dim: int, output_dim: int, rank: int = 4):
        super().__init__()
        if rank <= 0:
            raise ValueError("adapter rank must be positive")
        self.rank = int(rank)
        self.down = nn.Linear(hidden_dim, self.rank, bias=False)
        self.up = nn.Linear(self.rank, output_dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.up(torch.tanh(self.down(hidden)))


class LocalAdapterPPOActor(nn.Module):
    """H4 actor trunk with one intersection-local residual adapter."""

    def __init__(self, base_actor: PPOActor, rank: int = 4):
        super().__init__()
        self.fc1 = base_actor.fc1
        self.fc2 = base_actor.fc2
        self.out = base_actor.out
        self.local_adapter = LocalResidualAdapter(
            self.fc2.out_features, self.out.out_features, rank
        )

    def hidden(self, state: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc2(F.relu(self.fc1(state))))

    def base_logits(self, state: torch.Tensor) -> torch.Tensor:
        return self.out(self.hidden(state))

    def adapter_delta(self, state: torch.Tensor) -> torch.Tensor:
        return self.local_adapter(self.hidden(state))

    def _forward(self, state: torch.Tensor) -> torch.Tensor:
        hidden = self.hidden(state)
        return self.out(hidden) + self.local_adapter(hidden)

    def forward(self, state: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(state)
        with torch.no_grad():
            return self._forward(state)


class LocalAdapterPPOCritic(nn.Module):
    """H4 critic trunk with one intersection-local residual adapter."""

    def __init__(self, base_critic: PPOCritic, rank: int = 4):
        super().__init__()
        self.fc1 = base_critic.fc1
        self.fc2 = base_critic.fc2
        self.out = base_critic.out
        self.local_adapter = LocalResidualAdapter(
            self.fc2.out_features, 1, rank
        )

    def hidden(self, state: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc2(F.relu(self.fc1(state))))

    def base_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.out(self.hidden(state))

    def adapter_delta(self, state: torch.Tensor) -> torch.Tensor:
        return self.local_adapter(self.hidden(state))

    def _forward(self, state: torch.Tensor) -> torch.Tensor:
        hidden = self.hidden(state)
        return self.out(hidden) + self.local_adapter(hidden)

    def forward(self, state: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(state)
        with torch.no_grad():
            return self._forward(state)


def unique_parameters(modules: Iterable[nn.Module]) -> list[nn.Parameter]:
    """Return each shared or local parameter once, preserving module order."""
    parameters: list[nn.Parameter] = []
    seen: set[int] = set()
    for module in modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                parameters.append(parameter)
                seen.add(id(parameter))
    return parameters


def routed_forward(
    modules: Sequence[nn.Module],
    states: torch.Tensor,
    adapter_indices: torch.Tensor,
    output_dim: int,
    train: bool,
) -> torch.Tensor:
    """Route pooled samples through their original intersection adapters."""
    if states.shape[0] != adapter_indices.shape[0]:
        raise ValueError("states and adapter indices must have equal batch length")
    if adapter_indices.dtype != torch.int64:
        raise TypeError("adapter indices must be int64")
    if adapter_indices.numel() and (
        int(adapter_indices.min()) < 0 or int(adapter_indices.max()) >= len(modules)
    ):
        raise IndexError("adapter index outside linked-agent range")

    output = torch.zeros(
        (states.shape[0], output_dim), dtype=states.dtype, device=states.device
    )
    assigned = torch.zeros(states.shape[0], dtype=torch.bool, device=states.device)
    for index, module in enumerate(modules):
        positions = torch.nonzero(adapter_indices == index, as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        values = module(states.index_select(0, positions), train=train)
        output = output.index_copy(0, positions, values)
        assigned = assigned.index_fill(0, positions, True)
    if not bool(assigned.all()):
        raise RuntimeError("not every pooled sample was routed to a local adapter")
    return output


@Registry.register_model("smoke_redesign_h15_shared_local_adapter_ppo")
@Registry.register_model("exp_redesign_h15_shared_local_adapter_ppo")
@Registry.register_model("confirm_redesign_h15_shared_local_adapter_ppo")
@Registry.register_model("shared_local_adapter_ppo")
class SharedLocalAdapterPPOAgent(SharedPPOAgent):
    """H4 parameter sharing with rank-4 local actor and critic corrections."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"], primary="setting", fallback="model_setting"
        )
        adapter_rank = int(model_param.get("h15_adapter_rank", 4))
        if adapter_rank != 4:
            raise ValueError("the frozen H15 protocol requires adapter rank 4")

        base_actor = self.actor
        base_critic = self.critic
        # Adapter initialization must not alter the paired H4 action-sampling RNG.
        with torch.random.fork_rng(devices=[]):
            actor = LocalAdapterPPOActor(base_actor, rank=adapter_rank)
            critic = LocalAdapterPPOCritic(base_critic, rank=adapter_rank)
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)
        self.adapter_rank = adapter_rank
        self._actor_modules: list[LocalAdapterPPOActor] = [self.actor]
        self._critic_modules: list[LocalAdapterPPOCritic] = [self.critic]
        self._actor_parameters = unique_parameters(self._actor_modules)
        self._critic_parameters = unique_parameters(self._critic_modules)
        self._h15_update_count = 0
        self._h15_diagnostic_interval = max(
            1, int(model_param.get("h15_diagnostic_interval_updates", 1))
        )
        self._h15_last_action_rank = self.rank
        self._h15_last_probability_rank = self.rank
        self._h15_last_remember_rank = self.rank

    def get_action(self, ob, phase, test=False):
        self._h15_last_action_rank = self.rank
        return super().get_action(ob, phase, test=test)

    def get_action_prob(self, ob, phase):
        self._h15_last_probability_rank = self.rank
        return super().get_action_prob(ob, phase)

    def remember(
        self, last_obs, last_phase, actions, actions_prob, rewards,
        obs, cur_phase, done, key,
    ):
        self._h15_last_remember_rank = self.rank
        return super().remember(
            last_obs, last_phase, actions, actions_prob, rewards,
            obs, cur_phase, done, key,
        )

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        if not agents:
            raise ValueError("H15 requires at least one linked agent")
        leader = agents[0]
        if not isinstance(leader, SharedLocalAdapterPPOAgent):
            raise TypeError("the H15 leader must be SharedLocalAdapterPPOAgent")
        if leader._shared_link_complete:
            return

        linked: list[SharedLocalAdapterPPOAgent] = []
        for index, agent in enumerate(agents):
            if not isinstance(agent, SharedLocalAdapterPPOAgent):
                raise TypeError("all linked H15 agents must use local adapters")
            if agent.rank != index:
                raise ValueError("H15 agent order must match the frozen intersection rank")
            if agent.ob_length != leader.ob_length:
                raise ValueError("H15 sharing requires equal observation dimensions")
            if agent.action_space.n != leader.action_space.n:
                raise ValueError("H15 sharing requires equal action dimensions")
            if agent.update_interval != leader.update_interval:
                raise ValueError("H15 sharing requires equal rollout intervals")
            linked.append(agent)

        for agent in linked:
            agent.actor.fc1 = leader.actor.fc1
            agent.actor.fc2 = leader.actor.fc2
            agent.actor.out = leader.actor.out
            agent.critic.fc1 = leader.critic.fc1
            agent.critic.fc2 = leader.critic.fc2
            agent.critic.out = leader.critic.out

        actor_modules = [agent.actor for agent in linked]
        critic_modules = [agent.critic for agent in linked]
        actor_parameters = unique_parameters(actor_modules)
        critic_parameters = unique_parameters(critic_modules)
        actor_opt = optim.Adam(actor_parameters, lr=leader.learning_rate, eps=1e-7)
        critic_opt = optim.Adam(critic_parameters, lr=leader.learning_rate, eps=1e-7)
        for agent in linked:
            agent._shared_leader = leader
            agent._linked_agents = linked
            agent._actor_modules = actor_modules
            agent._critic_modules = critic_modules
            agent._actor_parameters = actor_parameters
            agent._critic_parameters = critic_parameters
            agent.actor_opt = actor_opt
            agent.critic_opt = critic_opt
            agent._shared_link_complete = True

        print(
            "[SharedLocalAdapterPPOH15] linked_intersections={} adapter_rank={} "
            "shared_actor_trunk=True shared_critic_trunk=True "
            "distinct_actor_adapters={} distinct_critic_adapters={} "
            "pooled_rollouts=True per_intersection_gae=True behavior_input=False".format(
                len(linked), leader.adapter_rank,
                len({id(agent.actor.local_adapter) for agent in linked}),
                len({id(agent.critic.local_adapter) for agent in linked}),
            )
        )

    def _diagnostics(self, agent_data: list[dict[str, torch.Tensor]]) -> None:
        actor_norms: list[float] = []
        critic_norms: list[float] = []
        logit_shifts: list[float] = []
        value_shifts: list[float] = []
        routing_errors: list[int] = []
        snapshots: list[dict[str, object]] = []
        with torch.no_grad():
            for index, (agent, data) in enumerate(zip(self._linked_agents, agent_data)):
                state = data["state"][: min(32, data["state"].shape[0])]
                actor_norm = float(agent.actor.local_adapter.up.weight.norm().cpu())
                critic_norm = float(agent.critic.local_adapter.up.weight.norm().cpu())
                logit_shift = float(agent.actor.adapter_delta(state).abs().mean().cpu())
                value_shift = float(agent.critic.adapter_delta(state).abs().mean().cpu())
                routing_error = max(
                    abs(index - int(agent.rank)),
                    abs(index - int(agent._h15_last_action_rank)),
                    abs(index - int(agent._h15_last_probability_rank)),
                    abs(index - int(agent._h15_last_remember_rank)),
                )
                actor_norms.append(actor_norm)
                critic_norms.append(critic_norm)
                logit_shifts.append(logit_shift)
                value_shifts.append(value_shift)
                routing_errors.append(routing_error)
                snapshot = {
                    "update": self._h15_update_count,
                    "intersection_id": self.world.intersection_ids[index],
                    "intersection_rank": index,
                    "adapter_rank": self.adapter_rank,
                    "actor_up_norm": actor_norm,
                    "critic_up_norm": critic_norm,
                    "actor_logit_shift_abs_mean": logit_shift,
                    "critic_value_shift_abs_mean": value_shift,
                    "routing_consistency_error": routing_error,
                    "finite": bool(np.isfinite([actor_norm, critic_norm, logit_shift, value_shift]).all()),
                    "shared_actor_trunk": True,
                    "shared_critic_trunk": True,
                    "local_adapter": True,
                    "read_only_observation": True,
                    "behavior_input": False,
                }
                snapshots.append(snapshot)
                print("[LocalAdapterH15] " + json.dumps(snapshot, sort_keys=True))

        print(
            "[SharedLocalAdapterPPOH15Diagnostic] update={} adapter_rank={} "
            "actor_up_norm_min={:.9f} actor_up_norm_mean={:.9f} "
            "critic_up_norm_min={:.9f} critic_up_norm_mean={:.9f} "
            "actor_logit_shift_abs_mean={:.9f} critic_value_shift_abs_mean={:.9f} "
            "routing_consistency_max_abs={} linked_intersections={} "
            "distinct_actor_adapters={} distinct_critic_adapters={} "
            "finite_intersections={} behavior_input=False".format(
                self._h15_update_count, self.adapter_rank,
                min(actor_norms), float(np.mean(actor_norms)),
                min(critic_norms), float(np.mean(critic_norms)),
                float(np.mean(logit_shifts)), float(np.mean(value_shifts)),
                max(routing_errors), len(snapshots),
                len({id(agent.actor.local_adapter) for agent in self._linked_agents}),
                len({id(agent.critic.local_adapter) for agent in self._linked_agents}),
                sum(bool(item["finite"]) for item in snapshots),
            )
        )

    def train(self) -> float:
        if self is not self._shared_leader:
            return 0.0
        if not self._shared_link_complete:
            raise RuntimeError("H15 agents must be linked before training")
        if not all(agent.buffer.ready() for agent in self._linked_agents):
            return 0.0

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        agent_data: list[dict[str, torch.Tensor]] = []
        advantages: list[torch.Tensor] = []
        returns: list[torch.Tensor] = []
        adapter_indices: list[torch.Tensor] = []
        for index, agent in enumerate(self._linked_agents):
            buffer = agent.buffer
            state = torch.tensor(np.asarray(buffer.s), dtype=torch.float32, device=self.device)
            next_state = torch.tensor(np.asarray(buffer.sp), dtype=torch.float32, device=self.device)
            action = torch.tensor(np.asarray(buffer.a), dtype=torch.int64, device=self.device)
            old_logp = torch.tensor(np.asarray(buffer.old_logp), dtype=torch.float32, device=self.device)
            reward = torch.tensor(np.asarray(buffer.r), dtype=torch.float32, device=self.device)
            done = torch.tensor(np.asarray(buffer.d), dtype=torch.float32, device=self.device)
            with torch.no_grad():
                value = agent.critic(state, train=False).squeeze(1)
                next_value = agent.critic(next_state, train=False).squeeze(1)
                advantage, return_value = trajectory_gae(
                    reward, done, value, next_value, self.gamma, self.gae_lambda
                )
            agent_data.append({
                "state": state, "action": action, "old_logp": old_logp,
            })
            advantages.append(advantage)
            returns.append(return_value)
            adapter_indices.append(torch.full(
                (state.shape[0],), index, dtype=torch.int64, device=self.device
            ))

        state = torch.cat([item["state"] for item in agent_data], dim=0)
        action = torch.cat([item["action"] for item in agent_data], dim=0)
        old_logp = torch.cat([item["old_logp"] for item in agent_data], dim=0)
        adapter_index = torch.cat(adapter_indices, dim=0)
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
                logits = routed_forward(
                    self._actor_modules, state[batch], adapter_index[batch],
                    self.action_space.n, train=True,
                )
                distribution = Categorical(logits=logits)
                new_logp = distribution.log_prob(action[batch])
                entropy = distribution.entropy().mean()
                ratio = torch.exp(new_logp - old_logp[batch])
                surrogate = ratio * advantage[batch]
                clipped_surrogate = (
                    torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range)
                    * advantage[batch]
                )
                policy_loss = -torch.min(surrogate, clipped_surrogate).mean()
                policy_loss = policy_loss - self.entropy_coef * entropy

                value_prediction = routed_forward(
                    self._critic_modules, state[batch], adapter_index[batch],
                    1, train=True,
                ).squeeze(1)
                value_loss = F.mse_loss(value_prediction, return_value[batch])
                loss = policy_loss + self.value_coef * value_loss

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip and self.grad_clip > 0:
                    clip_grad_norm_(self._actor_parameters, self.grad_clip)
                    clip_grad_norm_(self._critic_parameters, self.grad_clip)
                self.actor_opt.step()
                self.critic_opt.step()
                total_loss += float(loss.detach().cpu())

        self._h15_update_count += 1
        if (
            self._h15_update_count == 1
            or self._h15_update_count % self._h15_diagnostic_interval == 0
        ):
            self._diagnostics(agent_data)
        for agent in self._linked_agents:
            agent.buffer.clear()
        return total_loss / max(1, self.ppo_epochs)
