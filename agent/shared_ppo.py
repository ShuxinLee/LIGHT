"""Parameter-shared PPO for the preregistered H4 experiment.

The implementation keeps PPO's observation, clipped objective, reward, and
signal-phase action unchanged. Intersections share one actor/critic pair while
retaining separate rollout buffers so GAE never crosses intersection trajectories.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from common.registry import Registry

from .ppo import PPOAgent


def trajectory_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unnormalized GAE for one intersection trajectory."""
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in reversed(range(rewards.shape[0])):
        nonterminal = 1.0 - dones[index]
        delta = (
            rewards[index]
            + gamma * next_values[index] * nonterminal
            - values[index]
        )
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[index] = gae
    return advantages, advantages + values


@Registry.register_model("safety_s4_shared_ppo_lc")
@Registry.register_model("safety_s3_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h4_shared_ppo_lc")
@Registry.register_model("exp_redesign_h4_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h4_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h6_shared_ppo_lc")
@Registry.register_model("exp_redesign_h6_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h6_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h7_shared_ppo_lc")
@Registry.register_model("exp_redesign_h7_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h7_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h8_shared_ppo_lc")
@Registry.register_model("exp_redesign_h8_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h8_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h9_shared_ppo_lc")
@Registry.register_model("exp_redesign_h9_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h9_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h10_shared_ppo_lc")
@Registry.register_model("exp_redesign_h10_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h10_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h11_shared_ppo_lc")
@Registry.register_model("exp_redesign_h11_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h11_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h12_shared_ppo_lc")
@Registry.register_model("exp_redesign_h12_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h12_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h13_shared_ppo_lc")
@Registry.register_model("exp_redesign_h13_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h13_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h14_shared_ppo_lc")
@Registry.register_model("exp_redesign_h14_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h14_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h15_shared_ppo_lc")
@Registry.register_model("exp_redesign_h15_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h15_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h16_shared_ppo_lc")
@Registry.register_model("exp_redesign_h16_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h16_shared_ppo_lc")
@Registry.register_model("smoke_redesign_h17_shared_ppo_lc")
@Registry.register_model("exp_redesign_h17_shared_ppo_lc")
@Registry.register_model("confirm_redesign_h17_shared_ppo_lc")
@Registry.register_model("shared_ppo_lc")
class SharedPPOAgent(PPOAgent):
    """PPO with one policy/value pair and pooled per-intersection rollouts."""

    requires_agent_linking = True

    def __init__(self, world, rank):
        super().__init__(world, rank)
        self._shared_leader: SharedPPOAgent = self
        self._linked_agents: list[SharedPPOAgent] = [self]
        self._shared_link_complete = False

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        if not agents:
            raise ValueError("SharedPPOAgent requires at least one linked agent")
        leader = agents[0]
        if not isinstance(leader, SharedPPOAgent):
            raise TypeError("the shared PPO leader must be SharedPPOAgent")
        if leader._shared_link_complete:
            return

        expected_ob_length = leader.ob_length
        expected_actions = leader.action_space.n
        expected_interval = leader.update_interval
        linked: list[SharedPPOAgent] = []
        for agent in agents:
            if not isinstance(agent, SharedPPOAgent):
                raise TypeError("all linked H4 agents must be SharedPPOAgent")
            if agent.ob_length != expected_ob_length:
                raise ValueError("parameter sharing requires equal observation dimensions")
            if agent.action_space.n != expected_actions:
                raise ValueError("parameter sharing requires equal action dimensions")
            if agent.update_interval != expected_interval:
                raise ValueError("parameter sharing requires equal rollout intervals")
            linked.append(agent)

        for agent in linked:
            agent.actor = leader.actor
            agent.critic = leader.critic
            agent.actor_opt = leader.actor_opt
            agent.critic_opt = leader.critic_opt
            agent._shared_leader = leader
            agent._linked_agents = linked
            agent._shared_link_complete = True

        print(
            "[SharedPPOH4] linked_intersections={} device={} observation=lane_count "
            "pooled_rollouts=True per_intersection_gae=True".format(
                len(linked), leader.device
            )
        )

    def train(self) -> float:
        if self is not self._shared_leader:
            return 0.0
        if not self._shared_link_complete:
            raise RuntimeError("SharedPPOAgent must link all intersection agents before training")
        if not all(agent.buffer.ready() for agent in self._linked_agents):
            return 0.0

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        states: list[torch.Tensor] = []
        actions: list[torch.Tensor] = []
        old_logps: list[torch.Tensor] = []
        advantages: list[torch.Tensor] = []
        returns: list[torch.Tensor] = []

        for agent in self._linked_agents:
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
            with torch.no_grad():
                value = self.critic(state, train=False).squeeze(1)
                next_value = self.critic(next_state, train=False).squeeze(1)
                advantage, return_value = trajectory_gae(
                    reward,
                    done,
                    value,
                    next_value,
                    self.gamma,
                    self.gae_lambda,
                )
            states.append(state)
            actions.append(action)
            old_logps.append(old_logp)
            advantages.append(advantage)
            returns.append(return_value)

        state = torch.cat(states, dim=0)
        action = torch.cat(actions, dim=0)
        old_logp = torch.cat(old_logps, dim=0)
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
                    torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range)
                    * advantage[batch]
                )
                policy_loss = -torch.min(surrogate, clipped_surrogate).mean()
                policy_loss = policy_loss - self.entropy_coef * entropy

                value_prediction = self.critic(state[batch], train=True).squeeze(1)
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

        for agent in self._linked_agents:
            agent.buffer.clear()
        return total_loss / max(1, self.ppo_epochs)
