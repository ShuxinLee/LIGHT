"""Causal per-intersection recurrent memory for the frozen H14 experiment."""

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

from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param
from .shared_ppo import SharedPPOAgent, trajectory_gae


def contiguous_sequence_slices(
    episode_ids: Sequence[int], max_length: int
) -> list[tuple[int, int]]:
    """Partition transitions without crossing an episode or reordering time."""
    if int(max_length) <= 0:
        raise ValueError("H14 sequence length must be positive")
    ids = [int(value) for value in episode_ids]
    slices: list[tuple[int, int]] = []
    start = 0
    while start < len(ids):
        episode_id = ids[start]
        episode_end = start + 1
        while episode_end < len(ids) and ids[episode_end] == episode_id:
            episode_end += 1
        chunk_start = start
        while chunk_start < episode_end:
            chunk_end = min(chunk_start + int(max_length), episode_end)
            slices.append((chunk_start, chunk_end))
            chunk_start = chunk_end
        start = episode_end
    return slices


class RecurrentResidualPPOActor(PPOActor):
    """Exact H4 actor plus a zero-initialized causal recurrent logit residual."""

    def __init__(self, base_actor: PPOActor, hidden_width: int) -> None:
        nn.Module.__init__(self)
        self.fc1 = base_actor.fc1
        self.fc2 = base_actor.fc2
        self.out = base_actor.out
        self.input_dim = int(self.fc1.in_features)
        self.hidden_width = int(hidden_width)
        self.memory = nn.GRU(self.input_dim, self.hidden_width, batch_first=True)
        self.recurrent_residual = nn.Linear(
            self.hidden_width, self.out.out_features, bias=False
        )
        nn.init.zeros_(self.recurrent_residual.weight)
        self.last_diagnostics: dict[str, float] = {}

    def _base_forward(self, feature: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.fc1(feature))
        hidden = F.relu(self.fc2(hidden))
        return self.out(hidden)

    def sequence(
        self, feature: torch.Tensor, hidden: torch.Tensor, train: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if feature.ndim != 3:
            raise ValueError("H14 actor sequence input must be [batch,time,feature]")
        context, next_hidden = self.memory(feature, hidden)
        base_logits = self._base_forward(feature)
        logits = base_logits + self.recurrent_residual(context)
        with torch.no_grad():
            self.last_diagnostics = {
                "hidden_abs_mean": float(context.abs().mean().cpu()),
                "hidden_std": float(context.std(unbiased=False).cpu()),
                "residual_norm": float(self.recurrent_residual.weight.norm().cpu()),
                "logit_shift_abs_mean": float(
                    (logits - base_logits).abs().mean().cpu()
                ),
            }
        if train:
            return logits, next_hidden
        return logits.detach(), next_hidden.detach()

    def step(
        self, feature: torch.Tensor, hidden: torch.Tensor, train: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, next_hidden = self.sequence(feature.unsqueeze(1), hidden, train=train)
        return logits[:, 0, :], next_hidden

    def forward(self, feature: torch.Tensor, train: bool = True) -> torch.Tensor:
        if feature.ndim != 2:
            raise ValueError("H14 actor feed-forward input must be [batch,feature]")
        hidden = torch.zeros(
            1, feature.shape[0], self.hidden_width, dtype=feature.dtype, device=feature.device
        )
        logits, _ = self.step(feature, hidden, train=train)
        return logits


class RecurrentResidualPPOCritic(PPOCritic):
    """Exact H4 critic plus a zero-initialized causal recurrent value residual."""

    def __init__(self, base_critic: PPOCritic, input_dim: int, hidden_width: int) -> None:
        nn.Module.__init__(self)
        self.fc1 = base_critic.fc1
        self.fc2 = base_critic.fc2
        self.out = base_critic.out
        self.input_dim = int(input_dim)
        self.hidden_width = int(hidden_width)
        self.memory = nn.GRU(self.input_dim, self.hidden_width, batch_first=True)
        self.recurrent_residual = nn.Linear(self.hidden_width, 1, bias=False)
        nn.init.zeros_(self.recurrent_residual.weight)
        self.last_diagnostics: dict[str, float] = {}

    def _base_forward(self, feature: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.fc1(feature))
        hidden = F.relu(self.fc2(hidden))
        return self.out(hidden)

    def sequence(
        self, feature: torch.Tensor, hidden: torch.Tensor, train: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if feature.ndim != 3:
            raise ValueError("H14 critic sequence input must be [batch,time,feature]")
        context, next_hidden = self.memory(feature, hidden)
        base_value = self._base_forward(feature)
        value = base_value + self.recurrent_residual(context)
        with torch.no_grad():
            self.last_diagnostics = {
                "hidden_abs_mean": float(context.abs().mean().cpu()),
                "hidden_std": float(context.std(unbiased=False).cpu()),
                "residual_norm": float(self.recurrent_residual.weight.norm().cpu()),
                "value_shift_abs_mean": float(
                    (value - base_value).abs().mean().cpu()
                ),
            }
        if train:
            return value, next_hidden
        return value.detach(), next_hidden.detach()

    def step(
        self, feature: torch.Tensor, hidden: torch.Tensor, train: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value, next_hidden = self.sequence(feature.unsqueeze(1), hidden, train=train)
        return value[:, 0, :], next_hidden

    def forward(self, feature: torch.Tensor, train: bool = True) -> torch.Tensor:
        if feature.ndim != 2:
            raise ValueError("H14 critic feed-forward input must be [batch,feature]")
        hidden = torch.zeros(
            1, feature.shape[0], self.hidden_width, dtype=feature.dtype, device=feature.device
        )
        value, _ = self.step(feature, hidden, train=train)
        return value


@Registry.register_model("smoke_redesign_h14_shared_recurrent_ppo")
@Registry.register_model("exp_redesign_h14_shared_recurrent_ppo")
@Registry.register_model("confirm_redesign_h14_shared_recurrent_ppo")
@Registry.register_model("shared_recurrent_ppo")
class SharedRecurrentPPOAgent(SharedPPOAgent):
    """H4 shared PPO with separate causal actor/critic memory per intersection."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        self.recurrent_hidden_width = int(
            model_param.get("h14_recurrent_hidden_width", 0)
        )
        self.sequence_length = int(model_param.get("h14_sequence_length", 0))
        if self.recurrent_hidden_width != 32:
            raise ValueError("H14 recurrent hidden width is frozen at 32")
        if self.sequence_length != 16:
            raise ValueError("H14 recurrent sequence length is frozen at 16")

        # Build private recurrent modules without changing the baseline torch RNG
        # state used for action sampling in the paired comparison.
        rng_state = torch.get_rng_state()
        self.actor = RecurrentResidualPPOActor(
            self.actor, self.recurrent_hidden_width
        ).to(self.device)
        self.critic = RecurrentResidualPPOCritic(
            self.critic, self.ob_length, self.recurrent_hidden_width
        ).to(self.device)
        torch.set_rng_state(rng_state)
        self.actor_opt = optim.Adam(
            self.actor.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, eps=1e-7
        )

        self._actor_hidden = self._zero_hidden()
        self._critic_hidden = self._zero_hidden()
        self._action_cache: dict[str, object] | None = None
        self._episode_id = 0
        self._reset_count = 0
        self._query_count = 0
        self._finite_query_count = 0
        self._nonconstant_query_count = 0
        self._h14_update_count = 0
        self._h14_log_interval = max(
            1, int(model_param.get("h14_log_interval_queries", 10))
        )
        self._h14_diagnostic_interval = max(
            1, int(model_param.get("h14_diagnostic_interval_updates", 1))
        )
        self._actor_pre_history: list[np.ndarray] = []
        self._critic_pre_history: list[np.ndarray] = []
        self._actor_post_history: list[np.ndarray] = []
        self._critic_post_history: list[np.ndarray] = []
        self._value_history: list[float] = []
        self._next_value_history: list[float] = []
        self._episode_history: list[int] = []

    def _zero_hidden(self) -> torch.Tensor:
        return torch.zeros(
            1, 1, self.recurrent_hidden_width, dtype=torch.float32, device=self.device
        )

    def reset(self) -> None:
        super().reset()
        self._actor_hidden = self._zero_hidden()
        self._critic_hidden = self._zero_hidden()
        self._action_cache = None
        self._episode_id += 1
        self._reset_count += 1

    def memory_snapshot(self) -> dict[str, object]:
        actor = self._actor_hidden.detach().cpu().reshape(-1)
        critic = self._critic_hidden.detach().cpu().reshape(-1)
        combined = torch.cat([actor, critic])
        return {
            "intersection_id": str(self.inter.id),
            "query_count": self._query_count,
            "finite_query_count": self._finite_query_count,
            "nonconstant_query_count": self._nonconstant_query_count,
            "reset_count": self._reset_count,
            "episode_id": self._episode_id,
            "actor_hidden_abs_mean": float(actor.abs().mean()),
            "critic_hidden_abs_mean": float(critic.abs().mean()),
            "hidden_std": float(combined.std(unbiased=False)),
            "hidden_width": self.recurrent_hidden_width,
            "sequence_length": self.sequence_length,
            "causal_local_history_only": True,
            "per_intersection_hidden": True,
            "cross_intersection_carryover": False,
            "cross_episode_carryover": False,
            "read_only_observation": True,
        }

    def _record_memory_query(
        self, actor_pre: torch.Tensor, actor_post: torch.Tensor,
        critic_pre: torch.Tensor, critic_post: torch.Tensor
    ) -> None:
        self._query_count += 1
        finite = bool(
            torch.isfinite(actor_post).all() and torch.isfinite(critic_post).all()
        )
        self._finite_query_count += int(finite)
        changed = max(
            float((actor_post - actor_pre).abs().max().cpu()),
            float((critic_post - critic_pre).abs().max().cpu()),
        ) > 0.0
        self._nonconstant_query_count += int(changed)
        if self._query_count == 1 or self._query_count % self._h14_log_interval == 0:
            print("[RecurrentMemoryH14] " + json.dumps(self.memory_snapshot(), sort_keys=True))

    def _prepare_action_cache(self, ob, phase) -> dict[str, object]:
        feature = self._build_feature(ob, phase)
        if self._action_cache is not None:
            cached_feature = np.asarray(self._action_cache["feature"])
            if not np.array_equal(feature, cached_feature):
                raise RuntimeError("H14 action cache was reused for a different observation")
            return self._action_cache
        state = torch.tensor(feature, dtype=torch.float32, device=self.device)
        actor_pre = self._actor_hidden.detach().clone()
        critic_pre = self._critic_hidden.detach().clone()
        with torch.no_grad():
            logits, actor_post = self.actor.step(state, actor_pre, train=False)
            value, critic_post = self.critic.step(state, critic_pre, train=False)
        self._record_memory_query(actor_pre, actor_post, critic_pre, critic_post)
        self._action_cache = {
            "feature": feature.copy(),
            "logits": logits.detach(),
            "value": value.detach(),
            "actor_pre": actor_pre,
            "critic_pre": critic_pre,
            "actor_post": actor_post.detach(),
            "critic_post": critic_post.detach(),
        }
        return self._action_cache

    def _commit_action_cache(self) -> None:
        if self._action_cache is None:
            raise RuntimeError("H14 cannot commit an empty action cache")
        self._actor_hidden = self._action_cache["actor_post"].detach().clone()
        self._critic_hidden = self._action_cache["critic_post"].detach().clone()
        self._action_cache = None

    def get_action(self, ob, phase, test=False):
        if (not test) and self.epsilon > 0.0 and np.random.rand() < self.epsilon:
            action = self.sample()
            self.last_action = self.action
            self.action = action
            return action
        cache = self._prepare_action_cache(ob, phase)
        logits = cache["logits"]
        if test:
            action_tensor = torch.argmax(logits, dim=1)
        else:
            action_tensor = Categorical(logits=logits).sample()
        action = action_tensor.detach().cpu().numpy()
        self.last_action = self.action
        self.action = action
        if test:
            self._commit_action_cache()
        return action

    def get_action_prob(self, ob, phase):
        cache = self._prepare_action_cache(ob, phase)
        return F.softmax(cache["logits"], dim=1).detach().cpu()

    def remember(
        self, last_obs, last_phase, actions, actions_prob, rewards,
        obs, cur_phase, done, key
    ) -> None:
        del key
        cache = self._prepare_action_cache(last_obs, last_phase)
        state = np.asarray(cache["feature"], dtype=np.float32)
        next_state = self._build_feature(obs, cur_phase)
        next_tensor = torch.tensor(next_state, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            next_value, _ = self.critic.step(
                next_tensor, cache["critic_post"], train=False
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
        self._actor_pre_history.append(
            cache["actor_pre"].detach().cpu().numpy().reshape(-1).copy()
        )
        self._critic_pre_history.append(
            cache["critic_pre"].detach().cpu().numpy().reshape(-1).copy()
        )
        self._actor_post_history.append(
            cache["actor_post"].detach().cpu().numpy().reshape(-1).copy()
        )
        self._critic_post_history.append(
            cache["critic_post"].detach().cpu().numpy().reshape(-1).copy()
        )
        self._value_history.append(float(cache["value"].reshape(-1)[0].cpu()))
        self._next_value_history.append(float(next_value.reshape(-1)[0].cpu()))
        self._episode_history.append(self._episode_id)
        self._commit_action_cache()

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        super().link_agents(agents)
        if not all(isinstance(agent, SharedRecurrentPPOAgent) for agent in self._linked_agents):
            raise TypeError("all linked H14 agents must be SharedRecurrentPPOAgent")
        if self is self._shared_leader:
            print(
                "[SharedRecurrentPPOH14] linked_intersections={} hidden_width={} "
                "sequence_length={} separate_actor_critic_memory=True "
                "per_intersection_hidden=True zero_initialized_residual_heads=True "
                "pooled_rollouts=True per_intersection_gae=True fixed_route=True "
                "only_signal_control={} disable_route_guidance={}".format(
                    len(self._linked_agents),
                    self.recurrent_hidden_width,
                    self.sequence_length,
                    getattr(self.world, "only_signal_control", None),
                    getattr(self.world, "disable_route_guidance", None),
                )
            )

    @staticmethod
    def _clear_recurrent_history(agent: "SharedRecurrentPPOAgent") -> None:
        agent._actor_pre_history.clear()
        agent._critic_pre_history.clear()
        agent._actor_post_history.clear()
        agent._critic_post_history.clear()
        agent._value_history.clear()
        agent._next_value_history.clear()
        agent._episode_history.clear()

    def _agent_training_data(self, agent: "SharedRecurrentPPOAgent") -> dict[str, object]:
        count = len(agent.buffer)
        lengths = {
            len(agent._actor_pre_history), len(agent._critic_pre_history),
            len(agent._actor_post_history), len(agent._critic_post_history),
            len(agent._value_history), len(agent._next_value_history),
            len(agent._episode_history), count,
        }
        if len(lengths) != 1:
            raise RuntimeError(f"H14 rollout/recurrent history length mismatch: {sorted(lengths)}")
        state = torch.tensor(np.asarray(agent.buffer.s), dtype=torch.float32, device=self.device)
        action = torch.tensor(np.asarray(agent.buffer.a), dtype=torch.int64, device=self.device)
        old_logp = torch.tensor(np.asarray(agent.buffer.old_logp), dtype=torch.float32, device=self.device)
        reward = torch.tensor(np.asarray(agent.buffer.r), dtype=torch.float32, device=self.device)
        done = torch.tensor(np.asarray(agent.buffer.d), dtype=torch.float32, device=self.device)
        value = torch.tensor(agent._value_history, dtype=torch.float32, device=self.device)
        next_value = torch.tensor(agent._next_value_history, dtype=torch.float32, device=self.device)
        episode_ids = list(agent._episode_history)
        advantage = torch.zeros_like(reward)
        returns = torch.zeros_like(reward)
        episode_slices = contiguous_sequence_slices(episode_ids, max(1, count))
        for index, (start, end) in enumerate(episode_slices):
            segment_done = done[start:end].clone()
            if end < count and episode_ids[end] != episode_ids[end - 1]:
                segment_done[-1] = 1.0
            segment_advantage, segment_return = trajectory_gae(
                reward[start:end], segment_done, value[start:end], next_value[start:end],
                self.gamma, self.gae_lambda,
            )
            advantage[start:end] = segment_advantage
            returns[start:end] = segment_return
        return {
            "state": state,
            "action": action,
            "old_logp": old_logp,
            "advantage": advantage,
            "return": returns,
            "actor_pre": torch.tensor(np.asarray(agent._actor_pre_history), dtype=torch.float32, device=self.device),
            "critic_pre": torch.tensor(np.asarray(agent._critic_pre_history), dtype=torch.float32, device=self.device),
            "actor_post": torch.tensor(np.asarray(agent._actor_post_history), dtype=torch.float32, device=self.device),
            "critic_post": torch.tensor(np.asarray(agent._critic_post_history), dtype=torch.float32, device=self.device),
            "episode_ids": episode_ids,
            "intersection_id": str(agent.inter.id),
        }

    def train(self) -> float:
        if self is not self._shared_leader:
            return 0.0
        if not self._shared_link_complete:
            raise RuntimeError("H14 agents must be linked before training")
        if not all(agent.buffer.ready() for agent in self._linked_agents):
            return 0.0
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        agent_data = [self._agent_training_data(agent) for agent in self._linked_agents]
        all_advantage = torch.cat([item["advantage"] for item in agent_data])
        advantage_mean = all_advantage.mean()
        advantage_std = all_advantage.std(unbiased=False) + 1e-8
        chunks: list[dict[str, torch.Tensor]] = []
        hidden_consistency = 0.0
        for item in agent_data:
            item["advantage"] = (item["advantage"] - advantage_mean) / advantage_std
            episode_ids = item["episode_ids"]
            for index in range(len(episode_ids) - 1):
                if episode_ids[index] == episode_ids[index + 1]:
                    hidden_consistency = max(
                        hidden_consistency,
                        float((item["actor_post"][index] - item["actor_pre"][index + 1]).abs().max().cpu()),
                        float((item["critic_post"][index] - item["critic_pre"][index + 1]).abs().max().cpu()),
                    )
            for start, end in contiguous_sequence_slices(episode_ids, self.sequence_length):
                chunks.append({
                    "state": item["state"][start:end],
                    "action": item["action"][start:end],
                    "old_logp": item["old_logp"][start:end],
                    "advantage": item["advantage"][start:end],
                    "return": item["return"][start:end],
                    "actor_h0": item["actor_pre"][start],
                    "critic_h0": item["critic_pre"][start],
                })
        if not chunks:
            raise RuntimeError("H14 produced no recurrent training sequences")

        chunk_batch_size = max(1, self.batch_size // self.sequence_length)
        total_loss = 0.0
        optimizer_steps = 0
        sequence_max_observed = max(int(chunk["state"].shape[0]) for chunk in chunks)
        for _ in range(self.ppo_epochs):
            order = torch.randperm(len(chunks)).tolist()
            for offset in range(0, len(order), chunk_batch_size):
                group = [chunks[index] for index in order[offset:offset + chunk_batch_size]]
                batch = len(group)
                length = max(int(chunk["state"].shape[0]) for chunk in group)
                state = torch.zeros(batch, length, self.ob_length, device=self.device)
                action = torch.zeros(batch, length, dtype=torch.int64, device=self.device)
                old_logp = torch.zeros(batch, length, device=self.device)
                advantage = torch.zeros(batch, length, device=self.device)
                return_value = torch.zeros(batch, length, device=self.device)
                mask = torch.zeros(batch, length, dtype=torch.bool, device=self.device)
                actor_h0 = torch.stack([chunk["actor_h0"] for chunk in group], dim=0).unsqueeze(0)
                critic_h0 = torch.stack([chunk["critic_h0"] for chunk in group], dim=0).unsqueeze(0)
                for row, chunk in enumerate(group):
                    size = int(chunk["state"].shape[0])
                    state[row, :size] = chunk["state"]
                    action[row, :size] = chunk["action"]
                    old_logp[row, :size] = chunk["old_logp"]
                    advantage[row, :size] = chunk["advantage"]
                    return_value[row, :size] = chunk["return"]
                    mask[row, :size] = True

                logits, _ = self.actor.sequence(state, actor_h0, train=True)
                distribution = Categorical(logits=logits)
                new_logp = distribution.log_prob(action)
                valid_new_logp = new_logp[mask]
                valid_old_logp = old_logp[mask]
                valid_advantage = advantage[mask]
                ratio = torch.exp(valid_new_logp - valid_old_logp)
                surrogate = ratio * valid_advantage
                clipped_surrogate = torch.clamp(
                    ratio, 1.0 - self.clip_range, 1.0 + self.clip_range
                ) * valid_advantage
                policy_loss = -torch.min(surrogate, clipped_surrogate).mean()
                policy_loss -= self.entropy_coef * distribution.entropy()[mask].mean()

                value_prediction, _ = self.critic.sequence(state, critic_h0, train=True)
                value_loss = F.mse_loss(value_prediction.squeeze(-1)[mask], return_value[mask])
                loss = policy_loss + self.value_coef * value_loss
                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip and self.grad_clip > 0:
                    clip_grad_norm_(self.actor.parameters(), self.grad_clip)
                    clip_grad_norm_(self.critic.parameters(), self.grad_clip)
                self.actor_opt.step()
                self.critic_opt.step()
                total_loss += float(loss.detach().cpu())
                optimizer_steps += 1

        self._h14_update_count += 1
        if self._h14_update_count == 1 or self._h14_update_count % self._h14_diagnostic_interval == 0:
            snapshots = [agent.memory_snapshot() for agent in self._linked_agents]
            actor_diag = self.actor.last_diagnostics
            critic_diag = self.critic.last_diagnostics
            print(
                "[SharedRecurrentPPOH14Diagnostic] update={} actor_residual_norm={:.9f} "
                "critic_residual_norm={:.9f} actor_logit_shift_abs_mean={:.9f} "
                "critic_value_shift_abs_mean={:.9f} rollout_hidden_consistency_max_abs={:.9f} "
                "sequence_max_observed={} sequence_limit={} no_cross_episode=True "
                "no_cross_intersection=True observed_intersections={} nonconstant_intersections={} "
                "finite_intersections={}".format(
                    self._h14_update_count,
                    float(actor_diag.get("residual_norm", 0.0)),
                    float(critic_diag.get("residual_norm", 0.0)),
                    float(actor_diag.get("logit_shift_abs_mean", 0.0)),
                    float(critic_diag.get("value_shift_abs_mean", 0.0)),
                    hidden_consistency,
                    sequence_max_observed,
                    self.sequence_length,
                    sum(int(item["query_count"] > 0) for item in snapshots),
                    sum(int(item["nonconstant_query_count"] > 0) for item in snapshots),
                    sum(int(item["finite_query_count"] == item["query_count"] and item["query_count"] > 0) for item in snapshots),
                )
            )
        for agent in self._linked_agents:
            agent.buffer.clear()
            self._clear_recurrent_history(agent)
        return total_loss / max(1, optimizer_steps)
