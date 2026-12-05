"""Topology-local neighbor-context PPO for the frozen H13 experiment."""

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

from .ppo import PPOActor, PPOCritic, PPOAgent, _get_param
from .shared_ppo import SharedPPOAgent, trajectory_gae


def validate_neighbor_adjacency(adjacency: np.ndarray) -> np.ndarray:
    """Validate and return a float32 symmetric one-hop adjacency matrix."""
    value = np.asarray(adjacency, dtype=np.float32)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError(f"H13 adjacency must be square, got {value.shape}")
    if value.shape[0] < 2:
        raise ValueError("H13 adjacency requires at least two intersections")
    if not np.isfinite(value).all():
        raise ValueError("H13 adjacency contains non-finite values")
    if not np.all(np.isin(value, (0.0, 1.0))):
        raise ValueError("H13 adjacency must be binary")
    if not np.array_equal(value, value.T):
        raise ValueError("H13 adjacency must be symmetric")
    if np.any(np.diag(value) != 0.0):
        raise ValueError("H13 adjacency must not contain self-loops")
    degrees = value.sum(axis=1)
    if np.any(degrees <= 0.0):
        raise ValueError("H13 adjacency contains an isolated intersection")
    return value


def degree_normalized_neighbor_mean(
    states: torch.Tensor, adjacency: torch.Tensor
) -> torch.Tensor:
    """Aggregate [N,D] or [N,T,D] states over frozen one-hop neighbors."""
    if states.ndim not in (2, 3):
        raise ValueError(
            f"H13 synchronized state tensor must be [N,D] or [N,T,D], got {tuple(states.shape)}"
        )
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("H13 adjacency tensor must be square")
    if states.shape[0] != adjacency.shape[0]:
        raise ValueError(
            f"H13 state/adjacency intersection mismatch: {states.shape[0]} != {adjacency.shape[0]}"
        )
    if not torch.isfinite(states).all() or not torch.isfinite(adjacency).all():
        raise ValueError("H13 synchronized state or adjacency contains non-finite values")
    degrees = adjacency.sum(dim=1, keepdim=True)
    if torch.any(degrees <= 0.0):
        raise ValueError("H13 adjacency contains an isolated intersection")
    weights = adjacency / degrees
    if states.ndim == 2:
        return torch.einsum("ij,jd->id", weights, states)
    return torch.einsum("ij,jtd->itd", weights, states)


def _node_id_candidates(tls_id: str):
    yield tls_id
    if tls_id.startswith("GS_"):
        yield tls_id[3:]
    else:
        yield "GS_" + tls_id


def build_frozen_neighbor_adjacency(world) -> np.ndarray:
    """Build strict symmetric one-hop connectivity from the frozen SUMO net."""
    import sumolib

    net = sumolib.net.readNet(world.net)
    tls_ids = list(world.intersection_ids)
    node_by_rank = []
    node_id_to_rank: dict[str, int] = {}
    for rank, tls_id in enumerate(tls_ids):
        node = None
        for candidate in _node_id_candidates(str(tls_id)):
            try:
                node = net.getNode(candidate)
            except Exception:
                node = None
            if node is not None:
                break
        if node is None:
            raise ValueError(f"H13 cannot map traffic light {tls_id!r} to a SUMO node")
        node_by_rank.append(node)
        node_id_to_rank[node.getID()] = rank

    adjacency = np.zeros((len(tls_ids), len(tls_ids)), dtype=np.float32)
    for rank, node in enumerate(node_by_rank):
        connected_ids = set()
        for edge in node.getIncoming() or []:
            connected_ids.add(edge.getFromNode().getID())
        for edge in node.getOutgoing() or []:
            connected_ids.add(edge.getToNode().getID())
        for node_id in connected_ids:
            other = node_id_to_rank.get(node_id)
            if other is not None and other != rank:
                adjacency[rank, other] = 1.0
                adjacency[other, rank] = 1.0
    return validate_neighbor_adjacency(adjacency)


def _split_local_neighbor(
    feature: torch.Tensor, local_dim: int, neighbor_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    expected = int(local_dim) + int(neighbor_dim)
    if feature.shape[-1] != expected:
        raise ValueError(
            f"H13 feature width mismatch: expected {expected}, got {feature.shape[-1]}"
        )
    return feature[..., :local_dim], feature[..., local_dim:]


class LocalNeighborPPOActor(PPOActor):
    """H4 actor plus zero-initialized one-hop-context input columns."""

    def __init__(self, base_actor: PPOActor, neighbor_dim: int) -> None:
        nn.Module.__init__(self)
        self.local_dim = int(base_actor.fc1.in_features)
        self.neighbor_dim = int(neighbor_dim)
        if self.local_dim != self.neighbor_dim:
            raise ValueError("H13 neighbor context must match the local feature width")
        self.fc1 = base_actor.fc1
        self.fc2 = base_actor.fc2
        self.out = base_actor.out
        rng_after_base = torch.get_rng_state()
        self.neighbor_fc1 = nn.Linear(
            self.neighbor_dim, self.fc1.out_features, bias=False
        )
        nn.init.zeros_(self.neighbor_fc1.weight)
        torch.set_rng_state(rng_after_base)
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        local, neighbor = _split_local_neighbor(
            feature, self.local_dim, self.neighbor_dim
        )
        local_hidden = self.fc1(local)
        base_logits = self.out(F.relu(self.fc2(F.relu(local_hidden))))
        logits = self.out(
            F.relu(self.fc2(F.relu(local_hidden + self.neighbor_fc1(neighbor))))
        )
        with torch.no_grad():
            self.last_diagnostics = {
                "neighbor_context_abs_mean": float(neighbor.abs().mean().cpu()),
                "neighbor_context_std": float(neighbor.std(unbiased=False).cpu()),
                "neighbor_column_norm": float(
                    self.neighbor_fc1.weight.norm().detach().cpu()
                ),
                "logit_shift_abs_mean": float(
                    (logits - base_logits).abs().mean().cpu()
                ),
            }
        return logits


class LocalNeighborPPOCritic(PPOCritic):
    """H4 critic plus zero-initialized one-hop-context input columns."""

    def __init__(self, base_critic: PPOCritic, neighbor_dim: int) -> None:
        nn.Module.__init__(self)
        self.local_dim = int(base_critic.fc1.in_features)
        self.neighbor_dim = int(neighbor_dim)
        if self.local_dim != self.neighbor_dim:
            raise ValueError("H13 neighbor context must match the local feature width")
        self.fc1 = base_critic.fc1
        self.fc2 = base_critic.fc2
        self.out = base_critic.out
        rng_after_base = torch.get_rng_state()
        self.neighbor_fc1 = nn.Linear(
            self.neighbor_dim, self.fc1.out_features, bias=False
        )
        nn.init.zeros_(self.neighbor_fc1.weight)
        torch.set_rng_state(rng_after_base)
        self.last_diagnostics: dict[str, float] = {}

    def _forward(self, feature: torch.Tensor) -> torch.Tensor:
        local, neighbor = _split_local_neighbor(
            feature, self.local_dim, self.neighbor_dim
        )
        local_hidden = self.fc1(local)
        base_value = self.out(F.relu(self.fc2(F.relu(local_hidden))))
        value = self.out(
            F.relu(self.fc2(F.relu(local_hidden + self.neighbor_fc1(neighbor))))
        )
        with torch.no_grad():
            self.last_diagnostics = {
                "neighbor_context_abs_mean": float(neighbor.abs().mean().cpu()),
                "neighbor_context_std": float(neighbor.std(unbiased=False).cpu()),
                "neighbor_column_norm": float(
                    self.neighbor_fc1.weight.norm().detach().cpu()
                ),
                "value_shift_abs_mean": float(
                    (value - base_value).abs().mean().cpu()
                ),
            }
        return value


@Registry.register_model("smoke_redesign_h13_shared_local_neighbor_ppo")
@Registry.register_model("exp_redesign_h13_shared_local_neighbor_ppo")
@Registry.register_model("confirm_redesign_h13_shared_local_neighbor_ppo")
@Registry.register_model("shared_local_neighbor_ppo")
class SharedLocalNeighborPPOAgent(SharedPPOAgent):
    """H4 shared PPO with synchronized one-hop context in actor and critic."""

    requires_joint_action_context = True

    def __init__(self, world, rank):
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"],
            primary="setting",
            fallback="model_setting",
        )
        aggregation = str(model_param.get("h13_neighbor_aggregation", ""))
        if aggregation != "synchronized_degree_normalized_one_hop_mean":
            raise ValueError(
                "H13 neighbor aggregation must be synchronized_degree_normalized_one_hop_mean"
            )
        self.local_dim = int(self.ob_length)
        self.neighbor_dim = self.local_dim
        self.actor = LocalNeighborPPOActor(self.actor, self.neighbor_dim).to(self.device)
        self.critic = LocalNeighborPPOCritic(self.critic, self.neighbor_dim).to(
            self.device
        )
        self.actor_opt = optim.Adam(
            self.actor.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, eps=1e-7
        )
        self._h13_update_count = 0
        self._h13_decision_count = 0
        self._h13_diagnostic_interval = max(
            1, int(model_param.get("h13_diagnostic_interval_updates", 20))
        )
        self._h13_context_interval = max(
            1, int(model_param.get("h13_context_interval_decisions", 10))
        )
        self._h13_adjacency_np: np.ndarray | None = None
        self._h13_adjacency: torch.Tensor | None = None
        self._h13_prepared_feature: np.ndarray | None = None
        self._h13_prepared_local: np.ndarray | None = None
        self._h13_prepared_neighbor: np.ndarray | None = None
        self._h13_action_neighbor_history: list[np.ndarray] = []
        self._last_neighbor_snapshot: dict[str, object] = {}

    @staticmethod
    def _stack_linked_buffers(
        agents: Sequence["SharedLocalNeighborPPOAgent"],
        field: str,
        device: torch.device,
    ) -> torch.Tensor:
        lengths = [len(getattr(agent.buffer, field)) for agent in agents]
        if len(set(lengths)) != 1:
            raise RuntimeError(
                f"H13 linked rollout lengths are not synchronized for {field}: {lengths}"
            )
        value = np.stack(
            [np.asarray(getattr(agent.buffer, field)) for agent in agents], axis=0
        )
        tensor = torch.tensor(value, dtype=torch.float32, device=device)
        if not torch.isfinite(tensor).all():
            raise ValueError(f"H13 linked rollout {field} contains non-finite values")
        return tensor

    def link_agents(self, agents: Sequence[PPOAgent]) -> None:
        super().link_agents(agents)
        leader = self._shared_leader
        if not isinstance(leader, SharedLocalNeighborPPOAgent):
            raise TypeError("H13 shared leader must be SharedLocalNeighborPPOAgent")
        if leader._h13_adjacency_np is None:
            adjacency = build_frozen_neighbor_adjacency(self.world)
            if adjacency.shape[0] != len(leader._linked_agents):
                raise ValueError(
                    "H13 adjacency size does not match the linked intersection count"
                )
            leader._h13_adjacency_np = adjacency
            leader._h13_adjacency = torch.tensor(
                adjacency, dtype=torch.float32, device=leader.device
            )
        for agent in leader._linked_agents:
            if not isinstance(agent, SharedLocalNeighborPPOAgent):
                raise TypeError("all linked H13 agents must share the H13 class")
            agent._h13_adjacency_np = leader._h13_adjacency_np
            agent._h13_adjacency = leader._h13_adjacency
        if self is leader:
            degrees = leader._h13_adjacency_np.sum(axis=1).astype(int).tolist()
            print(
                "[SharedLocalNeighborPPOH13] linked_intersections={} local_dim={} "
                "neighbor_dim={} aggregation={} actor_neighbor_context=True "
                "critic_neighbor_context=True zero_initialized_neighbor_columns=True "
                "degree_min={} degree_max={} pooled_rollouts=True "
                "per_intersection_gae=True only_signal_control={} "
                "disable_route_guidance={}".format(
                    len(leader._linked_agents),
                    leader.local_dim,
                    leader.neighbor_dim,
                    "synchronized_degree_normalized_one_hop_mean",
                    min(degrees),
                    max(degrees),
                    getattr(self.world, "only_signal_control", None),
                    getattr(self.world, "disable_route_guidance", None),
                )
            )

    def prepare_joint_context(self, observations, phases, test: bool = False) -> None:
        leader = self._shared_leader
        if self is not leader:
            leader.prepare_joint_context(observations, phases, test=test)
            return
        if not self._shared_link_complete or self._h13_adjacency is None:
            raise RuntimeError("H13 agents must be linked before preparing context")
        linked = list(self._linked_agents)
        if len(observations) != len(linked) or len(phases) != len(linked):
            raise ValueError("H13 joint observation count does not match linked agents")
        local_np = np.stack(
            [
                np.squeeze(agent._build_feature(observations[i], phases[i]), axis=0)
                for i, agent in enumerate(linked)
            ],
            axis=0,
        ).astype(np.float32)
        local = torch.tensor(local_np, dtype=torch.float32, device=self.device)
        neighbor = degree_normalized_neighbor_mean(local, self._h13_adjacency)
        neighbor_np = neighbor.detach().cpu().numpy().astype(np.float32)
        for index, agent in enumerate(linked):
            agent._h13_prepared_local = local_np[index].copy()
            agent._h13_prepared_neighbor = neighbor_np[index].copy()
            agent._h13_prepared_feature = np.concatenate(
                [local_np[index], neighbor_np[index]], axis=0
            ).reshape(1, -1)
        self._h13_decision_count += 1
        degrees = self._h13_adjacency.sum(dim=1)
        self._last_neighbor_snapshot = {
            "decision": self._h13_decision_count,
            "linked_intersections": len(linked),
            "local_dim": self.local_dim,
            "adjacency_edges_undirected": int(self._h13_adjacency.sum().item() / 2),
            "degree_min": int(degrees.min().item()),
            "degree_max": int(degrees.max().item()),
            "finite": bool(torch.isfinite(neighbor).all()),
            "nonconstant": float(neighbor.std(unbiased=False).item()) > 0.0,
            "neighbor_std": float(neighbor.std(unbiased=False).item()),
            "aggregation": "synchronized_degree_normalized_one_hop_mean",
            "actor_neighbor_context": True,
            "critic_neighbor_context": True,
            "read_only": True,
            "test": bool(test),
        }
        if self._h13_decision_count == 1 or (
            self._h13_decision_count % self._h13_context_interval == 0
        ):
            print(
                "[LocalNeighborContextH13] "
                + json.dumps(self._last_neighbor_snapshot, sort_keys=True)
            )

    def neighbor_snapshot(self) -> dict[str, object]:
        return dict(self._shared_leader._last_neighbor_snapshot)

    def _prepared_feature(self, ob, phase) -> np.ndarray:
        if self._h13_prepared_feature is None or self._h13_prepared_local is None:
            raise RuntimeError("H13 joint action context was not prepared")
        local = np.squeeze(self._build_feature(ob, phase), axis=0)
        if not np.allclose(local, self._h13_prepared_local, atol=1e-6, rtol=0.0):
            raise RuntimeError("H13 prepared local feature does not match action input")
        return self._h13_prepared_feature

    def get_action(self, ob, phase, test=False):
        if (not test) and (self.epsilon > 0.0) and (np.random.rand() < self.epsilon):
            action = self.sample()
            self.last_action = self.action
            self.action = action
            return action
        feature = self._prepared_feature(ob, phase)
        state = torch.tensor(feature, dtype=torch.float32, device=self.device)
        logits = self.actor(state, train=False)
        action = torch.argmax(logits, dim=1) if test else Categorical(logits=logits).sample()
        value = action.detach().cpu().numpy()
        self.last_action = self.action
        self.action = value
        return value

    def get_action_prob(self, ob, phase):
        feature = self._prepared_feature(ob, phase)
        state = torch.tensor(feature, dtype=torch.float32, device=self.device)
        logits = self.actor(state, train=False)
        return F.softmax(logits, dim=1).detach().cpu()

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
    ):
        if self._h13_prepared_neighbor is None:
            raise RuntimeError("H13 cannot remember without prepared neighbor context")
        super().remember(
            last_obs,
            last_phase,
            actions,
            actions_prob,
            rewards,
            obs,
            cur_phase,
            done,
            key,
        )
        self._h13_action_neighbor_history.append(
            self._h13_prepared_neighbor.copy()
        )

    def reset(self):
        super().reset()
        self._h13_prepared_feature = None
        self._h13_prepared_local = None
        self._h13_prepared_neighbor = None

    def train(self) -> float:
        if self is not self._shared_leader:
            return 0.0
        if not self._shared_link_complete or self._h13_adjacency is None:
            raise RuntimeError("H13 agents must be linked before training")
        if not all(agent.buffer.ready() for agent in self._linked_agents):
            return 0.0
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        linked = list(self._linked_agents)
        states_by_agent = self._stack_linked_buffers(linked, "s", self.device)
        next_states_by_agent = self._stack_linked_buffers(linked, "sp", self.device)
        if states_by_agent.shape != next_states_by_agent.shape:
            raise RuntimeError("H13 current/next synchronized rollout shapes differ")
        neighbor_state = degree_normalized_neighbor_mean(
            states_by_agent, self._h13_adjacency
        )
        neighbor_next_state = degree_normalized_neighbor_mean(
            next_states_by_agent, self._h13_adjacency
        )
        augmented_state = torch.cat([states_by_agent, neighbor_state], dim=2)
        augmented_next_state = torch.cat(
            [next_states_by_agent, neighbor_next_state], dim=2
        )

        consistency_errors = []
        for index, agent in enumerate(linked):
            history = np.asarray(agent._h13_action_neighbor_history, dtype=np.float32)
            expected = neighbor_state[index].detach().cpu().numpy()
            if history.shape != expected.shape:
                raise RuntimeError(
                    f"H13 action/rollout context shape mismatch: {history.shape} != {expected.shape}"
                )
            consistency_errors.append(float(np.max(np.abs(history - expected))))
        consistency_max = max(consistency_errors, default=float("inf"))
        if consistency_max > 1e-6:
            raise RuntimeError(
                f"H13 action/rollout neighbor context mismatch: {consistency_max}"
            )

        actor_states: list[torch.Tensor] = []
        actions: list[torch.Tensor] = []
        old_logps: list[torch.Tensor] = []
        advantages: list[torch.Tensor] = []
        returns: list[torch.Tensor] = []
        for index, agent in enumerate(linked):
            state = augmented_state[index]
            next_state = augmented_next_state[index]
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
            actor_states.append(state)
            actions.append(action)
            old_logps.append(old_logp)
            advantages.append(advantage)
            returns.append(return_value)

        state = torch.cat(actor_states, dim=0)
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
                    torch.clamp(
                        ratio, 1.0 - self.clip_range, 1.0 + self.clip_range
                    )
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

        self._h13_update_count += 1
        actor_diag = self.actor.last_diagnostics
        critic_diag = self.critic.last_diagnostics
        if self._h13_update_count == 1 or (
            self._h13_update_count % self._h13_diagnostic_interval == 0
        ):
            print(
                "[SharedLocalNeighborPPOH13Diagnostic] update={} "
                "neighbor_context_abs_mean={:.9f} neighbor_context_std={:.9f} "
                "action_rollout_context_max_abs_error={:.9f} "
                "actor_neighbor_column_norm={:.9f} actor_logit_shift_abs_mean={:.9f} "
                "critic_neighbor_column_norm={:.9f} critic_value_shift_abs_mean={:.9f} "
                "synchronized_intersections={} actor_neighbor_context=True "
                "critic_neighbor_context=True".format(
                    self._h13_update_count,
                    float(actor_diag.get("neighbor_context_abs_mean", 0.0)),
                    float(actor_diag.get("neighbor_context_std", 0.0)),
                    consistency_max,
                    float(actor_diag.get("neighbor_column_norm", 0.0)),
                    float(actor_diag.get("logit_shift_abs_mean", 0.0)),
                    float(critic_diag.get("neighbor_column_norm", 0.0)),
                    float(critic_diag.get("value_shift_abs_mean", 0.0)),
                    len(linked),
                )
            )

        for agent in linked:
            agent.buffer.clear()
            agent._h13_action_neighbor_history.clear()
        return total_loss / max(1, self.ppo_epochs)
