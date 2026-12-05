"""H32 causal native views and a full on-policy update path; no simulator launch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from utils.traffic.h29_common_interval import NativeIntervalRewards
from utils.traffic.h31_current_features import collect_node
from utils.traffic.pareto_asymmetric_ppo import (
    LocalParetoModel, NetworkParetoModel, clipped_surrogates, guarded_transaction,
    permute_current_labels, vector_gae,
)


class NativeDimensionNetwork(NetworkParetoModel):
    """No padding: each of16 physical vectors retains its actual native length."""

    def __init__(self, dimensions: Sequence[int], *, hidden: int = 128,
                 behavior_enabled: bool = False) -> None:
        nn.Module.__init__(self)
        if len(dimensions) != 16 or any(not isinstance(d, int) or d <= 0 for d in dimensions):
            raise ValueError("sixteen explicit positive native dimensions required")
        self.dimensions = tuple(dimensions)
        self.nodes = nn.ModuleList(LocalParetoModel(d, hidden=hidden, behavior_enabled=behavior_enabled)
                                   for d in dimensions)

    def forward(self, physical: Sequence[Tensor], shares: Tensor | None = None,
                available: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if len(physical) != 16 or any(x.ndim != 2 for x in physical):
            raise ValueError("sixteen native physical batches required")
        n = len(physical[0])
        if any(len(x) != n for x in physical):
            raise ValueError("all16 batches must have identical rows")
        if shares is not None and shares.shape != (n, 16, 4, 3):
            raise ValueError("all16 phase style shape required")
        if available is not None and available.shape != (n, 16, 4):
            raise ValueError("all16 availability shape required")
        result = [node(x, None if shares is None else shares[:, i],
                       None if available is None else available[:, i])
                  for i, (node, x) in enumerate(zip(self.nodes, physical))]
        return torch.stack([r[0] for r in result], 1), torch.stack([r[1] for r in result], 1)


def model_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def initialize_from_native(model: NativeDimensionNetwork, agents: Sequence[Any]) -> None:
    """Copy NEW untrained native tensors, never a saved checkpoint."""
    if len(agents) != 16:
        raise ValueError("all16 native initialization templates required")
    with torch.no_grad():
        for node, agent in zip(model.nodes, agents):
            for destination, source in ((node.actor[0], agent.actor.fc1),
                                        (node.actor[2], agent.actor.fc2),
                                        (node.actor[4], agent.actor.out),
                                        (node.critic[0], agent.critic.fc1),
                                        (node.critic[2], agent.critic.fc2)):
                if destination.weight.shape != source.weight.shape:
                    raise ValueError("native actor/critic physical dimension changed")
                destination.weight.copy_(source.weight)
                destination.bias.copy_(source.bias)
            node.critic[4].weight[0].copy_(agent.critic.out.weight[0])
            node.critic[4].bias[0].copy_(agent.critic.out.bias[0])
            node.style_value.weight.zero_()


def native_physical_view(agents: Sequence[Any]) -> tuple[list[Tensor], list[dict[str, Any]]]:
    if len(agents) != 16:
        raise ValueError("all16 native PPO generators required")
    tensors, raw = [], []
    for agent in agents:
        ob, phase = agent.get_ob(), agent.get_phase()
        feature = agent._build_feature(ob, phase)
        if feature.shape != (1, agent.ob_length) or not np.isfinite(feature).all():
            raise ValueError("native feature length/nonfinite failure")
        tensors.append(torch.tensor(feature, dtype=torch.float32))
        raw.append({"ob": np.asarray(ob).tolist(), "phase": np.asarray(phase).tolist(),
                    "feature": feature.tolist(), "dimension": agent.ob_length})
    return tensors, raw


def phase_style_view(raw_nodes: Sequence[Mapping[str, Any]], *,
                     permutation_generator: torch.Generator | None = None
                     ) -> tuple[Tensor, Tensor, list[dict[str, Any]]]:
    """Aggregate only current labels AFTER optional current-vehicle permutation."""
    if len(raw_nodes) != 16:
        raise ValueError("all16 current source records required")
    nodes = deepcopy(raw_nodes)
    vehicles = [v for node in nodes for v in node["vehicles"]]
    keys = [(str(node["intersection_id"]), str(v["vehicle"]))
            for node in nodes for v in node["vehicles"]]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate current vehicle attribution")
    labels = torch.tensor([v["style"] if v["style"] in (0, 1, 2) else -1 for v in vehicles],
                          dtype=torch.long)
    observed = labels >= 0
    mapped = labels if permutation_generator is None else permute_current_labels(
        labels, observed, generator=permutation_generator)
    manifest = []
    for key, original, new, v in zip(keys, labels.tolist(), mapped.tolist(), vehicles):
        manifest.append({"node": key[0], "vehicle": key[1], "original": original,
                         "applied": new, "available": original >= 0})
        v["style"] = new if new >= 0 else None
    shares, masks = [], []
    for node in nodes:
        if len(node["phases"]) != 4:
            raise ValueError("four unchanged phases required")
        node_shares, node_masks = [], []
        for phase in node["phases"]:
            links = {tuple(p) for p in phase["links"]}
            mass, known = 0., 0.
            counts = np.zeros(3)
            for v in node["vehicles"]:
                assignments = v["assignment"]
                weights = [float(a["weight"]) for a in assignments]
                if (not weights or not np.isfinite(weights).all() or min(weights) <= 0
                        or abs(sum(weights) - 1) > 1e-10):
                    raise ValueError("current vehicle attribution weights must sum to1")
                w = sum(float(a["weight"]) for a in assignments if tuple(a["pair"]) in links)
                mass += w
                if v["style"] in (0, 1, 2):
                    known += w; counts[v["style"]] += w
            available = mass > 0 and abs(known - mass) <= 1e-10
            node_shares.append(counts / mass if available else np.zeros(3))
            node_masks.append(available)
        shares.append(node_shares); masks.append(node_masks)
    return (torch.tensor(np.asarray(shares)[None], dtype=torch.float32),
            torch.tensor(np.asarray(masks)[None], dtype=torch.bool), manifest)


def collect_native_frame(world: Any, agents: Sequence[Any], style_types: Mapping[str, int],
                         *, permutation_generator: torch.Generator | None = None) -> dict[str, Any]:
    physical, native = native_physical_view(agents)
    raw = [collect_node(world.eng, inter, style_types) for inter in world.intersections]
    shares, available, manifest = phase_style_view(raw, permutation_generator=permutation_generator)
    return {"physical": physical, "shares": shares, "available": available,
            "time": float(world.eng.simulation.getTime()), "raw_native": native,
            "raw_behavior": raw, "label_manifest": manifest}


def native_interval_signals(rows: Sequence[Mapping[str, Any]], node_ids: Sequence[str],
                            *, step_seconds: float = .5, action_ticks: int = 20) -> Tensor:
    """Complete native tick rewards, rebuilt actual queue/signed delay broadcast."""
    if (len(rows) != action_ticks or action_ticks != 20 or step_seconds != .5
            or len(node_ids) != 16 or len(set(node_ids)) != 16):
        raise ValueError("one complete interval and16unique nodes required")
    accumulator = NativeIntervalRewards(16, action_ticks)
    queue, delay = [], []
    for t, row in enumerate(rows):
        if not all(np.isfinite(float(row[k])) for k in ("time", "queue", "delay")):
            raise ValueError("finite native clock/metrics required")
        if t and abs(float(row["time"]) - float(rows[t-1]["time"]) - step_seconds) > 1e-9:
            raise ValueError("noncausal/discontinuous tick clock")
        reward = [r["actual_reward"] for r in row["reward_raw"]]
        if any(float(np.float32(v)) != v for v in reward):
            raise ValueError("native float32 tick reward precision changed")
        accumulator.add(reward)
        local_q, local_d = [], []
        for node in node_ids:
            roads = row["nodes"][node]["roads"]
            if not roads or any(not road for road in roads):
                raise ValueError("native incoming road/lane mapping empty")
            lanes = [row["lanes"][lane] for road in roads for lane in road]
            if any(not np.isfinite(x["speeds"]).all() or not np.isfinite(x["limit"]) or x["limit"] <= 0 for x in lanes):
                raise ValueError("finite current speeds/positive native limit required")
            local_q.append(sum(sum(v < .1 for v in x["speeds"]) for x in lanes))
            local_d.append(float(np.mean([np.mean([
                1 - np.mean(row["lanes"][l]["speeds"]) / row["lanes"][l]["limit"]
                if row["lanes"][l]["speeds"] else 0. for l in road]) for road in roads])))
        q, d = float(np.mean(local_q)), float(np.mean(local_d))
        if abs(q - row["queue"]) > 1e-7 or abs(d - row["delay"]) > 1e-7:
            raise ValueError("native/common metric arithmetic mismatch")
        queue.append(q); delay.append(d)
    result = np.column_stack((accumulator.mean(), np.repeat(np.mean(queue), 16),
                              np.repeat(np.mean(delay), 16)))
    return torch.tensor(result, dtype=torch.float32)


def segmented_gae(signals: Tensor, values: Tensor, next_values: Tensor,
                  terminal: Tensor, reset_after: Tensor, *, gamma: float = .99,
                  gae_lambda: float = .95) -> tuple[Tensor, Tensor]:
    if (not len(signals) or len(terminal) != len(signals)
            or reset_after.shape != terminal.shape or reset_after.dtype != torch.bool
            or terminal.dtype != torch.bool or terminal.ndim != 1
            or torch.any(terminal & ~reset_after)):
        raise ValueError("explicit reset boundaries and true terminals required")
    advantage, target = torch.zeros_like(signals), torch.zeros_like(values)
    start = 0
    endings = [i + 1 for i, boundary in enumerate(reset_after.tolist()) if boundary]
    if not endings or endings[-1] != len(signals): endings.append(len(signals))
    for end in endings:
        masks = terminal[start:end]
        while masks.ndim < signals.ndim - 1: masks = masks.unsqueeze(-1)
        masks = masks.expand(signals[start:end].shape[:-1])
        advantage[start:end], target[start:end] = vector_gae(signals[start:end], values[start:end],
            next_values[start:end], masks, gamma=gamma, gae_lambda=gae_lambda)
        start = end
    return advantage.detach(), target.detach()


@dataclass
class Transition:
    physical: list[Tensor]
    shares: Tensor
    available: Tensor
    next_physical: list[Tensor]
    next_shares: Tensor
    next_available: Tensor
    actions: Tensor
    old_logp: Tensor
    values: Tensor
    next_values: Tensor
    signals: Tensor
    terminal: bool
    truncated: bool
    episode: int
    time: float
    next_time: float
    weight_sha: str


class OnPolicyRollout:
    def __init__(self, interval_seconds: float = 10., capacity: int = 1024) -> None:
        if not np.isfinite(interval_seconds) or interval_seconds != 10. or capacity != 1024:
            raise ValueError("native1024 rollout and positive interval required")
        self.interval_seconds, self.capacity = interval_seconds, capacity
        self.records: list[Transition] = []

    def append(self, transition: Transition) -> None:
        t = transition
        if (len(self.records) >= self.capacity or len(t.physical) != 16 or len(t.next_physical) != 16
                or any(x.ndim != 2 or x.shape[0] != 1 for x in (*t.physical, *t.next_physical))
                or any(a.shape != b.shape for a, b in zip(t.physical, t.next_physical))
                or t.actions.shape != (16,) or t.actions.dtype != torch.long
                or t.old_logp.shape != (16,) or t.signals.shape != (16, 3)
                or t.values.shape != (16, 3) or t.next_values.shape != (16, 3)
                or t.shares.shape != (1, 16, 4, 3) or t.next_shares.shape != t.shares.shape
                or t.available.shape != (1, 16, 4) or t.next_available.shape != t.available.shape
                or t.available.dtype != torch.bool or t.next_available.dtype != torch.bool
                or not isinstance(t.terminal, bool) or not isinstance(t.truncated, bool)
                or not isinstance(t.episode, int) or t.episode < 0
                or t.terminal and t.truncated or not t.weight_sha
                or not np.isfinite((t.time, t.next_time)).all()
                or abs(t.next_time - t.time - self.interval_seconds) > 1e-9
                or torch.any((t.actions < 0) | (t.actions >= 4))
                or not all(torch.isfinite(x).all() for x in (*t.physical, *t.next_physical,
                            t.shares, t.next_shares, t.old_logp, t.signals, t.values, t.next_values))
                or torch.any(t.signals[:, 1] < 0)
                or not torch.equal(t.signals[:, 1:], t.signals[0, 1:].expand(16, 2))):
            raise ValueError("invalid causal all16 native transition")
        if self.records:
            p = self.records[-1]
            if p.weight_sha != t.weight_sha:
                raise ValueError("on-policy buffer weights changed")
            if p.terminal or p.truncated:
                if t.episode != p.episode + 1: raise ValueError("reset episode receipt missing")
            else:
                if (p.episode != t.episode or abs(p.next_time - t.time) > 1e-9
                        or not all(torch.equal(a, b) for a, b in zip(p.next_physical, t.physical))
                        or not torch.equal(p.next_shares, t.shares)
                        or not torch.equal(p.next_available, t.available)
                        or not torch.equal(p.next_values, t.values)):
                    raise ValueError("next observation/value not the next actual decision")
        self.records.append(deepcopy(t))


def update_rollout(model: NativeDimensionNetwork, buffer: OnPolicyRollout,
                   actor: torch.optim.Optimizer, critic: torch.optim.Optimizer,
                   settings: Mapping[str, Any], *, generator: torch.Generator) -> dict[str, Any]:
    if len(buffer.records) != settings["update_interval"] or settings["update_interval"] != 1024:
        raise ValueError("native1024 full rollout required; no silent partial flush")
    source_sha = model_hash(model)
    if any(r.weight_sha != source_sha for r in buffer.records):
        raise ValueError("model bytes no longer match on-policy rollout")
    records = buffer.records
    signals, values, nxt = (torch.stack([getattr(r, name) for r in records])
                            for name in ("signals", "values", "next_values"))
    terminal = torch.tensor([r.terminal for r in records])
    reset = torch.tensor([r.terminal or r.truncated for r in records])
    advantage, targets = segmented_gae(signals, values, nxt, terminal, reset,
                                       gamma=settings["gamma"], gae_lambda=settings["gae_lambda"])
    normalized = (advantage - advantage.mean(0)) / (advantage.std(0) + 1e-8)
    physical = [torch.cat([r.physical[i] for r in records]) for i in range(16)]
    shares = torch.cat([r.shares for r in records]); available = torch.cat([r.available for r in records])
    actions = torch.stack([r.actions for r in records]); old_logp = torch.stack([r.old_logp for r in records])
    target_sha = hashlib.sha256(targets.cpu().numpy().tobytes()).hexdigest()
    receipts = []
    for epoch in range(settings["ppo_epochs"]):
        order = torch.randperm(1024, generator=generator)
        for start in range(0, 1024, settings["batch_size"]):
            j = order[start:start + settings["batch_size"]]
            x = [p[j] for p in physical]
            def policy() -> tuple[Tensor, Tensor]:
                logits = model(x, shares[j], available[j])[0]
                return clipped_surrogates(logits, actions[j], old_logp[j], normalized[j],
                                           clip_range=settings["clip_range"]), logits
            def value() -> Tensor:
                prediction = model(x, shares[j], available[j])[1]
                return settings["value_coef"] * (prediction - targets[j]).square().mean()
            result = guarded_transaction(model, actor, critic, policy, value,
                max_kl=settings["max_kl"], max_entropy_drop=settings["max_entropy_drop"],
                tolerance=settings["numeric_tolerance"], grad_clip=settings["grad_clip"],
                direction_tolerance=settings["common_direction_tolerance"])
            receipts.append({"epoch": epoch, "rows": j.tolist(), **result})
    committed = sum(r["committed"] for r in receipts)
    result = {"attempts": len(receipts), "committed": committed, "not_committed": len(receipts) - committed,
              "receipts": receipts, "targets": targets.tolist(), "advantages": advantage.tolist(),
              "target_sha": target_sha, "terminal": terminal.tolist(), "reset_after": reset.tolist(),
              "source_weight_sha": records[0].weight_sha, "final_weight_sha": model_hash(model),
              "rows": len(records), "scope": "UPDATE_ARITHMETIC_NOT_CONTROL_EFFECTIVENESS"}
    buffer.records.clear()
    return result


class OnPolicyNativeAdapter:
    """External all16 interface; caller supplies the independently registered world."""

    def __init__(self, world: Any, agents: Sequence[Any], model: NativeDimensionNetwork,
                 settings: Mapping[str, Any], style_types: Mapping[str, int], *,
                 label_generator: torch.Generator | None = None,
                 update_generator: torch.Generator) -> None:
        if (len(agents) != 16 or len(world.intersections) != 16
                or tuple(a.ob_length for a in agents) != model.dimensions
                or any(len(i.phases) != 4 for i in world.intersections)
                or any(p.device.type != "cpu" for p in model.parameters())):
            raise ValueError("registered all16 native CPU dimensions/actions required")
        self.world, self.agents, self.model = world, agents, model
        self.settings, self.style_types = deepcopy(settings), dict(style_types)
        self.label_generator, self.update_generator = label_generator, update_generator
        self.actor = torch.optim.Adam(model.actor_parameters(), lr=settings["learning_rate"])
        self.critic = torch.optim.Adam(model.critic_parameters(), lr=settings["learning_rate"])
        self.buffer = OnPolicyRollout()
        self.pending: dict[str, Any] | None = None
        self.frame: dict[str, Any] | None = None
        self.training, self.episode = False, -1
        self.closed = True
        self.update_receipts: list[dict[str, Any]] = []

    def _capture(self) -> dict[str, Any]:
        return collect_native_frame(self.world, self.agents, self.style_types,
                                    permutation_generator=self.label_generator)

    def reset(self, *, training: bool, episode: int) -> None:
        if self.pending is not None or not self.closed:
            raise ValueError("explicit terminal/truncation receipt required before reset")
        if training and self.buffer.records and episode != self.buffer.records[-1].episode + 1:
            raise ValueError("training episode reset receipt missing")
        self.training, self.episode = training, episode
        self.frame, self.closed = self._capture(), False

    def act(self) -> np.ndarray:
        if self.frame is None or self.closed or self.pending is not None:
            raise ValueError("exactly one action per cached current observation required")
        frame = self.frame
        with torch.no_grad():
            logits, values = self.model(frame["physical"], frame["shares"], frame["available"])
            distribution = torch.distributions.Categorical(logits=logits[0])
            actions = distribution.sample() if self.training else logits[0].argmax(-1)
        self.pending = {"frame": deepcopy(frame), "actions": actions,
                        "values": values[0].clone(), "old_logp": distribution.log_prob(actions).detach(),
                        "weight_sha": model_hash(self.model)}
        return actions.numpy().copy()

    def observe(self, tick_rows: Sequence[Mapping[str, Any]], *, terminal: bool = False,
                truncated: bool = False) -> dict[str, Any]:
        if self.pending is None or self.closed or terminal and truncated or len(tick_rows) != 20:
            raise ValueError("action and distinct episode end semantics required")
        pending, frame = self.pending, self._capture()
        current = pending["frame"]
        if (model_hash(self.model) != pending["weight_sha"]
                or abs(frame["time"] - current["time"] - 10.) > 1e-9
                or abs(float(tick_rows[-1]["time"]) - frame["time"]) > 1e-9
                or abs(float(tick_rows[0]["time"]) - current["time"] - .5) > 1e-9):
            raise ValueError("weights/actual native interval clock changed")
        signals = native_interval_signals(tick_rows, [i.id for i in self.world.intersections])
        with torch.no_grad():
            next_values = self.model(frame["physical"], frame["shares"], frame["available"])[1][0]
        receipt: dict[str, Any] = {"signals": signals.tolist(), "training": self.training,
                                  "source_weight_sha": pending["weight_sha"], "update": None}
        if self.training:
            transition = Transition(current["physical"], current["shares"], current["available"],
                frame["physical"], frame["shares"], frame["available"], pending["actions"],
                pending["old_logp"], pending["values"], next_values, signals, terminal, truncated,
                self.episode, current["time"], frame["time"], pending["weight_sha"])
            self.buffer.append(transition)
            if len(self.buffer.records) == self.buffer.capacity:
                receipt["update"] = update_rollout(self.model, self.buffer, self.actor, self.critic,
                    self.settings, generator=self.update_generator)
                self.update_receipts.append(receipt["update"])
        elif model_hash(self.model) != pending["weight_sha"]:
            raise ValueError("evaluation weights changed")
        self.frame, self.pending, self.closed = frame, None, terminal or truncated
        return receipt
