"""External observation of frozen H32 updates, without changing their decisions."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
from typing import Any, Callable, Iterator

import numpy as np
import torch
from torch import Tensor

from utils.traffic.h32_native_ppo_boundary import BoundaryAwareNativePPO
from utils.traffic.h32_on_policy_interface import model_hash


def state_digest(value: Any) -> str:
    """Canonical model/optimizer digest, including tensor dtype and shape."""
    h = hashlib.sha256()
    def visit(x: Any) -> None:
        if torch.is_tensor(x):
            h.update(str((x.dtype, tuple(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=lambda y: (type(y).__name__, repr(y))):
                h.update(repr(k).encode()); visit(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(type(x).__name__.encode())
            for v in x: visit(v)
        else:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def explicit_targets(signals: np.ndarray, values: np.ndarray, nxt: np.ndarray,
                     terminal: list[bool], reset: list[bool]) -> tuple[np.ndarray, np.ndarray]:
    """Independent reverse recurrence; signed delay remains signed."""
    if signals.shape != values.shape or signals.shape != nxt.shape or len(signals) != len(reset):
        raise ValueError("target dimensions differ")
    advantages = np.zeros_like(signals, dtype=np.float64)
    future = np.zeros_like(signals[0], dtype=np.float64)
    for t in range(len(signals) - 1, -1, -1):
        if reset[t]: future.fill(0)
        delta = signals[t] + .99 * (not terminal[t]) * nxt[t] - values[t]
        future = delta + .99 * .95 * (not terminal[t]) * future
        advantages[t] = future
    return advantages, advantages + values


class RecordedNativePPO(BoundaryAwareNativePPO):
    """Native optimization unchanged; record actual target tensors and step hooks."""

    def __init__(self, world: Any, rank: int) -> None:
        super().__init__(world, rank)
        self.actual_targets: dict[str, Any] | None = None
        self.step_counts = [0, 0]
        self.hooks = [o.register_step_post_hook(self._count(i))
                      for i, o in enumerate((self.actor_opt, self.critic_opt))]

    def _count(self, index: int) -> Callable[..., None]:
        def hook(*_: Any) -> None: self.step_counts[index] += 1
        return hook

    def _compute_gae(self, rewards: Tensor, dones: Tensor, values: Tensor,
                     next_values: Tensor) -> tuple[Tensor, Tensor]:
        advantage, targets = super()._compute_gae(rewards, dones, values, next_values)
        self.actual_targets = {"rewards": rewards.detach().cpu().tolist(),
            "terminal": dones.bool().cpu().tolist(), "reset_after": self.reset_after.copy(),
            "values": values.detach().cpu().tolist(), "next_values": next_values.detach().cpu().tolist(),
            "advantages_normalized": advantage.cpu().tolist(), "targets": targets.cpu().tolist()}
        return advantage, targets


class TransactionObserver:
    """Rebuild tentative arithmetic inside a post-step observer, then verify rollback."""

    def __init__(self, writer: Callable[[dict[str, Any]], None]) -> None:
        self.writer = writer
        self.transactions = 0
        self.attempted_actor_steps = self.attempted_critic_steps = 0
        self.forward_calls = self.cost_gradient_calls = self.critic_backward_calls = 0

    def wrap(self, original: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        def recorded(model: Any, actor: Any, critic: Any, policy: Any, value: Any,
                     **settings: Any) -> dict[str, Any]:
            index = self.transactions; self.transactions += 1
            before = deepcopy(model.state_dict())
            oa, oc = deepcopy(actor.state_dict()), deepcopy(critic.state_dict())
            pa = list(model.actor_parameters())
            weights = torch.cat([p.detach().reshape(-1) for p in pa]).double()
            self.forward_calls += 1
            losses, logits = policy()
            raw = [torch.cat([g.reshape(-1) for g in torch.autograd.grad(
                losses[j], pa, retain_graph=True)]).double() for j in (1, 2)]
            self.cost_gradient_calls += 2
            old_losses = losses.detach().double(); logold = logits.detach().double().log_softmax(-1)
            old_entropy = -(logold.exp() * logold).sum(-1).mean()
            steps = [0, 0]; tentative: dict[str, Any] = {}
            def critic_step(*_: Any) -> None:
                steps[1] += 1; self.attempted_critic_steps += 1
            def actor_step(*_: Any) -> None:
                steps[0] += 1; self.attempted_actor_steps += 1
                self.forward_calls += 1
                with torch.no_grad():
                    new, nl = policy(); lp = nl.double().log_softmax(-1)
                    displacement = torch.cat([p.detach().reshape(-1) for p in pa]).double() - weights
                    tentative.update(old_losses=old_losses.tolist(), new_losses=new.double().tolist(),
                        actual_dots=[float(g @ displacement) for g in raw],
                        kl=float((logold.exp() * (logold - lp)).sum(-1).mean()),
                        entropy_drop=float(old_entropy + (lp.exp() * lp).sum(-1).mean()))
            hooks = [critic.register_step_post_hook(critic_step), actor.register_step_post_hook(actor_step)]
            def counted_policy() -> tuple[Tensor, Tensor]:
                self.forward_calls += 1; return policy()
            def counted_value() -> Tensor:
                self.forward_calls += 1; self.critic_backward_calls += 1; return value()
            try:
                result = original(model, actor, critic, counted_policy, counted_value, **settings)
                self.cost_gradient_calls += 2
            finally:
                for h in hooks: h.remove()
            record = {"index": index, "result": result, "independent_tentative": tentative,
                "attempted_steps": steps, "before_model_sha": state_digest(before),
                "after_model_sha": state_digest(model.state_dict()),
                "before_optimizer_sha": [state_digest(oa), state_digest(oc)],
                "after_optimizer_sha": [state_digest(actor.state_dict()), state_digest(critic.state_dict())],
                "before_optimizer_entries": [len(oa["state"]), len(oc["state"])],
                "after_optimizer_entries": [len(actor.state), len(critic.state)]}
            if not result["committed"]:
                if (record["before_model_sha"] != record["after_model_sha"] or
                        record["before_optimizer_sha"] != record["after_optimizer_sha"]):
                    raise RuntimeError("independent complete transaction rollback failed")
            elif steps != [1, 1] or record["before_model_sha"] == record["after_model_sha"]:
                raise RuntimeError("committed transaction has no genuine optimizer change")
            self.writer(record)
            return result
        return recorded


@contextmanager
def record_candidate_updates(writer: Callable[[dict[str, Any]], None],
                             rollout_writer: Callable[[list[Any]], None]) -> Iterator[TransactionObserver]:
    """Process-local trace delegation only; original frozen source stays immutable."""
    from utils.traffic import h32_on_policy_interface as interface
    observer = TransactionObserver(writer)
    transaction, update = interface.guarded_transaction, interface.update_rollout
    def recorded_update(model: Any, buffer: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        rollout_writer(buffer.records)
        return update(model, buffer, *args, **kwargs)
    interface.guarded_transaction = observer.wrap(transaction)
    interface.update_rollout = recorded_update
    try:
        yield observer
    finally:
        interface.guarded_transaction, interface.update_rollout = transaction, update


def training_budget(cfg: dict[str, Any]) -> dict[str, int]:
    if (cfg["seed"] != 32102 or cfg["training_episodes"] != 6 or cfg["training_seconds"] != 1800
            or cfg["evaluation_seconds"] != 300 or cfg["step_seconds"] != .5 or cfg["action_ticks"] != 20
            or cfg["arms"] != ["native_ppo", "pa", "bh", "permutation"] or cfg["max_parallel"] != 2
            or cfg["execution_device"] != "cpu" or cfg["torch_threads"] != 1
            or cfg["screen_authorized"] or cfg["formal_authorized"]):
        raise ValueError("H32B3 bounded budget/seed/arms changed")
    return {"training_decisions": 1080, "evaluation_decisions": 30, "ticks_per_arm": 22200,
            "full_rollouts": 1, "residual_rows": 56, "global_candidate_attempts": 64,
            "native_steps_per_node_per_optimizer": 64, "maximum_batch_ticks": 88800}


class PhaseClock:
    """A native transition watch: reset only on actual environment episode reset."""

    def __init__(self) -> None:
        self.previous: dict[str, dict[str, Any]] = {}
        self.yellow_ticks: dict[str, int] = {}

    def observe(self, states: dict[str, dict[str, Any]], originals: dict[str, list[str]]) -> None:
        for node, now in states.items():
            yellow = "y" in now["state"].lower()
            if yellow != (now["target"] is not None): raise RuntimeError("YELLOW_FLAG")
            if yellow: self.yellow_ticks[node] = self.yellow_ticks.get(node, 0) + 1
            elif self.yellow_ticks.get(node):
                if self.yellow_ticks.pop(node) * .5 < 3 - 1e-9: raise RuntimeError("SHORT_YELLOW")
            if not yellow and now["state"] != originals[node][now["green"]]: raise RuntimeError("PHASE_CHANGED")
            if node in self.previous:
                old = self.previous[node]
                expected = old["age"]+.5 if old["state"]==now["state"] else .5
                if abs(now["age"]-expected)>1e-9: raise RuntimeError("PHASE_CLOCK")
                if old["target"] is None and now["target"] is None and old["green"]!=now["green"]:
                    raise RuntimeError("GREEN_WITHOUT_YELLOW")
            self.previous[node] = deepcopy(now)
