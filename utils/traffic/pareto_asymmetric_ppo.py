"""H32 source-only policy optimizer; no traffic adapter or physical safety claim."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LocalParetoModel(nn.Module):
    """Native-sized behavior-blind actor and informed on-policy VALUE critic."""

    def __init__(self, physical_dim: int, *, hidden: int = 128,
                 behavior_enabled: bool = False) -> None:
        super().__init__()
        if physical_dim <= 0 or hidden <= 0:
            raise ValueError("positive physical and hidden dimensions required")
        self.physical_dim = physical_dim
        self.behavior_enabled = behavior_enabled
        self.actor = nn.Sequential(nn.Linear(physical_dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 4))
        self.critic = nn.Sequential(nn.Linear(physical_dim, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        self.style_value = nn.Linear(12, 3, bias=False)
        nn.init.zeros_(self.style_value.weight)

    def actor_parameters(self) -> Iterable[nn.Parameter]:
        return self.actor.parameters()

    def critic_parameters(self) -> Iterable[nn.Parameter]:
        return (*self.critic.parameters(), *self.style_value.parameters())

    def forward(self, physical: Tensor, shares: Tensor | None = None,
                available: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if (physical.ndim != 2 or physical.shape[1] != self.physical_dim
                or not len(physical) or not torch.isfinite(physical).all()):
            raise ValueError("finite nonempty physical [N,physical_dim] required")
        block = physical.new_zeros((len(physical), 4, 3))
        if self.behavior_enabled and shares is not None:
            if (shares.shape != block.shape or available is None
                    or available.shape != block.shape[:2] or available.dtype != torch.bool):
                raise ValueError("phase shares [N,4,3] and boolean availability [N,4] required")
            valid = shares[available]
            if (not torch.isfinite(valid).all() or torch.any(valid < 0)
                    or torch.any(valid > 1)
                    or not torch.allclose(valid.sum(-1), torch.ones_like(valid[:, 0]),
                                          atol=1e-6, rtol=0)):
                raise ValueError("available style shares must be finite probabilities")
            block = torch.where(available[..., None], shares - 1 / 3, block)
        logits = self.actor(physical)
        raw = self.critic(physical) + self.style_value(block.flatten(1))
        values = torch.stack((raw[:, 0], F.softplus(raw[:, 1]), raw[:, 2]), -1)
        return logits, values


class NetworkParetoModel(nn.Module):
    """Sixteen independent local actors, not a shared actor or graph."""

    def __init__(self, physical_dim: int, *, hidden: int = 128,
                 behavior_enabled: bool = False) -> None:
        super().__init__()
        self.nodes = nn.ModuleList(LocalParetoModel(physical_dim, hidden=hidden,
                                                   behavior_enabled=behavior_enabled)
                                   for _ in range(16))

    def actor_parameters(self) -> Iterable[nn.Parameter]:
        return (p for node in self.nodes for p in node.actor_parameters())

    def critic_parameters(self) -> Iterable[nn.Parameter]:
        return (p for node in self.nodes for p in node.critic_parameters())

    def forward(self, physical: Tensor, shares: Tensor | None = None,
                available: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if physical.ndim != 3 or physical.shape[1] != 16:
            raise ValueError("all16 physical observations [N,16,D] required")
        if shares is not None and shares.shape != (*physical.shape[:2], 4, 3):
            raise ValueError("all16 phase style shape required")
        if available is not None and available.shape != (*physical.shape[:2], 4):
            raise ValueError("all16 availability shape required")
        pairs = [node(physical[:, i], None if shares is None else shares[:, i],
                      None if available is None else available[:, i])
                 for i, node in enumerate(self.nodes)]
        return torch.stack([p[0] for p in pairs], 1), torch.stack([p[1] for p in pairs], 1)


def vector_gae(signals: Tensor, values: Tensor, next_values: Tensor, terminal: Tensor,
               *, gamma: float = .99, gae_lambda: float = .95) -> tuple[Tensor, Tensor]:
    """Channels are unchanged native reward, global queue, SIGNED global delay."""
    if (signals.ndim < 2 or signals.shape[-1] != 3 or not len(signals)
            or values.shape != signals.shape or next_values.shape != signals.shape
            or terminal.shape != signals.shape[:-1] or terminal.dtype != torch.bool
            or not 0 <= gamma < 1 or not 0 <= gae_lambda <= 1
            or not all(torch.isfinite(x).all() for x in (signals, values, next_values))
            or any(torch.any(x[..., 1] < 0) for x in (signals, values, next_values))):
        raise ValueError("finite native channels, nonnegative queue, explicit boolean terminal required")
    with torch.no_grad():
        alive = (~terminal).to(signals.dtype)[..., None]
        delta = signals + gamma * alive * next_values - values
        advantage = torch.zeros_like(delta)
        carry = torch.zeros_like(delta[0])
        for t in range(len(signals) - 1, -1, -1):
            carry = delta[t] + gamma * gae_lambda * alive[t] * carry
            advantage[t] = carry
        return advantage, (advantage + values).detach()


def clipped_surrogates(logits: Tensor, actions: Tensor, old_logp: Tensor,
                       advantages: Tensor, *, clip_range: float = .2) -> Tensor:
    """Minimize native reward loss and TWO conservative clipped cost losses."""
    shape = logits.shape[:-1]
    if (logits.shape[-1] != 4 or not logits.numel() or actions.shape != shape
            or actions.dtype != torch.long or old_logp.shape != shape
            or advantages.shape != (*shape, 3) or not 0 < clip_range < 1
            or torch.any(actions < 0) or torch.any(actions >= 4)
            or not all(torch.isfinite(x).all() for x in (logits, old_logp, advantages))):
        raise ValueError("finite four-action logits, taken actions and three frozen advantages required")
    logp = logits.log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    ratio = (logp - old_logp.detach()).exp()[..., None]
    raw = ratio * advantages.detach()
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range) * advantages.detach()
    losses = torch.stack((-torch.minimum(raw[..., 0], clipped[..., 0]).mean(),
                          torch.maximum(raw[..., 1], clipped[..., 1]).mean(),
                          torch.maximum(raw[..., 2], clipped[..., 2]).mean()))
    if not torch.isfinite(losses).all():
        raise ValueError("nonfinite policy ratio or surrogate")
    return losses


@dataclass(frozen=True)
class Direction:
    status: str
    weight: float | None
    vector: Tensor
    dots: tuple[float, float]


def common_descent(queue_gradient: Tensor, delay_gradient: Tensor,
                   *, tolerance: float = 1e-10) -> Direction:
    """Exact two-vector unit-gradient MGDA, not a simulator improvement oracle."""
    if (queue_gradient.ndim != 1 or queue_gradient.shape != delay_gradient.shape
            or not queue_gradient.numel() or not np.isfinite(tolerance) or tolerance <= 0
            or not all(torch.isfinite(g).all() for g in (queue_gradient, delay_gradient))):
        raise ValueError("two finite matching flat gradients and positive tolerance required")
    a, b = queue_gradient.double(), delay_gradient.double()
    na, nb = a.norm(), b.norm()
    zero = torch.zeros_like(queue_gradient)
    if min(na.item(), nb.item()) <= 1e-12:
        return Direction("ABSTAIN_ZERO_COST_GRADIENT", None, zero, (0., 0.))
    a, b = a / na, b / nb
    denominator = (a - b).square().sum().item()
    weight = .5 if denominator <= 1e-24 else float(np.clip(
        ((b @ b) - (a @ b)).item() / denominator, 0., 1.))
    direction = weight * a + (1 - weight) * b
    dots = ((a @ direction).item(), (b @ direction).item())
    if min(dots) <= tolerance:
        return Direction("ABSTAIN_NO_STRICT_COMMON_DESCENT", weight, zero, dots)
    return Direction("DIRECTION_ONLY", weight, direction.to(queue_gradient), dots)


def permute_current_labels(labels: Tensor, available: Tensor,
                           *, generator: torch.Generator) -> Tensor:
    """Only CURRENT available per-vehicle labels; retain missing positions/multiset."""
    if (labels.ndim != 1 or available.shape != labels.shape or available.dtype != torch.bool
            or labels.dtype != torch.long
            or torch.any((labels[available] < 0) | (labels[available] > 2))):
        raise ValueError("current integer vehicle labels0..2 and boolean availability required")
    result = labels.clone()
    observed = labels[available]
    order = torch.randperm(len(observed), generator=generator, device=labels.device)
    result[available] = observed[order]
    return result


def guarded_transaction(
    model: LocalParetoModel | NetworkParetoModel,
    actor_optimizer: torch.optim.Optimizer, critic_optimizer: torch.optim.Optimizer,
    policy_closure: Callable[[], tuple[Tensor, Tensor]], value_closure: Callable[[], Tensor],
    *, max_kl: float = .02, max_entropy_drop: float = .01, tolerance: float = 1e-7,
    direction_tolerance: float = 1e-10, grad_clip: float = .5,
) -> dict[str, object]:
    """One real step; sampled-cost guard and COMPLETE model/optimizer rollback."""
    bounds = (max_kl, max_entropy_drop, tolerance, direction_tolerance, grad_clip)
    if not all(np.isfinite(x) and x > 0 for x in bounds):
        raise ValueError("finite positive guard bounds required")
    actor_params, critic_params = list(model.actor_parameters()), list(model.critic_parameters())
    for optimizer, allowed in ((actor_optimizer, actor_params), (critic_optimizer, critic_params)):
        owned = [p for group in optimizer.param_groups for p in group["params"]]
        if (len(owned) != len(allowed) or {id(p) for p in owned} != {id(p) for p in allowed}):
            raise ValueError("optimizer must own exactly its disjoint actor or critic parameters")
    snapshot = deepcopy(model.state_dict())
    actor_state, critic_state = deepcopy(actor_optimizer.state_dict()), deepcopy(critic_optimizer.state_dict())
    old_losses, old_logits = policy_closure()
    if old_losses.shape != (3,) or not torch.isfinite(old_losses).all():
        raise ValueError("three finite scalar losses required")
    gradients = [torch.cat([g.reshape(-1) for g in torch.autograd.grad(
        old_losses[j], actor_params, retain_graph=True)]) for j in (1, 2)]
    direction = common_descent(*gradients, tolerance=direction_tolerance)
    if direction.status != "DIRECTION_ONLY":
        return {"status": direction.status, "weight": direction.weight, "committed": False}
    before = torch.cat([p.detach().reshape(-1) for p in actor_params]).clone()
    old_losses = old_losses.detach().clone()
    old_logpolicy = old_logits.detach().log_softmax(-1).clone()
    old_entropy = -(old_logpolicy.exp() * old_logpolicy).sum(-1).mean()
    receipt: dict[str, object] = {
        "status": "REJECTED", "committed": False, "weight": direction.weight,
        "old_losses": old_losses.tolist(), "direction_dots": direction.dots}
    try:
        critic_optimizer.zero_grad(set_to_none=True)
        value_loss = value_closure()
        if value_loss.ndim != 0 or not torch.isfinite(value_loss):
            raise ValueError("finite scalar value loss required")
        value_loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in critic_params):
            raise ValueError("nonfinite critic gradient")
        nn.utils.clip_grad_norm_(critic_params, grad_clip)
        critic_optimizer.step()
        actor_optimizer.zero_grad(set_to_none=True)
        offset = 0
        for p in actor_params:
            p.grad = direction.vector[offset:offset + p.numel()].view_as(p).clone()
            offset += p.numel()
        nn.utils.clip_grad_norm_(actor_params, grad_clip)
        actor_optimizer.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("nonfinite tentative model")
        with torch.no_grad():
            new_losses, new_logits = policy_closure()
            if new_losses.shape != (3,) or not torch.isfinite(new_losses).all():
                raise ValueError("nonfinite tentative loss")
            new_logpolicy = new_logits.log_softmax(-1)
            kl = (old_logpolicy.exp() * (old_logpolicy - new_logpolicy)).sum(-1).mean()
            entropy = -(new_logpolicy.exp() * new_logpolicy).sum(-1).mean()
            displacement = torch.cat([p.detach().reshape(-1) for p in actor_params]) - before
            actual_dots = [float(g.double() @ displacement.double()) for g in gradients]
            checks = {
                "actual_queue_descent": actual_dots[0] < 0,
                "actual_delay_descent": actual_dots[1] < 0,
                "sampled_queue_nonincrease": bool(new_losses[1] <= old_losses[1] + tolerance),
                "sampled_delay_nonincrease": bool(new_losses[2] <= old_losses[2] + tolerance),
                "native_reward_surrogate_nonincrease": bool(new_losses[0] <= old_losses[0] + tolerance),
                "kl_bound": bool(torch.isfinite(kl) and -tolerance <= kl <= max_kl),
                "entropy_bound": bool(torch.isfinite(entropy) and old_entropy - entropy <= max_entropy_drop),
            }
            receipt.update(new_losses=new_losses.tolist(), actual_dots=actual_dots,
                           kl=float(kl), entropy_drop=float(old_entropy - entropy),
                           value_loss=float(value_loss.detach()), checks=checks)
            if all(checks.values()):
                receipt.update(status="COMMITTED_SAMPLED_GUARD_ONLY", committed=True)
                return receipt
    except Exception as exc:
        receipt["exception"] = f"{type(exc).__name__}: {exc}"
    model.load_state_dict(snapshot)
    actor_optimizer.load_state_dict(actor_state)
    critic_optimizer.load_state_dict(critic_state)
    actor_optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)
    return receipt
