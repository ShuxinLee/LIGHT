"""H31B2 native signed-delay returns; no live estimate or safety certification."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from utils.traffic.reference_constrained_variational import EStepResult, PhaseVariationalModel
from utils.traffic.reference_constrained_variational_recovery2 import solve_distribution_recovery2


class SignedPhaseVariationalModel(PhaseVariationalModel):
    """Same432 slots; queue positive, native reward and speed-loss delay signed."""

    def forward(self, common: Tensor, style: Tensor | None = None,
                label_available: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if common.ndim != 3 or common.shape[1:] != (4, 10) or not torch.isfinite(common).all():
            raise ValueError("finite common [N,4,10] required")
        block = torch.zeros((*common.shape[:2], 3), dtype=common.dtype, device=common.device)
        if self.behavior_enabled and style is not None:
            if style.shape != block.shape:
                raise ValueError("style block must be [N,4,3]")
            if label_available is None or label_available.shape != common.shape[:2]:
                raise ValueError("explicit per-phase availability required")
            available = label_available.bool() & torch.isfinite(style).all(dim=-1)
            block = torch.where(available.unsqueeze(-1), style, block)
        logits = (self.actor_common(common) + self.actor_style(block)).squeeze(-1)
        raw = self.critic_common(common) + self.critic_style(block)
        return logits, torch.stack((raw[..., 0], F.softplus(raw[..., 1]), raw[..., 2]), -1)


def expected_return_targets(interval_signals: Tensor, next_returns: Tensor,
                            next_policy: Tensor, terminal: Tensor, *, gamma: float = .99) -> Tensor:
    """Original reward, stopped queue and signed delay; no maximum-action backup."""
    n = len(interval_signals)
    if (not n or interval_signals.shape != (n, 3) or next_returns.shape != (n, 4, 3)
            or next_policy.shape != (n, 4) or terminal.shape != (n,)
            or terminal.dtype != torch.bool or not np.isfinite(gamma) or not 0 <= gamma < 1
            or not all(torch.isfinite(x).all() for x in (interval_signals, next_returns, next_policy))
            or torch.any(interval_signals[:, 1] < 0) or torch.any(next_returns[..., 1] < 0)
            or torch.any(next_policy < 0)
            or not torch.allclose(next_policy.sum(1), torch.ones_like(next_policy[:, 0]), atol=1e-7, rtol=0)):
        raise ValueError("finite native signals, valid policy and boolean terminal required")
    expected = (next_policy[..., None] * next_returns).sum(1)
    return (interval_signals + gamma * (~terminal).to(expected.dtype)[:, None] * expected).detach()


def solve_signed_distribution(
    anchor: Any, reward_values: Any, cost_values: Any, cost_bounds: Any,
    *, estimates_validated: bool, weights: Any = None, kl_budget: float = .02,
    max_iterations: int = 400, eta_floor: float = 1e-8,
    feasibility_tolerance: float = 1e-7, gap_tolerance: float = 1e-6,
) -> EStepResult:
    """Exact affine sampled-cost translation; all outputs are ORIGINAL native costs."""
    p, reward, costs, bounds = [np.asarray(x, dtype=np.float64) for x in
                               (anchor, reward_values, cost_values, cost_bounds)]
    if (p.ndim != 2 or p.shape[1] != 4 or not len(p) or reward.shape != p.shape
            or costs.shape != (len(p), 2, 4) or bounds.shape != (2,)
            or not all(np.isfinite(x).all() for x in (p, reward, costs, bounds))
            or np.any(costs[:, 0, :] < 0) or bounds[0] < 0):
        raise ValueError("four actions, positive queue and finite signed delay required")
    shift = np.maximum(0., np.maximum(-costs.min(axis=(0, 2)), -bounds))
    translated = costs + shift[None, :, None]
    translated_bounds = bounds + shift
    result = solve_distribution_recovery2(p, reward, translated, translated_bounds,
        estimates_validated=estimates_validated, weights=weights, kl_budget=kl_budget,
        max_iterations=max_iterations, eta_floor=eta_floor,
        feasibility_tolerance=feasibility_tolerance, gap_tolerance=gap_tolerance)
    if result.target is None:
        original = (None if result.predicted_costs is None else
                    tuple(np.asarray(result.predicted_costs) - shift))
        return EStepResult(result.status, None, original, result.kl, result.reward_objective,
                           result.dual_gap, "signed-cost exact translation; " + result.message)
    w = np.full(len(p), 1 / len(p)) if weights is None else np.asarray(weights, float)
    original = np.einsum("n,nka,na->k", w, costs, result.target)
    translated_rebuilt = np.einsum("n,nka,na->k", w, translated, result.target)
    valid = (np.all(original <= bounds + feasibility_tolerance)
             and np.allclose(original + shift, translated_rebuilt, atol=1e-10, rtol=1e-12))
    if not valid:
        return EStepResult("ABSTAIN", None, tuple(original), result.kl, result.reward_objective,
                           result.dual_gap, "original signed-cost certificate failed")
    return EStepResult(result.status, result.target, tuple(original), result.kl,
                       result.reward_objective, result.dual_gap,
                       "signed-cost exact translation; " + result.message)


def guarded_signed_actor_step(
    model: SignedPhaseVariationalModel, optimizer: torch.optim.Optimizer,
    common: Tensor, style: Tensor | None, available: Tensor | None,
    target: Tensor, weights: Tensor, cost_bounds: Tensor,
    *, estimates_validated: bool, kl_budget: float = .005,
) -> dict[str, Any]:
    """Sampled-cost M-step with complete rollback, not a physical safety shield."""
    permitted = {id(p) for p in model.actor_parameters()}
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if not owned or not owned <= permitted:
        raise ValueError("actor optimizer cannot own critic parameters")
    if not estimates_validated:
        return {"accepted": False, "status": "ABSTAIN_UNVALIDATED_ESTIMATES",
                "physical_safety_certified": False}
    logits, returns = model(common, style, available)
    if (target.shape != logits.shape or weights.shape != (len(common),) or cost_bounds.shape != (2,)
            or not all(torch.isfinite(x).all() for x in (target, weights, cost_bounds, returns))
            or torch.any(target < 0) or torch.any(weights < 0) or cost_bounds[0] < 0
            or not torch.allclose(target.sum(1), torch.ones_like(weights), atol=1e-6, rtol=0)
            or not torch.isclose(weights.sum(), torch.ones((), device=weights.device), atol=1e-6, rtol=0)
            or not np.isfinite(kl_budget) or kl_budget <= 0):
        raise ValueError("invalid signed actor target, costs or budgets")
    old_logp = F.log_softmax(logits.detach(), -1)
    costs_before = returns[..., 1:].detach()
    model_before, optimizer_before = deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())
    loss = -(weights * (target.detach() * F.log_softmax(logits, -1)).sum(1)).sum()
    try:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        finite = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.actor_parameters())
        if finite:
            optimizer.step()
        with torch.no_grad():
            new_logits, _ = model(common, style, available)
            new_logp = F.log_softmax(new_logits, -1)
            probabilities = new_logp.exp()
            kl = (weights * (probabilities * (new_logp - old_logp)).sum(1)).sum()
            costs = torch.einsum("n,na,nak->k", weights, probabilities, costs_before)
            accepted = bool(finite and torch.isfinite(kl) and torch.isfinite(costs).all()
                            and kl <= kl_budget and torch.all(costs <= cost_bounds + 1e-7))
    except BaseException:
        model.load_state_dict(model_before)
        optimizer.load_state_dict(optimizer_before)
        optimizer.zero_grad(set_to_none=True)
        raise
    if not accepted:
        model.load_state_dict(model_before)
        optimizer.load_state_dict(optimizer_before)
        optimizer.zero_grad(set_to_none=True)
    return {"accepted": accepted, "status": "ACCEPTED_SAMPLED_ONLY" if accepted else "ROLLED_BACK",
            "loss": float(loss.detach()), "proposed_kl": float(kl),
            "proposed_costs": costs.cpu().tolist(), "physical_safety_certified": False}
