"""Versioned dtype-only guarded-step recovery; frozen v1 remains unchanged."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from utils.traffic.h31_signed_returns import SignedPhaseVariationalModel


def guarded_signed_actor_step_recovery1(
    model: SignedPhaseVariationalModel, optimizer: torch.optim.Optimizer,
    common: Tensor, style: Tensor | None, available: Tensor | None,
    target: Tensor, weights: Tensor, cost_bounds: Tensor,
    *, estimates_validated: bool, kl_budget: float = .005,
) -> dict[str, Any]:
    """Original checks/step/rollback, with one scalar matching weights' dtype."""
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
            or not torch.isclose(weights.sum(), torch.ones((), device=weights.device, dtype=weights.dtype), atol=1e-6, rtol=0)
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
