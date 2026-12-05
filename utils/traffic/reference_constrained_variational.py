"""H31 discrete variational prototype; no traffic or physical safety guarantee."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp, xlogy
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class EStepResult:
    status: str
    target: np.ndarray | None
    predicted_costs: tuple[float, ...] | None
    kl: float | None
    reward_objective: float | None
    dual_gap: float | None
    message: str


def _array(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"nonfinite {name}")
    return result


def weighted_kl(q: np.ndarray, anchor: np.ndarray, weights: np.ndarray) -> float:
    if np.any((q > 0) & (anchor == 0)):
        return float("inf")
    safe_anchor = np.where(anchor > 0, anchor, 1.0)
    return float(weights @ np.sum(xlogy(q, q) - q * np.log(safe_anchor), axis=1))


def solve_distribution(
    anchor: Any, reward_values: Any, cost_values: Any, cost_bounds: Any,
    *, estimates_validated: bool, weights: Any = None, kl_budget: float = 0.02,
    max_iterations: int = 400, eta_floor: float = 1e-8,
    feasibility_tolerance: float = 1e-7, gap_tolerance: float = 1e-6,
) -> EStepResult:
    """Solve a sampled two-cost problem; ABSTAIN is not a feasible control policy."""
    p, reward = _array(anchor, "anchor"), _array(reward_values, "reward")
    costs, bounds = _array(cost_values, "costs"), _array(cost_bounds, "bounds")
    if p.ndim != 2 or p.shape[1] != 4 or reward.shape != p.shape:
        raise ValueError("four native actions with reward/anchor shapes [N,4] required")
    n = len(p)
    if not n or costs.shape != (n, 2, 4) or bounds.shape != (2,):
        raise ValueError("two costs with shape [N,2,4] and bounds [2] required")
    if np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-12, rtol=0):
        raise ValueError("anchor must be a normalized distribution")
    if np.any(costs < 0) or np.any(bounds < 0):
        raise ValueError("queue/delay costs and bounds must be nonnegative")
    w = np.full(n, 1 / n) if weights is None else _array(weights, "weights")
    if w.shape != (n,) or np.any(w < 0) or not np.isclose(w.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("state weights must sum to one")
    if (not np.isfinite(kl_budget) or kl_budget < 0 or max_iterations < 1 or
            not np.isfinite(eta_floor) or eta_floor <= 0 or
            not np.isfinite(feasibility_tolerance) or feasibility_tolerance <= 0 or
            not np.isfinite(gap_tolerance) or gap_tolerance <= 0):
        raise ValueError("invalid numerical budget")
    if not estimates_validated:
        return EStepResult("ABSTAIN", None, None, None, None, None,
                           "cost-estimate support not validated; no actor target")

    mean_cost = lambda q: np.einsum("n,nka,na->k", w, costs, q)
    anchor_cost = mean_cost(p)
    if kl_budget == 0:
        if np.all(anchor_cost <= bounds + feasibility_tolerance):
            return EStepResult("ANCHOR_ONLY", p.copy(), tuple(anchor_cost), 0.0,
                               float(np.sum(w[:, None] * p * reward)), 0.0,
                               "zero KL budget; estimated feasibility only")
        return EStepResult("ABSTAIN", None, None, None, None, None,
                           "zero KL and infeasible anchor")

    # LP detects impossible cost constraints before attempting the KL dual.
    a_cost = (w[:, None, None] * costs).transpose(1, 0, 2).reshape(2, -1)
    equality = np.zeros((n, n * 4))
    for row in range(n):
        equality[row, row * 4:(row + 1) * 4] = 1
    lp = linprog(np.zeros(n * 4), A_ub=a_cost, b_ub=bounds,
                 A_eq=equality, b_eq=np.ones(n),
                 bounds=[(0, 1 if v > 0 else 0) for v in p.ravel()], method="highs")
    if not lp.success:
        return EStepResult("ABSTAIN", None, None, None, None, None,
                           "cost/support constraints infeasible or LP failed")
    logp = np.full_like(p, -np.inf)
    np.log(p, out=logp, where=p > 0)

    def dual(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta, multipliers = theta[0], theta[1:]
        adjusted = reward - np.einsum("k,nka->na", multipliers, costs)
        shift = np.max(adjusted, axis=1)
        logits = logp + (adjusted - shift[:, None]) / eta
        normalizer = logsumexp(logits, axis=1)
        q = np.exp(logits - normalizer[:, None])
        value = eta * (kl_budget + w @ normalizer) + multipliers @ bounds + w @ shift
        gradient = np.r_[kl_budget - weighted_kl(q, p, w), bounds - mean_cost(q)]
        return float(value), gradient

    solution = minimize(dual, np.array([1.0, 0.1, 0.1]), jac=True,
                        method="L-BFGS-B", bounds=[(eta_floor, None), (0, None), (0, None)],
                        options={"maxiter": max_iterations, "ftol": 1e-14, "gtol": 1e-10,
                                 "maxls": 40})
    if not solution.success or not np.isfinite(solution.x).all():
        return EStepResult("ABSTAIN", None, None, None, None, None,
                           "dual did not converge; no relaxed substitute")
    eta, multipliers = solution.x[0], solution.x[1:]
    adjusted = reward - np.einsum("k,nka->na", multipliers, costs)
    logits = logp + (adjusted - adjusted.max(axis=1)[:, None]) / eta
    q = np.exp(logits - logsumexp(logits, axis=1)[:, None])
    cost, kl = mean_cost(q), weighted_kl(q, p, w)
    objective = float(np.sum(w[:, None] * q * reward))
    gap = dual(solution.x)[0] - objective
    valid = (np.isfinite(q).all() and np.allclose(q.sum(1), 1, atol=1e-10, rtol=0)
             and np.all(cost <= bounds + feasibility_tolerance)
             and kl <= kl_budget + feasibility_tolerance
             and gap >= -gap_tolerance * max(1, abs(objective))
             and gap <= gap_tolerance * max(1, abs(objective)))
    if not valid:
        return EStepResult("ABSTAIN", None, tuple(cost), kl, objective, gap,
                           "independent primal/KL/duality checks failed")
    return EStepResult("ESTIMATED_FEASIBLE", q, tuple(cost), kl, objective, gap,
                       "sampled critic constraints only; not physical safety")


class PhaseVariationalModel(nn.Module):
    """Separate shared phase actor/critic; zero style heads give equal initial arms."""

    def __init__(self, *, behavior_enabled: bool, common_dim: int = 10,
                 style_dim: int = 3, hidden_dim: int = 16) -> None:
        super().__init__()
        if (common_dim, style_dim, hidden_dim) != (10, 3, 16):
            raise ValueError("H31A architecture is frozen at10/3/16")
        self.behavior_enabled = behavior_enabled
        self.actor_common = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 1))
        self.critic_common = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 3))
        self.actor_style = nn.Linear(3, 1, bias=False)
        self.critic_style = nn.Linear(3, 3, bias=False)
        nn.init.zeros_(self.actor_style.weight)
        nn.init.zeros_(self.critic_style.weight)

    def forward(self, common: Tensor, style: Tensor | None = None,
                label_available: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if common.ndim != 3 or common.shape[1:] != (4, 10) or not torch.isfinite(common).all():
            raise ValueError("finite common [N,4,10] required")
        block = torch.zeros((*common.shape[:2], 3), dtype=common.dtype, device=common.device)
        if self.behavior_enabled and style is not None:
            if style.shape != block.shape:
                raise ValueError("style block must be [N,4,3]")
            if label_available is None or label_available.shape != common.shape[:2]:
                raise ValueError("explicit per-phase label-availability mask required")
            available = label_available.bool() & torch.isfinite(style).all(dim=-1)
            block = torch.where(available.unsqueeze(-1), style, block)
        logits = (self.actor_common(common) + self.actor_style(block)).squeeze(-1)
        raw = self.critic_common(common) + self.critic_style(block)
        returns = torch.cat((raw[..., :1], F.softplus(raw[..., 1:])), dim=-1)
        return logits, returns

    def actor_parameters(self) -> list[nn.Parameter]:
        return list(self.actor_common.parameters()) + list(self.actor_style.parameters())


def guarded_actor_step(
    model: PhaseVariationalModel, optimizer: torch.optim.Optimizer,
    common: Tensor, style: Tensor | None, available: Tensor | None, target: Tensor,
    weights: Tensor, cost_bounds: Tensor, *, kl_budget: float = 0.005,
) -> dict[str, Any]:
    """One synthetic/live M-step primitive; rollback BOTH weights and optimizer."""
    permitted = {id(p) for p in model.actor_parameters()}
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if not owned or not owned <= permitted:
        raise ValueError("critic parameters must not be owned by actor optimizer")
    logits, returns = model(common, style, available)
    if (target.shape != logits.shape or weights.shape != (len(common),) or
            cost_bounds.shape != (2,) or not torch.isfinite(target).all() or
            not torch.isfinite(weights).all() or not torch.isfinite(cost_bounds).all() or
            torch.any(target < 0) or torch.any(weights < 0) or torch.any(cost_bounds < 0) or
            not torch.allclose(target.sum(1), torch.ones_like(weights), atol=1e-6, rtol=0) or
            not torch.isclose(weights.sum(), torch.ones((), device=weights.device), atol=1e-6, rtol=0) or
            not np.isfinite(kl_budget) or kl_budget <= 0):
        raise ValueError("invalid actor target/weights/cost/step budget")
    old_logp, predicted_costs = F.log_softmax(logits.detach(), dim=-1), returns[..., 1:].detach()
    model_before, optimizer_before = deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())
    loss = -(weights * (target.detach() * F.log_softmax(logits, dim=-1)).sum(1)).sum()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    finite = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.actor_parameters())
    if finite:
        optimizer.step()
    with torch.no_grad():
        new_logits, _ = model(common, style, available)
        new_logp = F.log_softmax(new_logits, dim=-1)
        probabilities = new_logp.exp()
        kl = (weights * (probabilities * (new_logp - old_logp)).sum(1)).sum()
        costs = torch.einsum("n,na,nak->k", weights, probabilities, predicted_costs)
        accepted = bool(finite and torch.isfinite(kl) and torch.isfinite(costs).all()
                        and kl <= kl_budget and torch.all(costs <= cost_bounds + 1e-7))
    if not accepted:
        model.load_state_dict(model_before)
        optimizer.load_state_dict(optimizer_before)
        optimizer.zero_grad(set_to_none=True)
    return {"accepted": accepted, "loss": float(loss.detach()),
            "proposed_kl": float(kl), "proposed_costs": costs.cpu().tolist(),
            "physical_safety_certified": False}
