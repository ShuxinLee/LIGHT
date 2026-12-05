"""Exact estimated-state tying before H31's certified boundary solve."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import xlogy

from utils.traffic.reference_constrained_variational import EStepResult
from utils.traffic.reference_constrained_variational_recovery1 import solve_distribution_recovery1


def solve_distribution_recovery2(
    anchor: Any, reward_values: Any, cost_values: Any, cost_bounds: Any,
    *, estimates_validated: bool, weights: Any = None, kl_budget: float = .02,
    max_iterations: int = 400, eta_floor: float = 1e-8,
    feasibility_tolerance: float = 1e-7, gap_tolerance: float = 1e-6,
) -> EStepResult:
    """Jensen-equivalent exact ties only; no tolerance changes or extra solver attempts."""
    args = dict(estimates_validated=estimates_validated, weights=weights, kl_budget=kl_budget,
                max_iterations=max_iterations, eta_floor=eta_floor,
                feasibility_tolerance=feasibility_tolerance, gap_tolerance=gap_tolerance)
    p, r, c = [np.asarray(v, float) for v in (anchor, reward_values, cost_values)]
    if p.ndim != 2 or p.shape[1] != 4 or not len(p) or r.shape != p.shape or c.shape != (len(p), 2, 4):
        return solve_distribution_recovery1(anchor, reward_values, cost_values, cost_bounds, **args)
    w = np.full(len(p), 1 / len(p)) if weights is None else np.asarray(weights, float)
    if (not all(np.isfinite(a).all() for a in (p, r, c, w)) or w.shape != (len(p),)
            or np.any(w < 0) or not np.isclose(w.sum(), 1, atol=1e-12, rtol=0)):
        return solve_distribution_recovery1(anchor, reward_values, cost_values, cost_bounds, **args)
    rows = np.concatenate((p, r, c.reshape(len(p), 8)), axis=1)
    _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    if len(first) == len(p):
        return solve_distribution_recovery1(anchor, reward_values, cost_values, cost_bounds, **args)
    combined = np.bincount(inverse, weights=w, minlength=len(first))
    args["weights"] = combined
    result = solve_distribution_recovery1(p[first], r[first], c[first], cost_bounds, **args)
    if result.target is None:
        return result
    q = result.target[inverse]
    costs = np.einsum("n,nka,na->k", w, c, q)
    kl = float(w @ np.sum(xlogy(q, q) - q * np.log(np.where(p > 0, p, 1)), axis=1))
    objective = float(np.sum(w[:, None] * q * r))
    gap = result.reward_objective + result.dual_gap - objective
    valid = (np.isfinite(q).all() and np.all(q >= 0) and np.all(q[p == 0] == 0)
             and np.allclose(q.sum(1), 1, atol=1e-10, rtol=0)
             and np.all(costs <= np.asarray(cost_bounds, float) + feasibility_tolerance)
             and kl <= kl_budget + feasibility_tolerance
             and abs(gap) <= gap_tolerance * max(1, abs(objective)))
    if not valid:
        return EStepResult("ABSTAIN", None, tuple(costs), kl, objective, gap,
                           "original-row expansion certificate failed")
    return EStepResult(result.status, q, tuple(costs), kl, objective, gap,
                       "exact estimated-state ties; " + result.message)
