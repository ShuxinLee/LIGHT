"""H31 inactive-KL LP certificate; preserves the frozen entropy-dual solver."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog
from scipy.special import xlogy

from utils.traffic.reference_constrained_variational import EStepResult, solve_distribution


def solve_distribution_recovery1(
    anchor: Any, reward_values: Any, cost_values: Any, cost_bounds: Any,
    *, estimates_validated: bool, weights: Any = None, kl_budget: float = 0.02,
    max_iterations: int = 400, eta_floor: float = 1e-8,
    feasibility_tolerance: float = 1e-7, gap_tolerance: float = 1e-6,
) -> EStepResult:
    """Certify a KL-feasible LP optimum only after an explicit numerical abstention."""
    original = solve_distribution(
        anchor, reward_values, cost_values, cost_bounds,
        estimates_validated=estimates_validated, weights=weights, kl_budget=kl_budget,
        max_iterations=max_iterations, eta_floor=eta_floor,
        feasibility_tolerance=feasibility_tolerance, gap_tolerance=gap_tolerance)
    numerical_messages = {
        "dual did not converge; no relaxed substitute",
        "independent primal/KL/duality checks failed",
    }
    if original.status != "ABSTAIN" or original.message not in numerical_messages:
        return original

    # All shape, normalization, finite-value and support checks ran above.
    p, reward = np.asarray(anchor, float), np.asarray(reward_values, float)
    costs, bounds = np.asarray(cost_values, float), np.asarray(cost_bounds, float)
    n = len(p)
    w = np.full(n, 1 / n) if weights is None else np.asarray(weights, float)
    a_cost = (w[:, None, None] * costs).transpose(1, 0, 2).reshape(2, -1)
    a_equal = np.zeros((n, 4 * n))
    for row in range(n):
        a_equal[row, row * 4:(row + 1) * 4] = 1
    objective_coefficients = (w[:, None] * reward).ravel()
    lp = linprog(-objective_coefficients, A_ub=a_cost, b_ub=bounds,
                 A_eq=a_equal, b_eq=np.ones(n),
                 bounds=[(0, None if v > 0 else 0) for v in p.ravel()], method="highs")
    if not lp.success:
        return EStepResult("ABSTAIN", None, original.predicted_costs, original.kl,
                           original.reward_objective, original.dual_gap,
                           "boundary LP failed; original numerical abstention retained")
    q = lp.x.reshape(n, 4)
    measured_cost = a_cost @ lp.x
    logp = np.log(np.where(p > 0, p, 1))
    kl = float(w @ np.sum(xlogy(q, q) - q * logp, axis=1))
    primal = float(objective_coefficients @ lp.x)
    multipliers, equality_multipliers = -lp.ineqlin.marginals, -lp.eqlin.marginals
    upper_bound_coefficients = multipliers @ a_cost + equality_multipliers @ a_equal
    dual_bound = float(multipliers @ bounds + equality_multipliers.sum())
    gap = dual_bound - primal
    finite = all(np.isfinite(v).all() for v in (
        q, measured_cost, np.array([kl, primal, dual_bound]), multipliers, equality_multipliers))
    support = p.ravel() > 0
    valid = (finite and np.all(q >= 0) and np.all(q[p == 0] == 0)
             and np.allclose(q.sum(1), 1, atol=1e-10, rtol=0)
             and np.all(measured_cost <= bounds + feasibility_tolerance)
             and kl <= kl_budget + feasibility_tolerance
             and np.all(multipliers >= 0)
             and np.all(upper_bound_coefficients[support] >=
                        objective_coefficients[support] - feasibility_tolerance)
             and abs(gap) <= gap_tolerance * max(1, abs(primal)))
    if not valid:
        return EStepResult("ABSTAIN", None, tuple(measured_cost), kl, primal, gap,
                           "boundary LP certificate or original KL/cost gate failed")
    return EStepResult("ESTIMATED_FEASIBLE", q, tuple(measured_cost), kl, primal, gap,
                       "inactive-KL LP primal/dual certificate; sampled critics, not physical safety")
