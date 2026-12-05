"""Independent direct-primal and signed-target audit; software only."""

from __future__ import annotations

from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
import torch

from scripts.check_h30_architecture import digest, save_new, stamp, workspace_path
from utils.traffic.h31_signed_returns import (SignedPhaseVariationalModel,
    expected_return_targets, guarded_signed_actor_step, solve_signed_distribution)

SETTINGS = ROOT / 'experiments/h31-reference-constrained-variational/settings_signed_returns_v1.json'


def direct_primal(p: np.ndarray, r: np.ndarray, c: np.ndarray,
                  bounds: np.ndarray, w: np.ndarray, budget: float) -> object:
    """Optimize unshifted signed constraints; no production dual routine."""
    shape = p.shape
    objective = lambda v: -float(np.sum(w[:, None] * v.reshape(shape) * r))
    def constraints(v: np.ndarray) -> np.ndarray:
        q = v.reshape(shape)
        cost = np.einsum('n,nka,na->k', w, c, q)
        kl = float(w @ np.sum(xlogy(q, q) - q * np.log(p), axis=1))
        return np.r_[bounds - cost, budget - kl]
    return minimize(objective, p.ravel(), jac=lambda v: -(w[:, None] * r).ravel(),
        method='SLSQP', bounds=[(1e-12, 1.)] * p.size,
        constraints=[{'type': 'eq', 'fun': lambda v: v.reshape(shape).sum(1) - 1},
                     {'type': 'ineq', 'fun': constraints}],
        options={'maxiter': 2000, 'ftol': 1e-11})


def equal_state(a: object, b: object) -> bool:
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return type(a) is type(b) and len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return a == b


def main() -> None:
    started = time.monotonic()
    cfg = json.loads(SETTINGS.read_text())
    out = workspace_path(cfg['output_root'])
    reg = json.loads((out / 'registration.json').read_text())
    decision = json.loads((out / 'decision.json').read_text())
    checks: dict[str, bool] = {}
    examples = []
    def check(name: str, value: object) -> None: checks[name] = bool(value)
    for p, h in {**reg['hashes'], **reg['library_hashes']}.items():
        path = Path(p) if Path(p).is_absolute() else workspace_path(p)
        check('hash_before:' + p, digest(path) == h)
    check('pre_fixture_registration', reg['registered_utc'] < decision['finished_utc'])
    check('source_fixtures_pass', decision['status'] == 'SOFTWARE_ONLY_PASS' and decision['software_test_count'] == 30)
    check('protected_hashes', all(reg['protected_checks'].values()))
    log = io.StringIO()
    suite = unittest.TestLoader().loadTestsFromNames(['tests.test_h31_numerical_recovery2', 'tests.test_h31_current_features'])
    tests = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    with (out / 'independent_regressions.log').open('x', encoding='utf-8') as stream: stream.write(log.getvalue())
    check('original72_regressions', tests.wasSuccessful() and tests.testsRun == 72)
    rng = np.random.default_rng(cfg['fixture_seed'])
    for i in range(cfg['independent_primal_examples']):
        p = rng.uniform(.2, 1., (2, 4)); p /= p.sum(1, keepdims=True)
        w = np.array([.3, .7])
        r = rng.uniform(-1, 1, (2, 4))
        c = np.stack((rng.uniform(.1, .9, (2, 4)), rng.uniform(-.8, .2, (2, 4))), axis=1)
        bounds = np.einsum('n,nka,na->k', w, c, p) + [.01, .01]
        result = solve_signed_distribution(p, r, c, bounds, estimates_validated=True, weights=w,
            kl_budget=cfg['kl_budget'], max_iterations=cfg['solver_max_iterations'],
            feasibility_tolerance=cfg['feasibility_tolerance'], gap_tolerance=cfg['relative_dual_gap_tolerance'])
        independent = direct_primal(p, r, c, bounds, w, cfg['kl_budget'])
        prefix = f'primal:{i}:'
        check(prefix + 'direct_converged', independent.success)
        check(prefix + 'production_target', result.target is not None)
        row = {'example': i, 'independent_success': bool(independent.success), 'production_status': result.status}
        if result.target is not None:
            q = result.target
            costs = np.einsum('n,nka,na->k', w, c, q)
            kl = float(w @ np.sum(xlogy(q, q) - q * np.log(p), axis=1))
            reward = float(np.sum(w[:, None] * q * r))
            check(prefix + 'native_costs', np.allclose(costs, result.predicted_costs, atol=1e-12, rtol=0))
            check(prefix + 'original_constraints', np.all(costs <= bounds + 1e-7))
            check(prefix + 'normalized', np.all(q >= 0) and np.allclose(q.sum(1), 1, atol=1e-10, rtol=0))
            check(prefix + 'kl', kl <= cfg['kl_budget'] + 1e-7 and abs(kl - result.kl) < 1e-10)
            check(prefix + 'primal_objective', abs(reward + independent.fun) <= 2e-5)
            check(prefix + 'gap', abs(result.dual_gap) <= 1e-6 * max(1, abs(reward)))
            row.update(original_signed_costs=costs.tolist(), original_bounds=bounds.tolist(),
                       kl=kl, production_reward=reward, independent_reward=float(-independent.fun))
        examples.append(row)
    signals = torch.tensor(rng.uniform(-.3, .5, (5, 3)), dtype=torch.float64)
    signals[:, 1] = signals[:, 1].abs()
    values = torch.tensor(rng.uniform(-1, 2, (5, 4, 3)), dtype=torch.float64); values[..., 1] = values[..., 1].abs()
    pi = rng.uniform(.1, 1., (5, 4)); pi /= pi.sum(1, keepdims=True)
    terminal = torch.tensor([False, True, False, True, False])
    actual = expected_return_targets(signals, values, torch.tensor(pi), terminal, gamma=cfg['gamma'])
    expected = signals.numpy().copy()
    for n in range(5):
        if not terminal[n]:
            for k in range(3):
                expected[n, k] += cfg['gamma'] * sum(pi[n, a] * float(values[n, a, k]) for a in range(4))
    check('targets_native_loop', np.allclose(actual.numpy(), expected, atol=1e-12, rtol=0))
    check('terminal_native_signals', torch.equal(actual[terminal], signals[terminal]))
    torch.manual_seed(cfg['fixture_seed'])
    model = SignedPhaseVariationalModel(behavior_enabled=True).double()
    common = torch.tensor(rng.uniform(-.1, 1., (4, 4, 10)), dtype=torch.float64)
    style = torch.tensor(rng.uniform(-.2, .2, (4, 4, 3)), dtype=torch.float64)
    available = torch.ones(4, 4, dtype=torch.bool)
    weights = torch.full((4,), .25, dtype=torch.float64)
    target = torch.tensor([[.1, .1, .2, .6]] * 4, dtype=torch.float64)
    optimizer = torch.optim.Adam(model.actor_parameters(), lr=1e-4)
    first = guarded_signed_actor_step(model, optimizer, common, style, available, target, weights,
                                     torch.tensor([100., 100.], dtype=torch.float64), estimates_validated=True)
    check('optimizer_seeded_real_fixture_update', first['accepted'] and bool(optimizer.state_dict()['state']))
    before, optim_before = deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())
    rejected = guarded_signed_actor_step(model, optimizer, common, style, available, target, weights,
                                        torch.tensor([0., -100.], dtype=torch.float64), estimates_validated=True)
    check('rejected_signed_budget', not rejected['accepted'])
    check('full_model_rollback', equal_state(before, model.state_dict()))
    check('nonempty_optimizer_rollback', equal_state(optim_before, optimizer.state_dict()))
    check('not_physical_certificate', not rejected['physical_safety_certified'])
    probe = json.loads((ROOT / 'outputs/behavior_signal_summary/dbh_h31/current_feature_probe_v1/independent_audit.json').read_text())
    check('negative_probe_preserved', probe['negative_tick_node_delays'] == 590 and probe['checks_failed'] == 0)
    for p, h in {**reg['hashes'], **reg['library_hashes']}.items():
        path = Path(p) if Path(p).is_absolute() else workspace_path(p)
        check('hash_after:' + p, digest(path) == h)
    result = {'status': 'SIGNED_INTERFACE_SOFTWARE_PASS' if all(checks.values()) else 'INVESTIGATION_REQUIRED',
              'checks': checks, 'checks_passed': sum(checks.values()), 'checks_failed': sum(not x for x in checks.values()),
              'examples': examples, 'original_regression_tests': tests.testsRun,
              'scope': 'SOFTWARE_ONLY_NOT_REAL_CRITIC_SUPPORT_OR_CONTROL_GAIN',
              'simulation_started': False, 'traffic_training_started': False, 'real_estimates_validated': False,
              'finished_utc': stamp(), 'wall_seconds': time.monotonic() - started}
    save_new(out / 'independent_review.json', result)
    print(json.dumps(result, sort_keys=True))
    if not all(checks.values()): raise SystemExit(1)


if __name__ == '__main__': main()
