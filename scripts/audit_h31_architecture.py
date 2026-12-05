"""Independent H31 numerical/hash review; never launches traffic."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp
from utils.traffic.reference_constrained_variational import (
    PhaseVariationalModel, guarded_actor_step, solve_distribution)


def main() -> None:
    start = time.monotonic()
    base = ROOT / "outputs/behavior_signal_summary/dbh_h31/architecture_v1"
    out = ROOT / "outputs/behavior_signal_summary/dbh_h31/architecture_review_v1"
    protocol = ROOT / "experiments/h31-reference-constrained-variational/protocol_source_review_v1.md"
    out.mkdir(parents=True, exist_ok=False)
    frozen = {str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__), protocol)}
    save_new(out / "registration.json", {"registered_utc": stamp(), "hashes": frozen,
             "original_registration_sha256": digest(base / "registration.json"),
             "original_decision_sha256": digest(base / "decision.json"),
             "new_traffic_authorized": False})
    reg, original = [json.loads((base / name).read_text()) for name in ("registration.json", "decision.json")]
    checks: dict[str, bool] = {}
    for p, h in reg["hashes"].items():
        checks["original_hash:" + p] = digest(ROOT / p) == h
    for p, h in reg["library_hashes"].items():
        checks["library_hash:" + p] = digest(Path(p)) == h
    for ref in reg["settings"]["protected_registrations"]:
        old = json.loads((ROOT / ref).read_text())
        for p, h in {**old["hashes"], **old.get("library_hashes", {})}.items():
            checks["protected_hash:" + ref + ":" + p] = digest(Path(p) if Path(p).is_absolute() else ROOT / p) == h
    log = (base / "software_tests.log").read_text()
    cases = re.search(r"Ran (\d+) tests", log)
    checks["original_fixture_accounting"] = bool(cases and int(cases[1]) == original["software_test_count"] == 37 and log.rstrip().endswith("OK"))
    checks["original_software_status"] = original["status"] == "SOFTWARE_ONLY_PASS"
    records: list[dict[str, Any]] = []
    rng = np.random.default_rng(31001)
    for i in range(8):
        anchor = rng.dirichlet(np.ones(4))
        reward = rng.normal(size=4)
        cost = rng.uniform(0, 1, size=(2, 4))
        bound = cost @ anchor + 0.02
        result = solve_distribution(anchor[None], reward[None], cost[None], bound,
                                    estimates_validated=True, kl_budget=0.02)
        def kl(q: np.ndarray) -> float:
            return float(np.sum(xlogy(q, q) - q * np.log(anchor)))
        oracle = minimize(lambda q: -float(q @ reward), anchor.copy(), method="SLSQP",
                          bounds=[(1e-12, 1)] * 4,
                          constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1},
                                       {"type": "ineq", "fun": lambda q: bound - cost @ q},
                                       {"type": "ineq", "fun": lambda q: 0.02 - kl(q)}],
                          options={"maxiter": 400, "ftol": 1e-12})
        row: dict[str, Any] = {"fixture": i, "anchor": anchor.tolist(), "reward": reward.tolist(),
                              "cost": cost.tolist(), "bounds": bound.tolist(),
                              "production_status": result.status, "oracle_success": bool(oracle.success)}
        checks[f"target_exists:{i}"] = result.target is not None
        checks[f"oracle_converged:{i}"] = bool(oracle.success)
        if result.target is not None:
            q = result.target[0]
            measured = cost @ q
            error = abs(float(q @ reward) - float(oracle.x @ reward))
            checks[f"reconstructed_cost:{i}"] = bool(np.all(measured <= bound + 1e-7))
            checks[f"reconstructed_kl:{i}"] = kl(q) <= 0.02 + 1e-7
            checks[f"oracle_objective:{i}"] = error < 1e-6
            row.update(target=q.tolist(), rebuilt_cost=measured.tolist(), rebuilt_kl=kl(q),
                       objective_error=error, dual_gap=result.dual_gap)
        records.append(row)
    torch.manual_seed(31000)
    neutral = PhaseVariationalModel(behavior_enabled=False)
    torch.manual_seed(31000)
    behavior = PhaseVariationalModel(behavior_enabled=True)
    checks["432_params_each"] = all(sum(p.numel() for p in m.parameters()) == 432 for m in (neutral, behavior))
    checks["all_initial_weights_equal"] = all(torch.equal(a, b) for a, b in zip(neutral.parameters(), behavior.parameters()))
    common = torch.randn(16, 4, 10)
    optimizer = torch.optim.Adam(behavior.actor_parameters(), lr=0.001)
    q = torch.zeros(16, 4); q[:, 0] = 1
    weights = torch.full((16,), 1 / 16)
    first = guarded_actor_step(behavior, optimizer, common, None, None, q, weights, torch.ones(2) * 10, kl_budget=0.1)
    before_model, before_optimizer = deepcopy(behavior.state_dict()), deepcopy(optimizer.state_dict())
    second = guarded_actor_step(behavior, optimizer, common, None, None, q, weights, torch.zeros(2), kl_budget=0.1)
    def same(a: Any, b: Any) -> bool:
        if isinstance(a, torch.Tensor):
            return isinstance(b, torch.Tensor) and torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return a == b
    checks["nonempty_optimizer_fixture"] = first["accepted"] and bool(before_optimizer["state"])
    checks["cost_rejection"] = not second["accepted"]
    checks["rejected_all_weights_restored"] = same(before_model, behavior.state_dict())
    checks["rejected_nonempty_optimizer_restored"] = same(before_optimizer, optimizer.state_dict())
    for p, h in frozen.items():
        checks["review_hash:" + p] = digest(ROOT / p) == h
    result = {"status": "SOFTWARE_REVIEW_PASS" if all(checks.values()) else "INVESTIGATION_REQUIRED",
              "checks_passed": sum(checks.values()), "checks_failed": sum(not v for v in checks.values()),
              "checks": checks, "numerical_fixtures": records, "finished_utc": stamp(),
              "wall_seconds": time.monotonic() - start, "traffic_or_control_evidence": False}
    save_new(out / "independent_review.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("checks", "numerical_fixtures")}, sort_keys=True))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
