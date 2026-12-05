"""Rebuild all eight preserved examples independently; no traffic is launched."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_h30_architecture import digest, save_new, stamp
from utils.traffic.reference_constrained_variational_recovery1 import solve_distribution_recovery1


def main() -> None:
    start = time.monotonic()
    base = ROOT / "outputs/behavior_signal_summary/dbh_h31/numerical_recovery1"
    out = ROOT / "outputs/behavior_signal_summary/dbh_h31/numerical_recovery1_review"
    out.mkdir(parents=True, exist_ok=False)
    reg = json.loads((base / "registration.json").read_text())
    decision = json.loads((base / "decision.json").read_text())
    originals = ROOT / "outputs/behavior_signal_summary/dbh_h31/architecture_review_v1/independent_review.json"
    rows = json.loads(originals.read_text())
    save_new(out / "registration.json", {
        "registered_utc": stamp(), "source_registration_sha256": digest(base / "registration.json"),
        "source_decision_sha256": digest(base / "decision.json"),
        "original_negative_review_sha256": digest(originals),
        "reviewer_sha256": digest(Path(__file__)), "simulation_authorized": False})
    checks: dict[str, bool] = {}
    for p, h in reg["hashes"].items():
        checks["source_hash:" + p] = digest(ROOT / p) == h
    for p, h in reg["library_hashes"].items():
        checks["library_hash:" + p] = digest(Path(p)) == h
    for ref in reg["settings"]["protected_registrations"]:
        old = json.loads((ROOT / ref).read_text())
        for p, h in {**old["hashes"], **old.get("library_hashes", {})}.items():
            checks["protected_hash:" + ref + ":" + p] = digest(Path(p) if Path(p).is_absolute() else ROOT / p) == h
    log = (base / "software_tests.log").read_text()
    count = re.search(r"Ran (\d+) tests", log)
    checks["47_test_accounting"] = bool(count and int(count[1]) == decision["software_test_count"] == 47 and log.rstrip().endswith("OK"))
    checks["software_pass"] = decision["status"] == "SOFTWARE_ONLY_PASS"
    checks["original_failure_preserved"] = rows["checks_failed"] == 1 and rows["status"] == "INVESTIGATION_REQUIRED"
    records: list[dict] = []
    for z in rows["numerical_fixtures"]:
        i = z["fixture"]
        p, r, c, b = [np.array(z[k], float) for k in ("anchor", "reward", "cost", "bounds")]
        result = solve_distribution_recovery1(p[None], r[None], c[None], b,
                                             estimates_validated=True, kl_budget=.02)
        def kl(q: np.ndarray) -> float:
            return float(np.sum(xlogy(q, q) - q * np.log(p)))
        oracle = minimize(lambda q: -float(q @ r), p.copy(), method="SLSQP",
                          bounds=[(1e-12, 1)] * 4,
                          constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1},
                                       {"type": "ineq", "fun": lambda q: b - c @ q},
                                       {"type": "ineq", "fun": lambda q: .02 - kl(q)}],
                          options={"maxiter": 400, "ftol": 1e-12})
        checks[f"target_exists:{i}"] = result.target is not None
        checks[f"primal_converged:{i}"] = bool(oracle.success)
        checks[f"primal_cost:{i}"] = bool(np.all(c @ oracle.x <= b + 1e-7))
        checks[f"primal_kl:{i}"] = kl(oracle.x) <= .02 + 1e-7
        row = {**z, "recovery_status": result.status, "message": result.message}
        if result.target is not None:
            q = result.target[0]
            measured_cost, measured_kl = c @ q, kl(q)
            objective_error = abs(float((q - oracle.x) @ r))
            checks[f"rebuilt_cost:{i}"] = bool(np.all(measured_cost <= b + 1e-7))
            checks[f"rebuilt_kl:{i}"] = measured_kl <= .02 + 1e-7
            checks[f"primal_objective_match:{i}"] = objective_error < 1e-6
            checks[f"dual_gap:{i}"] = bool(result.dual_gap is not None and abs(result.dual_gap) <= 1e-6 * max(1, abs(float(q @ r))))
            row.update(recovery_target=q.tolist(), rebuilt_cost=measured_cost.tolist(),
                       rebuilt_kl=measured_kl, objective_error=objective_error,
                       rebuilt_objective=float(q @ r), dual_gap=result.dual_gap)
            if i == 1:
                # An independently rebuilt inactive-KL certificate, not production output.
                active = np.flatnonzero(q > 1e-9)
                certificate = np.linalg.solve(np.c_[c[:, active].T, np.ones(len(active))], r[active])
                multipliers, nu = certificate[:2], certificate[2]
                upper = float(multipliers @ b + nu)
                checks["boundary_independent_dual_nonnegative"] = bool(np.all(multipliers >= 0))
                checks["boundary_independent_dual_inequalities"] = bool(np.all(nu + multipliers @ c >= r - 1e-7))
                checks["boundary_independent_dual_gap"] = abs(upper - float(q @ r)) < 1e-6
                row.update(independent_lp_multipliers=multipliers.tolist(), independent_lp_upper_bound=upper)
        records.append(row)
    result = {"status": "SOFTWARE_RECOVERY_REVIEW_PASS" if all(checks.values()) else "INVESTIGATION_REQUIRED",
              "checks_passed": sum(checks.values()), "checks_failed": sum(not v for v in checks.values()),
              "checks": checks, "numeric_examples": records, "finished_utc": stamp(),
              "wall_seconds": time.monotonic() - start,
              "traffic_started": False, "physical_safety_verified": False, "control_gain_verified": False}
    save_new(out / "independent_review.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("checks", "numeric_examples")}, sort_keys=True))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
