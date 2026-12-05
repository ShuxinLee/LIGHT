"""Final bounded H31 source-only recovery review, retaining every negative record."""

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
from utils.traffic.reference_constrained_variational_recovery2 import solve_distribution_recovery2


def main() -> None:
    start = time.monotonic()
    base = ROOT / "outputs/behavior_signal_summary/dbh_h31/numerical_recovery2"
    out = ROOT / "outputs/behavior_signal_summary/dbh_h31/numerical_recovery2_review"
    out.mkdir(parents=True, exist_ok=False)
    reg = json.loads((base / "registration.json").read_text())
    decision = json.loads((base / "decision.json").read_text())
    prior = ROOT / "outputs/behavior_signal_summary/dbh_h31/architecture_review_v1/independent_review.json"
    rows = json.loads(prior.read_text())
    save_new(out / "registration.json", {"registered_utc": stamp(),
             "hashes": {str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__), base / "registration.json", base / "decision.json", prior)},
             "simulation_authorized": False})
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
    checks["50_unchanged_and_new_assertions"] = bool(count and int(count[1]) == decision["software_test_count"] == 50 and log.rstrip().endswith("OK"))
    checks["source_only_pass"] = decision["status"] == "SOFTWARE_ONLY_PASS"
    checks["original_231_1_negative_preserved"] = rows["checks_passed"] == 231 and rows["checks_failed"] == 1
    recovery1 = ROOT / "outputs/behavior_signal_summary/dbh_h31/numerical_recovery1/decision.json"
    checks["recovery1_failure_preserved"] = json.loads(recovery1.read_text())["status"] == "FAIL"
    records: list[dict] = []
    for z in rows["numerical_fixtures"]:
        i = z["fixture"]
        p, r, c, b = [np.asarray(z[k], float) for k in ("anchor", "reward", "cost", "bounds")]
        def kl(q: np.ndarray) -> float:
            return float(np.sum(xlogy(q, q) - q * np.log(p)))
        oracle = minimize(lambda q: -float(q @ r), p.copy(), method="SLSQP",
                          bounds=[(1e-12, 1)] * 4,
                          constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1},
                                       {"type": "ineq", "fun": lambda q: b - c @ q},
                                       {"type": "ineq", "fun": lambda q: .02 - kl(q)}],
                          options={"maxiter": 400, "ftol": 1e-12})
        result = solve_distribution_recovery2(p[None], r[None], c[None], b, estimates_validated=True)
        checks[f"target_exists:{i}"] = result.target is not None
        checks[f"oracle_converged:{i}"] = bool(oracle.success)
        checks[f"oracle_feasible:{i}"] = bool(np.all(c @ oracle.x <= b + 1e-7) and kl(oracle.x) <= .02 + 1e-7)
        row = {"fixture": i, "original_status": z["production_status"], "current_status": result.status}
        if result.target is not None:
            q = result.target[0]
            error = abs(float((q - oracle.x) @ r))
            checks[f"rebuilt_cost:{i}"] = bool(np.all(c @ q <= b + 1e-7))
            checks[f"rebuilt_kl:{i}"] = kl(q) <= .02 + 1e-7
            checks[f"oracle_objective_match:{i}"] = error < 1e-6
            checks[f"dual_gap:{i}"] = abs(result.dual_gap) <= 1e-6 * max(1, abs(float(q @ r)))
            row.update(target=q.tolist(), rebuilt_cost=(c @ q).tolist(), rebuilt_kl=kl(q),
                       objective_error=error, dual_gap=result.dual_gap)
            if i == 1:
                active = np.flatnonzero(q > 1e-9)
                cert = np.linalg.solve(np.c_[c[:, active].T, np.ones(len(active))], r[active])
                upper = float(cert[:2] @ b + cert[2])
                checks["boundary_independent_certificate"] = bool(np.all(cert[:2] >= 0) and np.all(cert[2] + cert[:2] @ c >= r - 1e-7) and abs(upper - float(q @ r)) <= 1e-6)
                duplicated = solve_distribution_recovery2(np.repeat(p[None], 2, 0), np.repeat(r[None], 2, 0),
                               np.repeat(c[None], 2, 0), b, estimates_validated=True, weights=np.array([.25, .75]))
                checks["previous_weighted_failure_has_target"] = duplicated.target is not None
                if duplicated.target is not None:
                    tied = duplicated.target
                    measured_cost = .25 * (c @ tied[0]) + .75 * (c @ tied[1])
                    measured_kl = .25 * kl(tied[0]) + .75 * kl(tied[1])
                    measured_value = float((.25 * tied[0] + .75 * tied[1]) @ r)
                    checks["weighted_expansion_cost"] = bool(np.all(measured_cost <= b + 1e-7))
                    checks["weighted_expansion_kl"] = measured_kl <= .02 + 1e-7
                    checks["weighted_expansion_objective"] = abs(measured_value - float(oracle.x @ r)) <= 1e-6
                    checks["weighted_independent_dual_gap"] = abs(upper - measured_value) <= 1e-6
                    row.update(weighted_target=tied.tolist(), independent_dual_upper_bound=upper,
                               weighted_rebuilt_cost=measured_cost.tolist(), weighted_rebuilt_kl=measured_kl)
        records.append(row)
    for p, h in reg["hashes"].items():
        checks["unchanged_after_review:" + p] = digest(ROOT / p) == h
    result = {"status": "SOFTWARE_RECOVERY_REVIEW_PASS" if all(checks.values()) else "INVESTIGATION_REQUIRED",
              "checks_passed": sum(checks.values()), "checks_failed": sum(not v for v in checks.values()),
              "checks": checks, "numerical_examples": records, "finished_utc": stamp(),
              "wall_seconds": time.monotonic() - start, "traffic_started": False,
              "control_gain_verified": False, "physical_safety_verified": False}
    save_new(out / "independent_review.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("checks", "numerical_examples")}, sort_keys=True))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
