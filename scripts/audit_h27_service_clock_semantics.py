"""Characterize unchanged source semantics; does not run SUMO or fit parameters."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from tests.test_dbh_strict_signal_transition import fake_intersection
from tests.test_h24_network_predictive_control_recovery1 import fixture
from utils.traffic.prefix_behavior_network_control import PrefixPlanner, PrefixSnapshot
from world.world_sumo import Intersection


def characterize_clock() -> dict[str, Any]:
    """Call the actual strict executor on a deterministic fake engine, not traffic."""
    intersection = fake_intersection(.5)
    rows = []
    for tick in range(9):
        before = intersection.current_phase
        Intersection.pseudo_step(intersection, 1)
        rows.append({"time": tick * .5, "pre_command_phase": before,
                     "post_command_pre_simulation_phase": intersection.current_phase})
    applied = next(r["time"] for r in rows if r["post_command_pre_simulation_phase"] == 1)
    observed = next(r["time"] for r in rows if r["pre_command_phase"] == 1)
    return {"rows": rows, "green_applied_time": applied,
            "first_pre_command_green_observation_time": observed,
            "observation_lag_seconds": observed - applied,
            "is_actual_simulation": False}


def isolated_discharge(headway: float, startup_loss: float) -> dict[str, Any]:
    """Remove demand/receiving limits in a fixture to expose existing algebra."""
    base, raw = fixture()
    topology = replace(base.topology, destination=np.array([3, 3, 3]),
                       capacity=np.full(4, 1e6))
    cfg = replace(base.settings,
        headway_seconds={k: headway for k in ("calm", "neutral", "aggressive")},
        startup_seconds={k: startup_loss for k in ("calm", "neutral", "aggressive")})
    state = PrefixSnapshot(**replace(raw, queue=np.array([100., 0, 0, 0]),
        occupancy=np.array([100., 0, 0, 0]), headway=np.full(4, headway),
        startup=np.full(4, startup_loss), green_age=np.zeros(2), turn_share=np.ones(3)).__dict__,
        cohorts=((('neutral', 100.),), (), (), ()))
    planner = PrefixPlanner(topology, cfg)
    planner.validate_snapshot(state)
    outcome = planner.rollout(state, np.zeros((3, 2), dtype=int))
    expected = max(0., 10. - startup_loss) / headway
    return {"headway_seconds": headway, "startup_loss_seconds": startup_loss,
            "actual_existing_model_ten_second_mass": float(outcome.first_served[0]),
            "formula_ten_second_mass": expected,
            "time_to_one_vehicle_mass": startup_loss + headway,
            "formula_matches": bool(abs(outcome.first_served[0] - expected) < 1e-10)}


def audit() -> dict[str, Any]:
    clock = characterize_clock()
    cases = [isolated_discharge(3., value) for value in (.5, 1., .9)]
    zero_rejected = False
    try:
        isolated_discharge(3., 0.)
    except ValueError as error:
        zero_rejected = "finite positive service times" in str(error)
    # Exact hypothetical event sequence, not an observed SUMO outcome or fit.
    event_times = [1., 4., 7., 10.]
    h = 3.
    equivalent_loss_at_fourth = event_times[-1] - len(event_times) * h
    checks = {"actual_executor_three_second_yellow": clock["green_applied_time"] == 3.,
        "pre_command_clock_lag_half_second": clock["observation_lag_seconds"] == .5,
        "existing_rollout_matches_fluid_algebra": all(r["formula_matches"] for r in cases),
        "first_crossing_is_not_fluid_loss": cases[1]["time_to_one_vehicle_mass"] == 4.,
        "first_crossing_substitution_undercounts_example": cases[1]["actual_existing_model_ten_second_mass"] == 3.,
        "example_requires_negative_fluid_intercept": equivalent_loss_at_fourth == -2.}
    checks["zero_startup_config_rejected_without_bypass"] = zero_rejected
    sources = ("world/world_sumo.py", "utils/traffic/network_predictive_control_recovery1.py",
               "utils/traffic/prefix_behavior_network_control.py", "utils/traffic/service_parameter_validation.py",
               "scripts/run_h26_service_parameter_collection.py")
    result = {"passed": all(checks.values()), "checks": checks,
        "clock_characterization": clock, "fluid_characterization": cases,
        "hypothetical_example": {"event_times_seconds": event_times,
            "four_crossings_observed_by_definition": 4,
            "loss_intercept_at_fourth_rank_seconds": equivalent_loss_at_fourth,
            "is_traffic_result": False},
        "source_hashes": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
        "parameter_fit_count": 0, "new_simulation_count": 0,
        "control_benefit_established": False, "correction_authorized": False,
        "interpretation": "Observed first-discharge latency cannot be substituted for nonnegative fluid startup loss without validating the entire count curve."}
    output = ROOT / "outputs/behavior_signal_summary/dbh_h27"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "source_semantics_audit_recovery1.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    result = audit()
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("clock_characterization", "source_hashes")}))
    if not result["passed"]:
        raise SystemExit(1)
