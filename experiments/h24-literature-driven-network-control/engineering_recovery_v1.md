# H24 engineering recovery 1: existing reward observation adapter

Registered after the first engineering smoke and before recovery simulation.
This is an engineering repair, not efficacy-based tuning. No smoke efficacy
comparison has been used to select a coefficient, profile, feature or gate.

## Failure evidence

The original smoke completed all three physical rollouts, but both predictive
controllers failed the reward-algebra check. All physical duration, phase, route,
boundary, arithmetic and relative safety checks passed. Original artifacts stay
in `outputs/behavior_signal_summary/dbh_h24/smoke_v1` unchanged.

`Intersection.observe` in `world/world_sumo.py` defines its reward queue through
the existing waiting-history cache, not current speed alone. Its lane counts use
the existing next-signal detector filter. The predictive physical state instead
uses all current lane occupants and stopped vehicles. The original algebra is
correct for its supplied vectors, but those vectors are not the reward generator's
vectors. This failed the stated compatibility contract.

## Fixed local repair

- Keep physical occupancy, stopped queue, mass conservation and service dynamics.
- Read the unchanged world's cached reward lane counts and waiting counts at the
  same decision instant. Evaluate the current reward exactly using these vectors.
- Project future detector-reward counts by the physical count changes relative
  to that instant: detected occupancy is nonnegative; historical reward queue is
  nonnegative and capped by detected occupancy. The detector/history offset is
  held fixed within each short planning horizon and refreshed next decision.
- This is a transparent approximate observation projection, not a claim that
  historical waiting is the true stopped queue, or that future rewards are exact.
- Do not modify any existing reward, world, action, route, training or metric code.
- Create separate `_recovery1` model, runner, tests and settings. Freeze them before
  simulation. Preserve original model/runner/configs and all original failures.
- Reuse the already valid MaxPressure smoke artifact after checking its frozen
  core/network/route inputs and normalized generated configuration. Do not rerun
  the entire smoke batch. Run only the two repaired predictive smoke controllers
  on engineering seed1600. This seed remains excluded from efficacy selection.

All v1 horizon, service medians, planner budget, demand, physical duration, seeds,
screen gates, safety gates and maximum of two workers remain unchanged. Fresh
screen seeds1601-1603 can be read only after the repaired smoke passes. No training,
formal validation, global optimality or dual10% claim is authorized by recovery.

The frozen raw v1 smoke failed its engineering gate; it must never be relabelled
as successful. Recovery has a distinct directory and registration.
