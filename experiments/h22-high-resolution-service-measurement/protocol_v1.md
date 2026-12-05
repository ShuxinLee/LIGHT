# H22 high-resolution within-movement service measurement protocol v1

Frozen before implementation and execution on 2026-09-22.

## Motivation and falsifiable hypothesis

H21 found an aggregate queued-headway ordering but could not resolve startup lost
time at a 0.5 s tick and did not have enough Calm-versus-Aggressive observations in
the same movements. H22 tests one narrower hypothesis before any new controller is
considered:

> Under controlled synthetic vehicle profiles, a 0.1 s trace with balanced type
> assignment will show a repeatable within-movement reduction in startup lost time
> and queued-discharge headway for Aggressive relative to Calm vehicles.

Failure closes the finer-grained synthetic service-measurement direction. Passing
only authorizes an untouched-seed replication; it does not authorize a controller,
model fit, PPO smoke, policy update or control-benefit claim.

## Frozen simulator and control conditions

- Network: repaired Changsha 4x4 S4 network, all 16 signalized intersections.
- Route source: `balanced_high_entropy.rou.xml`, whose existing audit confirms that
  vehicle IDs, departure times, OD and route edges match the source route.
- Behavior profiles: controlled synthetic Calm/Neutral/Aggressive vTypes. They are
  not field-calibrated driver parameters.
- Demand scale: 1.0. No route guidance, rerouting, dynamic assignment, behavior
  reward, emergency-vehicle injection or preemption.
- Frozen deterministic controller: existing S4 Shared-PPO-LC checkpoint from seed
  321. No gradients, replay update or checkpoint modification.
- SUMO physical step: 0.1 s.
- Policy decision interval: 200 simulation ticks = 20 s.
- Strict yellow: 30 simulation ticks = 3 s.
- Horizon: 1,800 physical seconds = 18,000 simulation ticks.
- Mechanism seeds: 1401 and 1402, run independently with at most two workers.
- Untouched replication seed: 1403. It must not be simulated, read or used unless
  both mechanism seeds pass every gate below. Its protocol cannot be changed after
  mechanism results are observed.

Before mechanism execution, one engineering-only smoke uses seed 1399 for 60
physical seconds (600 ticks) under the same 0.1 s step, 20 s decision interval,
route, checkpoint and safety boundaries. It may test file loading, timing, signal
transitions and raw trace schemas only. It is excluded from every availability and
mechanism statistic and cannot be used to alter any scientific threshold.

Changing the physical step can change numerical trajectories. Therefore H22 values
must not be mixed with 0.5 s control-effect estimates. H22 is a mechanism
measurement only.

## Frozen raw observations

Instrumentation is read-only and records:

1. every simulation time and all controlled-link signal states;
2. every vehicle observed on a controlled incoming lane, including lane position,
   distance to lane end, speed and synthetic vType;
3. confirmed incoming-to-connected outgoing/via transitions with a crossing
   interval `[t, t+0.1]`;
4. teleport, ambiguous transition, lane-change/unknown and disappeared counts.

A movement is `(intersection, link_index, incoming, outgoing)`. Green is `G` or
`g` for the relevant controlled link. Eligibility uses only observations no later
than the beginning of the crossing interval.

## Frozen event definitions

- A queued-near-stop observation is on the movement incoming lane, at most 80 m
  from its end and speed at most 0.1 m/s.
- A green episode is one uninterrupted green run for the movement.
- Startup lost time is the crossing interval end minus green onset for the first
  confirmed crossing of a green episode. The vehicle must have a queued-near-stop
  observation during the closed 5 s window ending at green onset. Retain values in
  `[0.1, 10.0]` s.
- Queued-discharge headway is the difference between crossing interval ends for
  consecutive confirmed crossings in one green episode. The later vehicle must
  have a queued-near-stop observation in the 5 s before its crossing. Retain values
  in `[0.1, 5.0]` s.
- The event type is the crossing vehicle's route-file vType. Unknown or duplicate
  vehicle/type linkage fails integrity.

## Frozen engineering and safety gate

Each mechanism seed must satisfy all of the following:

- exactly 18,000 trace ticks and 1,800.0 physical seconds;
- all 16 intersections and all controlled incoming lanes instrumented;
- source checkpoint hashes and registered network/route hashes unchanged;
- copied checkpoints match the source manifest;
- zero collisions and direct green-to-different-green transitions;
- teleport fraction below 1%;
- every completed yellow run is exactly 3.0 s within 0.05 s tolerance;
- no traceback, kill, OOM, TypeError, phase, shape, action, reward or behavior-data
  error; and
- fixed OD, departures and route paths pass the existing equivalence audit.

## Frozen availability gate

For each seed and each behavior type:

- at least 30 eligible startup events;
- at least 60 eligible queued-discharge headway events.

Every intersection must contribute at least one retained event. For both startup
and headway, each seed must contain at least 16 movement strata with at least three
Calm and three Aggressive events in that same stratum.

## Frozen mechanism gate

For each mechanism seed separately:

- pooled Aggressive median startup lost time is at least 5% below Calm;
- pooled Aggressive median queued-discharge headway is at least 5% below Calm;
- Aggressive median is below Calm in at least 60% of eligible startup strata; and
- Aggressive median is below Calm in at least 60% of eligible headway strata.

Neutral is descriptive and cannot rescue a failed gate. All engineering, safety,
availability and mechanism checks must pass on both seeds. No threshold, horizon,
profile, seed or event definition may be tuned after execution.

## Decision

- `PASS_AUTHORIZE_UNTOUCHED_SEED_1403_REPLICATION`: execute seed 1403 once under
  this exact protocol, then independently audit it. Still no controller or training.
- `FAIL_CLOSE_H22_FINE_GRAINED_SYNTHETIC_SERVICE_MEASUREMENT`: retain all files and
  stop. Do not fit another architecture on these observations.

The independent final acceptance criterion remains at least 10% improvement in
both queue and the current dimensionless lane speed-loss delay against a matched
strong baseline. H22 cannot meet or replace that control criterion.
