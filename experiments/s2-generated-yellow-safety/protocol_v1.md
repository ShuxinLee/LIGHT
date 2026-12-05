# S2 generated-yellow safety protocol v1

Recorded on 2026-09-06 after S1 completed and before changing generated transition
states or running S2. S1's original runner PASS is preserved, while its independent
review is `INCONCLUSIVE_PROTOCOL_DEVIATION_NO_GENERATED_YELLOW`: strict traces had
zero direct green transitions but no engine state containing `y`.

## Falsifiable hypothesis

At a 0.5 s SUMO step, an opt-in strict transition that converts links closing from
`G/g` to `r/s` into actual yellow (`y`) for exactly 3.0 physical seconds can execute
the fixed four phase actions without direct green-to-different-green transitions
or collision events. Legacy mode must retain its historical all-stop preparation
behavior and remain the default.

## Frozen run

- Condition: `strict_yellow_step0p5` only.
- Seeds: 431, 432, 433.
- Duration: 3600 physical seconds per seed.
- One private, pre-generated uniform categorical action per 16 intersections every
  10 physical seconds; 20 simulator substeps per action.
- Network, 9310 scheduled departures, OD, departure times, route edge sequences,
  vType profiles, demand scale 1.0, phase-action identities and reward remain fixed.
- Signal control only; no rerouting, guidance, dynamic assignment, behavior reward,
  emergency vehicle injection or policy training.

## Frozen checks

Each run must satisfy all of the following:

1. engine traces contain generated yellow states;
2. every completed yellow run lasts exactly 3.0 physical seconds;
3. zero direct green-to-different-green transitions;
4. zero collision event steps and zero unique colliding vehicle IDs;
5. unique teleport-start fraction is below 1% of departed vehicles;
6. departed plus pending vehicles equals 9310 at 3600 s;
7. simulator seed/step/scale, input hashes and action schedule are verified;
8. no nonfinite state, SUMO error, or signal-only boundary violation.

All three seeds must pass. Thresholds and seeds may not be changed after results.
This remains a random-controller environment diagnostic, not algorithm evidence.
Even a PASS authorizes only a separately registered matched PPO smoke on a new
environment version; it does not authorize 50ep/200ep efficacy experiments or
comparison with historical metrics.

Implementation status at registration: strict generated yellow NOT_IMPLEMENTED;
S2 runner NOT_IMPLEMENTED; S2 trajectories NOT_RUN; no S2 outcome exists.
