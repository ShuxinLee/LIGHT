# S3 matched PPO safety smoke protocol v1

Recorded on 2026-09-07 after independent S2 PASS and before adding optional
step-level safety telemetry, creating S3 configurations, or running PPO.

## Purpose

Test whether the S2 candidate environment remains physically valid under actions
from the existing `Shared-PPO-LC` controller after one training episode. This is
an environment/control compatibility smoke, not an efficacy comparison and not a
search for a ten-percent gain.

## Frozen runs

- Controller: unchanged `Shared-PPO-LC` baseline.
- Seeds: 441, 442, 443.
- One training episode followed by one final test.
- SUMO step: 0.5 s.
- Training steps: 7200; final-test steps: 7200, each representing 3600 physical seconds.
- Action interval: 20 simulator steps = 10 physical seconds.
- Strict generated-yellow execution: enabled; duration 3.0 physical seconds.
- Interface/device: libsumo/CUDA; sequential execution (`max_parallel=1`).
- Fixed network, 9310 scheduled departures, OD, departure times, route edge
  sequences, vTypes, demand scale 1.0, four phase-action identities and reward.
- Signal control only; no rerouting, guidance, dynamic assignment, behavior reward,
  emergency vehicle injection, graph, confidence or behavior gate.

## Frozen final-test safety gate

All three runs must complete and emit one Final test metric line. Direct engine
telemetry is evaluated only as a safety endpoint; traffic metrics are retained but
must not be compared with historical 1.0 s/all-stop-environment results.

Each final test must have:

1. exactly 7200 telemetry rows and 3600 physical seconds;
2. generated yellow runs present, each exactly 3.0 physical seconds;
3. zero direct green-to-different-green transitions;
4. zero collision event steps and zero unique colliding IDs;
5. unique teleport-start IDs below 1% of departed vehicles;
6. no traceback, killed process, CUDA/OOM, phase/action/observation/reward error;
7. signal-only boundary and frozen input hashes verified.

All three seeds must pass. A PASS authorizes only preregistration of newly matched
baseline/candidate screening in the repaired environment. It does not authorize
reuse of old metrics, claim algorithm gain, or automatic long training. A failure
returns to environment diagnosis without changing reward, action, OD or routes.

Implementation status at registration: optional direct safety telemetry
NOT_IMPLEMENTED; S3 configs/runner/analyzer NOT_IMPLEMENTED; no S3 run exists.
