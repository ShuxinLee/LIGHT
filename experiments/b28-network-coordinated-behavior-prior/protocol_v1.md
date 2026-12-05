# B28 fresh network-coordinated behavior-service prior validation

Registered after B27 failed and before B28 implementation or execution. This is a
pivot from single-intersection long-horizon action-value fitting to fresh,
all-intersection coordinated counterfactual validation.

## Hypothesis

At matched fresh network states, a fixed behavior-adjusted service-pressure prior
added to a reproduced PPO policy's phase logits across all 16 intersections reduces
short-horizon network queue and dimensionless speed-loss delay relative to the
unchanged PPO joint action.

## Fixed boundaries

- Use the repaired S4 controlled synthetic behavior scenario, fixed OD, departure
  times and route paths, and signal-phase actions only.
- Reward, phase definitions, PPO parameters and checkpoints remain unchanged.
- No rerouting, route guidance, dynamic assignment, behavior reward or policy
  update is allowed.
- Synthetic vTypes are oracle controlled inputs, not calibrated field behavior.
- First perform a read-only compatibility/hash audit for the three completed B22
  PPO 200-episode checkpoints. If network, route, observation or action hashes are
  incompatible, stop before simulation.
- Fresh simulator seeds are 1311, 1312 and 1313. No result from these seeds may be
  inspected before implementation, metrics and gates are frozen.

## Frozen joint-action candidate

For every intersection and legal phase, compute current pressure
`max(queue - downstream_count, 0)`. Compute the B26 near-queue controlled service
index from at most three vehicles per served lane within 80 m and at speed at most
2 m/s. Define the behavior prior as the within-intersection standardized value of
`pressure * (service_index - 1)`, with zero used for empty service sets and zero
vector used when variance is zero. Add `0.25 * prior` to the unchanged PPO phase
logits and take argmax with lowest-phase tie breaking. The coefficient, window,
speed threshold, depth and formula are fixed and must not be tuned on B28 results.

The comparator uses the unchanged PPO argmax. Both branches start from the exact
same simulator checkpoint. The candidate must alter at least one of the 16 actions
at a checkpoint to contribute an evaluable pair; unchanged pairs remain recorded
and are not discarded.

## Fresh counterfactual design

- Pair B22 PPO checkpoints 1121/1122/1123 with fresh simulator seeds
  1311/1312/1313 after compatibility passes.
- Use preregistered decision times 600, 900, 1200, 1500 and 1800 s.
- At each time, branch the entire 16-intersection joint action once for unchanged
  PPO and once for PPO plus the frozen behavior prior.
- Hold the selected joint action for one normal decision interval, then let the
  unchanged PPO controller operate for the rest of a 60 s evaluation horizon.
- Save and verify identical pre-action simulator state, vehicle IDs/types, routes,
  departures, checkpoint hash and random-state provenance for each pair.
- Expected design: 3 seeds x 5 checkpoints x 2 branches = 30 paired branch runs,
  plus only the minimum capture runs needed to produce matched states.

## Metrics and gate

Primary paired outcomes are mean network stopped count and the current
dimensionless lane speed-loss delay over the 60 s horizon. Guardrails are throughput,
teleport starts, collisions and invalid phase transitions. Travel time is descriptive
only over this short horizon.

B28 passes only if all integrity/safety checks pass, the candidate has lower mean
queue and delay, improves both metrics on at least 2/3 seeds, has a positive paired
median for both metrics across the 15 checkpoints, and does not worsen teleport or
collision counts. Report the dual 10% threshold descriptively; do not optimize or
retune to reach it.

Passing authorizes one paired PPO implementation smoke followed by a separately
registered short screen. Failing closes this fixed behavior-prior direction. B28
itself does not authorize a 200-episode run or a publication claim.

## Resource hold

Do not implement or launch B28 while account-wide weekly Codex remaining capacity
is below 15%. Existing local jobs, if any, may finish safely. After reset, recheck
real WSL memory, GPU memory and process state; default to two workers and never
exceed three without measured stability.
