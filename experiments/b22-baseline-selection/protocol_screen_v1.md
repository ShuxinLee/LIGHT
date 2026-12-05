# B22 matched-budget baseline screen v1

Frozen before execution on 2026-09-15. The directory is not a Git repository;
the runner therefore records SHA-256 hashes before launching. This is a screening
stage, not an independent confirmation and not a claim of universal optimality.

## Research question

Under the repaired S4 synthetic spatially heterogeneous Changsha4x4 scenario,
which eligible existing implementation gives the strongest queue/dimensionless-
delay trade-off after the same simulation training budget? The prediction is not
preassigned to PPO, DQN, PressLight or parameter-shared PPO.

## Candidates and disclosure

FixedTime, MaxPressure, SOTL, DQN, PressLight, PPO, PPO-LC, Shared-PPO-LC.
Rules receive evaluation only. Learned methods retain their resolved native
hyperparameters and native rewards. DQN/PPO-family use their queue-oriented reward;
PressLight uses its pressure reward. Therefore this is a comparison of complete
method packages, not a pure optimizer/backbone ablation. Reward is not ranked.
FRAP/MPLight/SAC are deferred for reasons documented in
`baseline_candidate_compatibility_audit.md`.

## Frozen environment and budget

- Seeds1111,1112,1113; no seed deletion or replacement.
- Fixed repaired network and `spatially_heterogeneous.rou.xml`; demand scale1.0.
- Fixed OD, departure times and route paths; no route guidance, rerouting, dynamic
  assignment, behavior state/reward, graph/confidence module or emergency control.
- SUMO tick0.5s, strict yellow3s, signal decision every10s, four actions at each of
 16controlled intersections.
- Learned:50episodes x3600simulation-seconds, then one3600s final test.
- Rules: one3600s final test for every seed. Final checkpoint only; no best-episode
  selection and no warm start.
- Two workers. Unique config, runtime SUMO config, output, log and status per run.

## Evaluation and gates

At each final-test decision boundary, the agent-independent evaluator records:
queue=sum of incoming stopped vehicles per intersection; delay=mean of incoming-road
lane speed-loss means (dimensionless). Average over360decision times and16junctions.
Travel time and throughput are guardrails. Native metrics are retained for audit;
reward is excluded from ranking.

A run is eligible only if it completes, has360decision/5760intersection samples,
finite common metrics, unchanged network/route/core hashes, valid16x4 action shape,
zero collisions, and only-signal-control flags. Teleport starts are reported
separately for training and final test; any final-test teleport makes that run
safety-ineligible for winner nomination but does not erase its metrics.

## Screening decision

Report mean, sample standard deviation and paired-seed differences. Queue and delay
are co-primary and lower is better. Use a Pareto set when they conflict. The optional
balanced ratio is the mean of queue/PPO and delay/PPO ratios and is descriptive only.
Advance at most two eligible learned candidates that are non-dominated and have no
material travel-time/throughput penalty. Heuristics remain reference comparators.
If fewer than two learned candidates are eligible, do not manufacture a champion;
audit failures and train/test congestion first.

An independent200episode confirmation with new seeds1121-1123 remains mandatory
before naming the strongest baseline for behavior-module attachment.
