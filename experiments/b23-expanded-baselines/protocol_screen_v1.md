# B23 expanded learned-baseline paired screen v1

Frozen before execution on 2026-09-16 after linked smoke v2 passed for MAPPO,
MA2C and MADDPG. Smoke values and the invalid alias-based v1 artifacts are not
used for ranking.

## Question

Under the same repaired S4 traffic input and a matched 50-episode simulation
budget, does any linked multi-agent baseline improve both common queue and common
dimensionless speed-loss delay over PPO without material travel-time, throughput
or safety cost?

## Frozen design

- Methods: PPO, MAPPO, MA2C and MADDPG.
- Fresh paired seeds: 1211, 1212 and 1213.
- 50 training episodes and one final test per run.
- 7200 world steps per episode and final test at 0.5 s per step, corresponding to
  3600 simulation seconds; 20 world steps (10 s) per decision.
- Three methods use their repository-native model hyperparameters. MADDPG receives
  an explicit `update_interval: 1024`, matching the class default intent and the
  rollout interval used by MAPPO/MA2C; its shipped config omitted this field and
  otherwise inherited `buffer_size: 10000`, which prevented finite-budget updates.
- Native resolved model names are preserved so the trainer executes 16-agent
  linking. Unique command aliases isolate outputs.
- Maximum six workers, justified by linked-smoke measurements below the WSL memory
  cap. This concurrency is frozen before launch.
- Repaired S4 synthetic spatially heterogeneous route, demand scale 1.0, fixed OD,
  departures and route paths. Only signal phases are actions.
- Native `scheme_a` reward, no behavior state/reward/gate/graph/confidence and no
  rerouting, route guidance or dynamic assignment.

## Metrics and screen gate

Rank only common read-only queue and dimensionless delay, both lower better. Reward
is excluded. Report mean, sample standard deviation and paired-seed differences.
Travel time, throughput, collisions and train/final-test teleports are mandatory
cost and safety diagnostics.

A candidate may advance to independent 200-episode confirmation only when it:

1. passes every engineering/hash/interface check for all three seeds;
2. has lower mean queue and lower mean dimensionless delay than PPO;
3. beats PPO on both metrics in at least two of three paired seeds;
4. has no more than 1% mean travel-time degradation or throughput loss; and
5. has zero collisions and no greater total final-test teleport count than PPO.

If metrics trade off, report a Pareto result and do not force a champion. The
descriptive balanced ratio is the mean of queue/PPO and delay/PPO ratios and cannot
replace the two primary gates. The 10% target is not an optimization constraint
and is tested only in independent confirmation.

## Failure and next step

Retain every seed and log. Engineering failure permits local recovery only; method
failure does not permit changing reward/action/route or repeating selected seeds.
If no candidate passes, PPO remains the reproduced comparator, explicitly without
a claim of global optimality. Any screen leader requires fresh seeds 1221–1223 and
200 episodes before final baseline nomination.

