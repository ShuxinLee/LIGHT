# B23 expanded learned-baseline compatibility smoke v1

Frozen before execution on 2026-09-16. This stage is an engineering gate and
does not authorize efficacy ranking.

## Falsifiable hypothesis

The repository-native MAPPO, MA2C and MADDPG implementations can train on the
repaired Changsha S4 scenario without changing its four-phase signal action
space, native `scheme_a` reward path, OD, departure times or route paths. Each
candidate must perform real optimizer updates and produce finite common final
test metrics.

## Frozen scope

- Candidates: MAPPO, MA2C and MADDPG. PPO remains the later matched comparator.
- Seed 1201; one 1200 s training episode and one 1200 s final test.
- 0.5 s SUMO tick, 20 s decision interval, strict 3 s yellow.
- Smoke-only batch size and rollout/update interval: 32.
- Repaired S4 synthetic spatially heterogeneous route input, demand scale 1.0.
- Fixed OD, departure times and route paths; signal phases are the only actions.
- Behavior state/reward/gate/graph/confidence and all route-control functions off.
- Maximum three parallel processes. Each run has an isolated config, SUMO config,
  output directory and log.

CoLight is not included because the active environment lacks `torch_scatter` and
`torch_geometric`. FRAP/MPLight remain deferred pending a movement-to-phase audit;
their existing eight-phase example mappings cannot be copied to this four-phase
network. SAC remains deferred because its repository implementation changes the
reward scale internally and has no reproducible project config.

## Pass gates

For each candidate: zero process error; 16 controlled intersections with exactly
four actions each; at least one optimizer step and at least one changed parameter;
2400 world steps across training and final test; finite queue, dimensionless
speed-loss delay, travel time and throughput from the common read-only evaluator;
zero collision and teleport events; no forbidden route-control setting; unchanged
network, route, protocol and code hashes; and a final metric line in the log.

Any failure is retained as evidence. It can trigger only a local engineering
audit, not altered reward/action/route semantics or a claim of method failure.

## Advancement rule

Smoke results cannot rank algorithms. Every passing candidate advances to a
separately frozen 50-episode paired screen against PPO on fresh seeds. A candidate
that fails only the zero-teleport smoke gate may be diagnosed, but cannot enter
the efficacy screen until the safety condition is resolved without changing the
frozen traffic input.

