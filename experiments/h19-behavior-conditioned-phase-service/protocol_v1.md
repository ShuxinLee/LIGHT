# H19 Frozen Protocol: Behavior-Conditioned Phase Service PPO

## Status

- Registered before H19 implementation and simulation.
- Hypothesis: current phase-aligned driving-style composition adds action-selection
  information beyond phase vehicle volume and stopped-vehicle volume.
- This is a falsifiable candidate, not a claim of a 10% improvement.

## Frozen boundaries

- Network: `changsha4x4_behavior_spatially_heterogeneous`.
- Fixed OD, departures, demand, route IDs, and route edge sequences.
- Signal-phase selection is the only agent action.
- Scheme-A reward and PPO clipped objective are unchanged.
- Route guidance, rerouting, dynamic assignment, and behavior reward are disabled.
- Strict physical-time signal transition executor: 0.5 s simulation step,
  3.0 s generated yellow, 10 s decision interval.

## Candidate

For each available signal action, construct the current phase-service vector

`z = [vehicle_count, stopped_count, p_calm, p_neutral, p_aggressive, entropy, observed]`.

Counts are normalized by the frozen scale 20. Entropy is normalized by
`log(3)`. The H4 actor logits receive a shared action-wise residual
`0.25 * tanh(MLP(z))`. The residual output layer is initialized to exact zero.
The critic receives only the original H4 control observation.

## Required controls

1. `Shared-PPO-LC`: original H4 baseline.
2. `PhaseService-PPO`: identical residual architecture; behavior shares and
   entropy are zeroed while traffic count fields remain.
3. `BCPS-PPO`: aligned current phase behavior composition.
4. `BCPS-PPO-Shuffled`: same snapshot and traffic counts, with behavior
   composition cyclically permuted across actions.

No conclusion about behavior information is permitted from candidate-versus-H4
alone. BCPS-PPO must also exceed both capacity-matched controls.

## Execution gates

### Gate 1: static and unit tests

- Exact initial actor logits and critic values versus H4.
- Nonzero gradient path through the zero-initialized residual output.
- Current-step, read-only simulator queries only.
- Finite features, valid proportions, and entropy bounds.
- Fixed-route and signal-only configuration audit.

### Gate 2: smoke

- Four methods, seed 461, 1 episode, 300 simulator steps, sequential execution.
- All runs complete with no traceback, TypeError, CUDA/OOM, shape, phase, action,
  reward, behavior-data, or routing error.
- Vehicle type and phase-service diagnostics must be nonconstant for BCPS-PPO.
- Shuffled behavior must differ from aligned behavior on observed multi-action
  snapshots while preserving per-snapshot behavior marginals.
- Strict yellow/collision/teleport telemetry must pass the repaired-environment
  safety rules before screening is authorized.

### Gate 3: paired screen

- Seeds 461, 462, 463; 50 episodes; 7200 train and test steps; max parallel 2.
- All four methods use matched seeds and the same frozen environment.
- Primary endpoint: final-test average queue length, lower is better.
- Secondary endpoints: final-test travel time and delay lower, throughput higher.
- Reward is not a cross-method ranking metric.
- Advancement requires aligned BCPS-PPO to win at least 2/3 paired seeds against
  each of H4, PhaseService-PPO, and shuffled BCPS-PPO, with positive mean queue
  improvement and no mean degradation above 1% in travel time or delay or below
  -1% in throughput.
- The aspirational 10% effect is reported but is not a selection objective.

## Confirmation lock

No 200-episode confirmation is authorized by this registration. Confirmation
requires a complete screening decision and a separately frozen untouched-seed
protocol. Failed and negative runs are retained. Seeds, thresholds, endpoint
direction, and controls cannot be changed after results are inspected.
