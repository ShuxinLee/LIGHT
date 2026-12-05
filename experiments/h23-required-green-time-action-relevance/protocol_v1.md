# H23 required-green-time action-relevance protocol

Registered after H22 passed its mechanism and untouched-replication gates and
before H23 implementation, simulation, or result inspection.

## Falsifiable hypothesis

At fresh matched network states, adding a parameter-free rank of expected
behavior-dependent green time to the unchanged PPO phase ranking changes enough
all-intersection actions to reduce both network stopped count and the current
dimensionless lane speed-loss delay over a 120 s counterfactual horizon.

## Scope and fixed boundaries

- H23 is an action-relevance test, not policy training and not a new neural model.
- Use the completed B22 PPO 200-episode checkpoints 1121, 1122, and 1123.
- Use fresh simulator seeds 1501, 1502, and 1503. These seeds become retired from
  proposal, tuning, and model selection after this registered execution.
- Use the controlled-synthetic `balanced_high_entropy` vType assignment with
  fixed OD, departures, vehicle IDs, route edges, demand scale 1.0, and the
  repaired Changsha 4x4 network.
- Keep the 0.5 s production simulation step, 20 s decision interval, 3 s strict
  yellow, existing reward, and existing four-phase action space.
- Signal control only. No rerouting, route guidance, dynamic assignment,
  behavior reward, checkpoint update, or policy update is allowed.
- Synthetic vTypes are controlled sensitivity profiles, not field-calibrated
  vehicle parameters.

## Frozen service-time representation

The service constants are frozen from H22 mechanism seeds 1401 and 1402 only;
untouched replication seed 1403 confirms the ordering but is not used to select
or tune them:

| vType | Startup loss (s) | Saturation headway (s) |
|---|---:|---:|
| behavior_calm | 1.0 | 3.0 |
| behavior_neutral | 0.9 | 2.6 |
| behavior_aggressive | 0.8 | 2.4 |

At each incoming lane, retain every stopped vehicle within 80 m of the stop line
using speed below 0.1 m/s, ordered from the stop line upstream. For a nonempty
lane with ordered types `v_1, ..., v_q`, define required green time as

`R_lane = startup(v_1) + sum_{j=2..q} headway(v_j)`.

The required-green-time score of a phase is the sum of `R_lane` over all incoming
lanes served by that phase. Empty lanes contribute zero. Unsupported vTypes fail
closed. No depth truncation, learned coefficient, downstream proxy, or result-
dependent normalization is permitted.

## Frozen action fusion

For each intersection, rank the unchanged PPO logits and the four phase required-
green-time scores independently from best to worst. Convert each stable rank to
the integer Borda score `n-1-rank`, add the two scores with equal weight, and
choose the largest sum. Ties are resolved by the larger unchanged PPO logit and
then the lowest phase index. The comparator is the unchanged PPO argmax.

This equal-rank fusion has no tunable coefficient. It deliberately keeps the PPO
policy as one half of the decision and tests whether the measured physical
service demand adds action value without redesigning PPO.

## Paired counterfactual design

- Pair checkpoints 1121/1122/1123 with simulator seeds 1501/1502/1503.
- Registered decision times: 600, 900, 1200, 1500, and 1800 s.
- At each time, branch from an identical simulator/RNG/checkpoint state.
- Baseline applies the PPO joint action; candidate applies the fused joint action.
- Hold the selected joint action for one normal 20 s decision interval; afterward
  both branches use unchanged PPO for the remainder of the 120 s horizon.
- Expected matrix: 3 seeds x 5 times x 2 branches = 30 branch runs.
- Preserve changed and unchanged pairs. Never remove a seed or pair.

## Primary outcomes and guardrails

Primary paired outcomes are mean network stopped count and mean dimensionless
lane speed-loss delay over 120 s. Throughput is a guardrail/descriptive outcome;
short-horizon travel time is descriptive only. Reward is not ranked.

Integrity requires identical pre-action state hashes, checkpoint hashes, vehicle
IDs/types/routes/departures, 240 samples per branch, fixed boundaries, valid
three-second yellow transitions, and zero route mismatches. Candidate collisions
and teleport starts must not exceed the matched baseline.

## Frozen promotion and termination gate

H23 passes only if all integrity and safety checks pass and all conditions hold:

1. at least 10/15 pairs change one or more intersection actions;
2. median changed intersections among all 15 pairs is at least four;
3. global queue and delay improvements are each at least 2%;
4. at least 2/3 seeds improve both queue and delay;
5. paired median improvement is positive for both metrics; and
6. candidate throughput is not lower in more than one seed.

The final independent benchmark of 10% improvement in both queue and delay is
reported descriptively and is not a tuning objective. Passing authorizes only a
separately registered behavior-neutral ablation and paired PPO implementation
smoke. Failing closes this required-green-time fusion without training.

## Resource and execution rule

Compile and focused unit tests must pass first. Run one engineering smoke on seed
1499 at 600 s with a 20 s horizon. Only after smoke integrity passes may the 30
registered branches run, with at most three workers after checking real WSL memory,
GPU memory, and duplicate processes. Preserve every engineering and scientific
failure in immutable output directories.
