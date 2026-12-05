# B24 minimal phase-aligned behavior residual on PPO

Frozen before implementation and runtime output on 2026-09-16.

## Falsifiable question

Does current, phase-aligned Calm/Neutral/Aggressive vehicle composition add useful
action information to the reproduced PPO comparator when the PPO objective,
critic, reward, actions, traffic demand, departures and route paths are unchanged?

This is a controlled upper-bound test because the candidate reads current SUMO
vehicle types on incoming lanes. It is not a claim that these labels are directly
available in deployment.

## Minimal intervention

- Baseline: repository PPO from the completed B23 screen.
- Candidate: the exact local PPO actor and critic plus one actor-only residual.
- For each of four phase actions, a read-only provider returns the current Calm,
  Neutral and Aggressive counts divided by 20 plus an observed/presence flag.
- The same width-16 MLP is applied to every phase row and emits one residual logit
  per action. Its output layer is initialized to zero, so candidate and baseline
  policies are exactly equal before learning.
- The critic reads only the original PPO control state. PPO clipped loss, GAE,
  optimizer settings, reward and action space are unchanged.
- No graph, recurrence, centralized critic, routing, guidance or behavior reward.

## Entry smoke

- Paired seed 1230, PPO and candidate.
- One training episode and one final test, each 1200 world steps at 0.5 s; decision
  interval 20 world steps. Smoke-only update interval 32 ensures a real update.
- Run sequentially. Require 16 intersections with four actions, finite metrics,
  nonzero optimizer steps and changed parameters for both methods, unchanged input
  hashes, fixed-route signal-only flags, zero collisions, reconciled behavior
  counts, all three labels observed, action-nonconstant behavior at at least 12
  intersections, and nonzero learned residual weights.
- Smoke metrics are wiring evidence only and cannot rank methods.

## Paired screen if the entry smoke passes

- Seeds 1231, 1232 and 1233; 50 episodes; 7200 world steps per episode and final
  test; at most six workers.
- Rank common queue and common dimensionless speed-loss delay, lower better.
  Reward is excluded. Report paired wins, travel time, throughput, collisions and
  teleport starts.
- Advance only if candidate mean queue and delay are both lower than PPO, paired
  wins are at least 2/3 for both metrics, mean travel-time degradation and
  throughput loss are each at most 1%, collisions are zero, final-test teleports
  are no worse than PPO, and mechanism diagnostics pass in all seeds.
- The 10% queue-and-delay target is reported, not optimized or guaranteed.

Any screen pass requires untouched seeds 1241-1243 and 200 episodes for independent
confirmation. Failure stops this candidate without seed replacement or retuning.
