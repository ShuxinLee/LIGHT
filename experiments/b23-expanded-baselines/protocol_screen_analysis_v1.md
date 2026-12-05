# B23 expanded learned-baseline screen analysis v1

Frozen on 2026-09-16 while all first-wave runs were at episode 1/50 and before
any final-test result existed. This protocol does not alter training.

## Inputs and integrity

- Read only the 12 runs registered in `screen_v1/registration.json`.
- Require PPO, MAPPO, MA2C and MADDPG at seeds 1211, 1212 and 1213.
- Require every run to be `COMPLETED`, pass its engineering checks, retain finite
  queue, dimensionless delay, travel time and throughput, and retain all seeds.
- Reject analysis when registered input/code hashes drift or harmful log patterns
  are present. Do not replace or exclude a seed.

## Frozen comparisons

Queue and dimensionless speed-loss delay are the two primary metrics; lower is
better. Reward is excluded. Travel time, throughput, collisions and teleport
starts are guardrails. For every candidate versus paired PPO, report mean and
sample standard deviation, paired differences, paired win counts and percentage
changes.

A candidate advances only if all three runs pass engineering checks, both mean
primary metrics are lower than PPO, both paired win counts are at least 2/3,
mean travel-time degradation and throughput loss are each at most 1%, collisions
are zero through the engineering gate, and total final-test teleports are no
greater than PPO. The dual 10% improvement target is reported but does not change
the screen gate.

If methods trade off on queue and delay, preserve the Pareto set and do not force
a champion. Any advanced method still requires fresh seeds 1221-1223 and a
200-episode independent confirmation. If none advances, retain PPO as the current
reproduced comparator without claiming global optimality.
