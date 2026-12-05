# B22 Shared-PPO-LC bounded safety rescue and confirmation v1

Frozen after the complete 50-episode screen, offline safety audit, exact diagnostic
replay and explicit warning-cause analysis, and before any confirmation run.

## Evidence and hypothesis

In screening seeds 1111-1113, Shared-PPO-LC reduced mean common queue by 20.55% and
dimensionless delay by 8.85% relative to PPO, with favorable travel time and
throughput. It was not eligible because each test had 3-7 reproducible left-turn
yield-timeout teleport starts. The bounded hypothesis is that a 200-episode budget
on fresh seeds improves the learned signal schedule enough to retain the efficacy
trend while eliminating final-test teleports.

## Registered experiment

- Methods: PPO and Shared-PPO-LC only.
- Fresh seeds: 1121, 1122 and 1123. They are not tuning seeds.
- Six runs total; 200 episodes x 3600 simulation seconds, then one 3600-second test.
- Maximum three workers. No sidecars or extra seeds.
- Final checkpoint only; no best-episode selection, warm start or screen checkpoint.
- Same repaired network, demand scale 1.0, OD, departures, route paths and vTypes.
- Same 0.5-second tick, 10-second action interval, four signal actions and strict
  three-second yellow.
- Behavior state/reward, rerouting, route guidance, dynamic assignment, graph and
  confidence modules remain disabled. Reward and action definitions are unchanged.
- Evaluation uses common queue and dimensionless delay; reward is excluded.

## Engineering and safety gates

Every run must complete the exact budget, update parameters, preserve registered
hashes, produce 360 common decision samples and 5760 intersection samples, retain
the 16x4 action shape, only-signal-control flags and zero collisions. No seed may be
deleted or replaced.

Shared-PPO-LC passes the safety rescue only if all three fresh final tests have zero
teleport starts. PPO teleport counts are reported as comparator diagnostics but do
not waive the candidate's zero-event requirement.

## Confirmation decision

Shared-PPO-LC is confirmed as the strongest eligible baseline only if:

1. all three Shared-PPO-LC runs pass engineering and zero-teleport safety;
2. its mean queue and mean delay are both lower than PPO;
3. paired queue and paired delay each improve in at least two of three seeds;
4. mean travel-time degradation and mean throughput loss versus PPO are each no
   greater than 1%.

The queue and delay effects are reported exactly; 10% is not forced. If any gate
fails, stop this rescue branch and report that no safety-confirmed strongest learned
baseline was found under the current protocol. Do not retune seeds 1121-1123.
