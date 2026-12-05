# B23 trained-policy safety diagnostic v1

Frozen before execution on 2026-09-16 after the compatibility smoke showed that
MAPPO, MA2C and MADDPG update real parameters but all produced final-test teleports
after only one short episode. This diagnostic does not authorize efficacy ranking.

## Hypothesis

With ten complete training episodes under each implementation's native learning
hyperparameters, at least one expanded candidate can execute a 3600-step final
test with zero collisions and zero teleports while retaining the four-phase action
interface. PPO is included at the identical budget as a safety calibrator.

## Frozen design

- Methods: PPO, MAPPO, MA2C and MADDPG.
- Fresh seed 1202; 10 training episodes, 3600 steps per episode, final test 3600.
- Native model hyperparameters from each repository config; no warm start.
- 0.5 s SUMO tick, 10 s decision interval, strict 3 s yellow.
- Same repaired S4 network/route input, demand scale 1.0.
- Fixed OD, departure times and route paths; only signal-phase actions.
- Native `scheme_a` reward path retained; behavior and route-control modules off.
- Three workers maximum, isolated configs/logs/outputs and frozen SHA-256 inputs.

## Gates

Engineering completion requires a zero exit code, 16 by 4 action shape, 39600
world steps, real optimizer updates and parameter changes, finite final metrics,
unchanged frozen inputs and no harmful log pattern. Safety requires zero collision
and zero teleport starts in the final test STEP log. Training-period teleports are
reported separately and do not replace the final-test gate.

No queue/delay ranking is permitted from this ten-episode diagnostic. A candidate
can enter a separately frozen 50-episode paired screen only if all engineering and
final-test safety gates pass. Failures are retained; reward/action/route semantics
must not be modified to rescue a candidate.

