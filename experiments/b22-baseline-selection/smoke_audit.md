# B22 baseline readiness audit

No strongest baseline is established. H21 module development is suspended.
Candidate configurations: FixedTime, MaxPressure, SOTL, DQN, PressLight,
PPO, PPO-LC and shared PPO-LC. These are eight configurations, not eight
independent algorithm families. All use the repaired S4 synthetic scenario.

## Executed evidence

Seed1101; two workers. Learned runs: one600s training episode plus600s test.
Rules:600s test only. These are interface/update tests, not efficacy evidence.

|Candidate|Original process|Optimizer calls|Parameter changes|Teleport starts|Collisions|
|---|---|---:|---|---:|---:|
|FixedTime|completed|0|not applicable|0|0|
|MaxPressure|completed|0|not applicable|0|0|
|SOTL|failed checkpoint interface|0|not applicable|0|0|
|DQN|completed|448|yes|41|0|
|PressLight|completed|448|yes|45|0|
|PPO|completed|256|yes|53|0|
|PPO-LC|completed|256|yes|48|0|
|Shared PPO-LC|completed|136|yes|33|0|

Teleport totals include training and testing; do not label them test-only.
All five learned candidates fail the registered zero-teleport smoke safety gate.
This does not establish that a trained candidate will fail. Original logs remain.
SOTL isolated checkpoint-free adapter recovery passed; no signal rule was changed.
Sources: outputs/behavior_signal_summary/b22_baselines/smoke_v1/decision.json
and outputs/behavior_signal_summary/b22_baselines/sotl_recovery_v1/decision.json.

## Comparability blocker

FixedTime/MaxPressure/SOTL sum lane_delay values. RLAgent, DQN and PressLight
average within incoming roads then across roads. These native delay logs cannot
be ranked together. Delay is dimensionless speed loss, not seconds per vehicle.
Do not repair old results by dividing by an assumed constant lane count.

scripts/b22_common_evaluation.py provides independent read-only lane aggregation:
queue=sum incoming stopped counts; delay=mean of incoming-road lane means.
Its five unit tests pass, including unequal road sizes and missing/nonfinite data.
It is NOT YET integrated into a live comparison. No algorithm/reward was edited.
Future evaluation must retain native metrics and log the common metrics at
identical decision boundaries for every candidate, averaged over intersections
and time. Preserve native reward differences as complete-method comparisons.

## Next execution gate

Integrate and live-test common evaluator. Separately preregister a bounded
learning-readiness stage that reports training and test teleport events separately;
do not retroactively relax smoke_v1. Freeze matched budgets and independent seeds
before efficacy screening. Do not choose winners from one-episode smoke.

No training/controller/SUMO process was present in the final WSL process query.
The historical dbh-drl automation update failed because the automation is missing;
no new automation was created and unattended follow-up is not confirmed active.
