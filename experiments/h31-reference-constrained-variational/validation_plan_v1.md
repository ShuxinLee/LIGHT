# H31 Bounded Prospective Validation

This is a plan, NOT an actual runtime registration. Concrete harness/config/
input/library hashes, budgets, statuses, commands and safety/stop rules must
be frozen separately before each traffic stage. All stages below are currently
unauthorized. No old holdout, H29 confirmation/formal or H30 data is reused.

## H31B: Live Mapping, Teacher Trajectories and Real Update Smoke

First implement current feature mapping, unchanged neutral N-MPC demonstrator,
per-tick metric/cost logging, native mean20tick reward and whole-episode reset.
No SUMO save/load/branch/oracle. Compare identical-start full runs only, not
per-state counterfactuals or claims of common random numbers after policies differ.
Max2workers, or one for the smoke. New traffic smoke seed31100/300s.
Do not train on H29 or H30 partial ticks. Uninterrupted reference collection
seeds31101/31102,1800s each, only after the short smoke passes. Student smoke
seed31103/300s uses training-only teacher data; no pretense that imitation itself
certifies safety. Freeze clipping/scales and cost budgets from teacher training
data BEFORE any selection endpoint. Native actor and critic budgets audited.

No random-action warmup. Pre-register the exact data-collection policy and its
native four-action support; teacher softmax/imitation errors can still cause
unsafe actions, requiring immediate stop and preserved records. Missing action
coverage must be reported; it cannot be repaired by optimistic critic guesses.

## H31C: Matched Short Screen

Only after engineering PASS, register train31201-31203 / test31301-31303,
50episodes x1800s plus one1800s frozen test. Include native PPO, MaxPressure,
neutral N-MPC, R-CVPO, BH-R-CVPO and same-capacity label permutation. All learned
arms have matched total environment/optimization budget including teacher
collection, BC and safety validation; native PPO settings/rollout are not reduced
to favor the new candidate. Account teacher/shared-data cost explicitly.
State-space support, costs, eta/dual/KL, critic/M-step settings fixed in advance.

Select the strongest SAFETY-qualified external baseline by queue/delay mean
rank with fixed travel-time/throughput tie rules. Do not compare only to unsafe
PPO or transfer the preceding screen's ranking to a changed environment.

R-CVPO screen: paired percentage mean queue AND delay gain>=2%, each positive
on>=2of3seeds, TT degradation<=5%, throughput loss<=3%. BH additionally requires
queue AND delay incremental gains>=1% over matched R-CVPO and permutation,
with>=2of3positive per metric. All arms keep zero collision/teleport/illegal/
short-yellow/route/type errors. Safety excludes an entire arm, not chosen seeds.
If R passes but BH fails, report a non-behavior benefit only and close BH;
do not relabel the backbone as behavior-aware efficacy.

## Fresh Confirmation / Formal

Screen PASS only authorizes a new unchanged-setting registration for confirmation
train31401-31403 / test31501-31503. It does not authorize tuning those tests.
Confirmation PASS may authorize formal train31601-31605 / test31701-31705,
200episodes x3600s with same-budget external controls. Formal seeds remain
unread until authorized, never used for hypothesis selection.

Final acceptance: queue AND current dimensionless delay paired mean improvement
>=10% relative to the strongest safety-qualified same-budget baseline, both
positive on>=4of5seeds; BH increment over neutral/permutation, safety, TT/flow,
unfinished trips and cross-seed uncertainty independently audited. n=5 is
limited; do not claim significance without an appropriate specified test.
10% is an acceptance threshold, not a target for fabricated or selected results.

## Mandatory Bounded Stop

Failing safety, necessary engineering, support or method gates closes that
registered candidate. Preserve all seeds/logs/exclusions. No retries merely to
complete an already-disqualified candidate, no label fabrication, threshold
changes, endless architecture scans or adding complexity without evidence.
No final/optimal/publication-ready algorithm is promised. No Word/PDF.
