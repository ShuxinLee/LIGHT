# H33 Validation Roadmap: No Traffic Authorization

## B. Actual Source Semantics and Preupdate Safety

First implement and test read-only actual movement/current vehicle attribution,
uppercase-G vs permissive mapping, receiver occupancy and per-vehicle stopped
duration clocks. A verified crossing must be tied to current/previous movement
observations, not a vehicle disappearing/teleporting or a green indication.
Zero-source ambiguity is required for governor-critical clocks; freeze a specific
source audit gate BEFORE traffic. Keep complete raw safety warning/reason text.
Original simulator dynamics/teleport timeout/OD/departures/routes/types unchanged.

Register actual harness/input/library/init hashes, fresh33101, one1800s untrained
SD-governed trajectory and unique WSL-local output, max1. Native reward20ticks,
actual stopped queue and signed delay audited independently. Stop first native
collision/teleport/illegal/short-yellow/route/type error or governor infeasibility,
retaining offending tick. No checkpoint or stageAfixture used for fit.
Preupdate failure closes initialization only, not a trained-behavior refutation.

## C. Genuine Update Interface

Only after B PASS, separately preregister33102native-governed/SD/BH/permutation
and the exact total budget. Six1800s episodes plus300s eval are a proposed
1024round/56residual exercise, not current authorization. Log EVERY support mask
and executed masked probability; same frozen mask in each training row.
Native raw comparator must not be substituted by governed PPO without disclosure.
Expected policy gradient zero on singleton rows; count trainable actor rows,
forced decisions, real parameter changes and64minibatch steps honestly.
Full actual updates, target/reset arithmetic and safety PASS required.
Final20% singleton fraction>80% closes direction as too little policy authority;
do not relax deadline/occupancy or artificially count actor commits.

## D. Paired Bounded Control and Behavior Screen

Only after B/C PASS, preregister three paired train33201-03/test33301-03 seeds.
Include raw native PPO, MP, FixedTime, physical-governed native PPO, SD-PPO,
BH-SD-PPO and same-capacity current-label permutation. All16/fixed native controls.
Teacher cost0; count all telemetry/guard/optimizer/environment work, wall time
and CPU time, not just episodes. Freeze exact equal environment and comparable
optimization/tuning budgets before50ep, retain every run. If no safety-qualified
baseline exists, no10% comparison can pass.

Main metrics: mean16incoming stopped SUM(speed<.1), signed dimensionless
lane-road-node speed loss. Preserve negative delay, censoring and completed-only
TT scope. Baseline mean<=0 or missing metrics cannot pass percentage gates.
Use MEAN OF THREE PAIRED PERCENTAGES, not ratio of grand means.
SD vs strongest eligible baseline: queue/delay each>=2%,each>=2/3positive seeds.
BH vs matchedSD AND permutation: queue/delay each>=1%,each>=2/3positive seeds.
TT degradation<=5%,throughput<=3%,zero registered native safety violations.
Report raw-governor vs governed-SD benefits separately from behavioral increment.
Complete-episode holdout for diagnostic feature value only, not control promotion.

## E/F. Confirmation and Formal

Unchanged fresh33401-03/33501-03 confirmation after D PASS; no feature, coefficient,
window/mask/gate retuning. Only after unchanged confirmation can a separately
frozen200ep formal33601-05/33701-05 be authorized. Final dual10% against strongest
safe matched total-budget baseline, plus BH incremental/safety/cost/uncertainty
audit. This is an acceptance criterion, not a required fabricated result or
global optimality claim. Failed candidate closes; no blind architecture sweep.
