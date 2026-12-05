# H35 v1 frozen bounded prediction protocol

## Hypothesis and seeds

Individual style information provides incremental, generalizable10s arrival/
start/release prediction beyond identical currently observable physical features.
This is a predictive hypothesis, not yet a closed-loop efficiency claim.

Source software seed35199 (not traffic). Smoke35100/300s. Only after smoke raw/
hash/formula/safety audit PASS: collect training35101/35102 each1800s and
calibration35103/1800s, at most2workers. Fit once on training only, calculate
diagnostic90% residual bounds on calibration only, freeze fitted model SHA before
collecting holdout35201/35202 each1800s. No tuning on holdout, old data or old
reserved formal seeds. Keep all failures and original logs. No rerun failed seed.
Closed-loop35301-03 and any confirmation/formal are PLAN_ONLY, not authorized.

## Frozen observation and label semantics

At native decision boundary, initially visible incoming vehicles within200m,
current firstTLS intent validated against immutable source controlled links.
Physical inputs: current distance/speed/acceleration/limit, current leader gap/
speed and availability, queued cars ahead in lane, receiver occupancy/count,
movement queue, current phase character/age, committed next phase character/
switch/delay. NO type parameter lookup, future traffic, future route, ID/node/time
as model feature. Labels and IDs/node/movement/time are bookkeeping only.
Behavior one-hot(3), physical arm zero(3); missing behavior exact neutral fallback.
Permutation shuffles only CURRENT known labels within(node,decision), preserving
multiset/missing positions; deterministic seed35104 plus observation-key hash.
Vehicle IDs may order/hash samples but never enter predictor input.

Window exactly10s/20ticks, independent of actual green end/success. Arrival means
<=20m on the initial incoming edge, initially>20m. Start means speed>=0.5m/s,
initial speed<0.1. Release requires actual observed incoming-to-original-via.
Each eligible target gets event0/1 and restricted time min(event_time,10). True
censored/nonrealized/missing windows stay explicit. Unsafe partial final window
is retained but not turned into a complete label. No successful-only ETA fit.

## Fixed estimator and accounting

scikit-learn HistGradientBoostingRegressor, squared_error, max_iter80,
learning_rate0.05, max_leaf_nodes8, max_depth3, min_samples_leaf100,
l2_regularization1.0, max_bins64, early_stoppingFalse, random_state35199.
For each target fit indicator and restricted time, physical/BH/permutation arms:
6models per arm,18total. Same settings and physical observation budget, identical
23physical+3style input coordinates. Model input ordering frozen by source tests.
Only eligible rows for that target, max100000train rows selected using SHA of
seed/decision/vehicle, independent of labels/outcomes. Shared eligible rows across
arms. Native simulation exactly18600ticks max including smoke,0RLupdates. All
sampling/fit/calibration/evaluation wall/CPU budgets recorded. CPU1thread perjob,
max2sim workers, eachrun wall<=1800s; source180s, rawaudit900s, fit1800s.
All simulation windows/guard costs count. No branch/oracle simulation.

## Prediction gate (not final10%)

Primary: intended-movement CURRENT-cohort release-count MAE, sum predicted release
probabilities within(node,decision,movement), all192groups/window including empty.
BH versus physical mean of the two heldout percentage improvements>=5%, BOTH
seeds positive; BH must also beat same-capacity permutation on BOTH heldouts.
Release Brier must not worsen on either heldout. False release prediction rate
(predictedp>=0.5 but realizedevent0, denominator all rows) cost<=2percentage points
per heldout relative to physical. Baseline nonpositive error/missing metric cannot
PASS. Compute paired percentage mean, NOT ratio of pooled/grand means.
Report all three target Briers/restricted-time MAE and arrival/start cohorts
without implying those channels improve when they do not. Release gate is fixed;
no posthoc channel/feature/window/coefficient selection. Scalar rows are repeated
vehicles/windows, not independent experimental seed counts(n=2holdouts).
Coverage: training>=100rows and>=5release positives in every node x committed
phase used by evaluation. Every style>=200training rows, complete all16 mapping,
zero missing current intent/mismatch, same labels/geometry/current-source audit.
Uncovered cells explicitly UNSUPPORTED, no extrapolated counterfactual value.
Diagnostic calibration bounds are NOT a physical safety certificate or PASS gate.

PASS authorizes only a NEW registered supported-action value/closed-loop protocol;
not PPO training,200ep,global optimality or final efficiency. FAIL closes this
bounded predictor, records negative evidence, no blind new architecture sweep.
Engineering errors retain original residues and allow evidence-based versioned
local recovery only, no silent overwrite or fullbatch rerun.

## Qualification, preservation and fairness

Freeze actualsource/config/input/library hashes and source/tests/auditor before
traffic, exclusive WSL-local output/controller lock/atomicclaim. Verify original
H34 protected file groups without rerunning old audits; old heldouts remain unread.
Every stage hash-checks inputs and synced outputs, independent recomputation of
phase/tick/current-intent/label/reward/queue/signed-delay/arrival/unfinished counts.
Skip COMPLETED; do not restart active or failed runs. Native collision/teleport/
route/type/illegal/yellow/intent error stops and disqualifies collection; retain
raw offending tick and explicit missing/censored labels, not method efficacy proof.
Queue mean16incoming stopped SUM(speed<.1), original signed lane-road-node delay,
native SchemeA tick/20tick mean, completed-only TT with unfinished accounting.
No reward ranking or invented unavailable metrics. All old exclusions remain.
Quota shared shortremaining<15% defers new work; healthy local work continues.
