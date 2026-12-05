# H30 prospective bounded validation plan

Date2026-10-06. Plan only: no live run is authorized by this file. Each stage
requires a concrete source/config/hash registration, complete implementation
and an independently audited previous-stage PASS, not user batch-by-batch approval.
Do not write results into this pre-data plan.

## Fixed environment and quantities

Keep repaired S4 Changsha16 intersections, native4phases/10s decisions/3s yellow,
0.5s ticks, original mixed synthetic route/vTypes, OD/departures, all routepaths
and per-tick SchemeA unchanged. Queue is actual speed<0.1m/s stopped count;
delay is the original dimensionless speed-loss proxy. Both outputs are common
to every arm. C_A is the unchanged20tick-mean negative reward, not a new reward.
Safety requires zero collisions, teleports, illegal/short-yellow/route/type
violations throughout every registered stage. TT<=5% degradation and throughput
<=3% loss remain guardrails; unfinished vehicles and censoring are retained.
Reject an entire unqualified arm; preserve all seeds, errors and exclusions.

## Stage H30B: engineering before data

Reserved fresh seed30100,300s. First audit exact snapshot replay of two reference
branches: engine RNG, simulated time, departure identities/times, routes/types,
phase/transition clock, world detector/history caches and observer state.
Both reference branches must reproduce each other within stated numeric eps
(counts and clocks exact, algebra tolerance1e-6) before ANY intervention labels.
If exact paired state cannot be reconstructed, stop and report infeasibility;
do not quietly substitute differently initialized unpaired trajectories.
No H29 checkpoint, retired seed or reserved earlier formal file may be consumed.

## Stage H30C: one fit and predictive test

Training30101/30102, calibration30103, each1800s; fresh heldout30201/30202 each
1800s. Maximum2workers. At10s source snapshots, a registered round-robin
intersection schedule covers all16 nodes; compare reference and alternative
legal phases over the next fixed10s. Native transition executor implements
every action. Branches generate labels only; no branch output feeds actual
online decisions or a snapshot feature. Future departures are realized by SUMO
under the same fixed input, not inspected by the prediction policy.
All16 nodes contribute observed network outcome for each intervention. Preserve
unchanged-reference controls and crossed movement/receiver outcomes. Initial
features contain current intentions only, not retrospectively executed turns.

Freeze these12common feature definitions before actual collection: current
network queue, current speed-loss delay, current SchemeA cost, changed-node
fraction, effective-green fraction, moving vehicles currently within d<=v*10s,
candidate-served share of those vehicles, affected receiver occupancy ratio,
minimum affected free-space fraction, observed candidate-minus-reference phase
pressure, candidate served queued share, candidate-minus-reference served queue
share. Normalize physical counts using fixed network lane-count/length or the
current total (denominator at least1), never test-fit normalizers. No future
crossing/green-end label may select samples. Detailed lane/phase mapping and
receiver-capacity assumptions still need a concrete collector audit.

Six optional columns: candidate-minus-reference counts of currently served
calm/neutral/aggressive moving vehicles, plus corresponding stopped counts,
divided by current observed total. Unknown or unavailable labels cause exact
neutral inference fallback, not estimated per-vehicle labels from grid shares.
Label source is recorded. Synthetic labels remain privileged controlled inputs.

Fit common ridge once(lambda1), freeze; fit optional residual once(lambda1).
Label-permutation control uses the same extra18coefficients with a deterministic
training-only permutation seed30104, never permuting outcomes or dropping rows.
Fit per-arm absolute residual90th-percentile envelopes on calibration only.
Report finite sample coverage separately; these are not safety certificates.

Required predictive gates: complete causality/accounting/hash/route audit;
at least64eligible records per seed and every source intersection represented;
both heldout seeds show positive error reduction and paired MAE improvement
>=5% for BOTH queue-difference and delay-difference compared with no-style;
BH must beat label-permutation on both; false predicted Pareto-improvement
rate not more than2percentage points above neutral, observed>=90% envelope
coverage on each output; no safety or systematic receiver/phase failure.
Failure closes BH; changing features/radius/seeds/gates after holdout is forbidden.
Prediction PASS is not evidence of control gain.

## Stage H30D: action value then bounded closed-loop control

Fresh action-value seeds30301-30303,1800s. Compare preregistered supplied joint
candidate sets (two complete16node sweeps, max129proposals) against unchanged
reference, using paired10s branches only as offline labels. For actual selected
actions, require queue/delay paired mean improvement>=2%, both positive on>=2/3
seeds, false Pareto-acceptance rate<=5%, exact state/feature/safety audits.
No selection uses outcomes from these seeds. A no-op policy is not promoted:
nonreference acceptance must occur in>=5% of decisions and involve every node
where any candidate passes its support gate; report non-covered nodes.

Only then register a300s closed-loop smoke and bounded1800s screen30401-30403
for reference neutral N-MPC, RPD, BH-RPD and same-capacity label-permutation.
Fresh confirmation30501-30503 freezes all settings. Require external queue and
delay gains>=2% and BH versus RPD gains>=1%, each>=2/3 positive, plus safety and
TT/throughput guards. Add native MP and same-environment same-budget trained PPO
through their own frozen fairness registration before calling any comparator
the strongest. Unsafe arms are retained and excluded, not used as easy targets.

## Stage H30E: independent final test, conditional only

Reserve training30601-30605 and independent tests30701-30705; do not read or use
their results/configs during selection. A separate formal budget/protocol is
mandatory because RPD fits models, not RL episodes. Count all simulator steps
including branches and all optimization/search budgets fairly across learned
competitors;200ep versus cheaper stateless plans is NOT presumed budget parity.
Use five paired per-seed improvement percentages, not ratio of grand means.
Final acceptance: queue and dimensionless delay each>=10% against the strongest
safety-qualified same-budget comparator; BH increment versus RPD independently
positive with uncertainty, no safety failure, TT/throughput guardrails. Otherwise
report NOT_MET. No ten-percent fitting target, unlimited architecture scan,
threshold relaxation, global-optimality claim or automatic manuscript output.

Every stage keeps unique log/output, controller mutex, atomic claim, completed
skip and evidence-first stale recovery. Runtime files should be on an audited
WSL-local workspace to avoid the unproven Windows replace-lock issue; immutable
input/output synchronization needs its own hashed audit, never a silent path
or environment-version change. No duplicate automatic monitor is created.
