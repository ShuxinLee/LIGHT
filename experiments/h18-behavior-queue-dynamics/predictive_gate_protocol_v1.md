# H18 predictive-validity gate v1

Recorded 2026-09-06 before collecting a common predictive dataset. This is an
AI-selected falsifiable protocol, not a passing result. The existing H18 model
snapshot and all prior seeds/results remain unchanged. This gate does not
authorize a 50ep/200ep control batch.

## Question

Does the SAME H18 queue predictor benefit from aligned current driving-type
information when evaluated on identical held-out state/action/next-queue pairs?
Cross-controller on-policy MSE is not an acceptable substitute.

## Data and split

- Existing spatially heterogeneous controlled synthetic SUMO network and typed
  route from the H18 input hashes; demand=1.0, same OD, departures, paths, vehicle
  profiles, signal actions, yellow times and decision interval as the H18 smoke.
- Six independent fixed-budget data-collection trajectories: train simulation /
  action seeds 401,402,403; held-out simulation/action seeds 411,412,413.
- Each trajectory is one 3600-step simulation, 10-step decision interval, all
  16 signalized intersections, maximum 5760 transitions per trajectory.
  Expected complete dataset: 17280 train and 17280 held-out transitions.
- Collector chooses phases with a seed-controlled uniform categorical behavior-
  blind policy using existing environment phase handling. It performs NO policy
  optimization and does not read types to choose actions. No route or demand edit.
- Store each pre-action aligned H18 phase-feature tensor, its traffic-only copy,
  and its deterministic shuffled-label copy, plus executed action and the actual
  post-step queue/20 target. Query features before step and labels after step.
- Store scenario, simulator seed, action-policy seed, intersection, current/next
  timestamps, phase ordering/topology hash, input hashes, current type counts,
  phase-level perturbation strength and collector code hash. Current inputs and
  future labels must be separate arrays. Do not copy final-test aggregate metrics
  into a transition dataset. Reject unknown types and inconsistent lane counts.
- Split by entire simulator trajectory, never by shuffled transition rows.
  Held-out trajectories may not influence fitting, epoch choice or feature choices.
  No H18 control-screen/confirmation seeds are consumed by this probe.

## Matched predictors

1. Persistence: predict current queue/20 for the next step.
2. Count-only: original H18 predictor, traffic columns unchanged, behavior columns zero.
3. Aligned behavior: original H18 predictor with current phase-aligned type proportions.
4. Shuffled behavior: same predictor and traffic inputs with within-snapshot label permutation.

Use exactly the existing shared 11-32-32-1 predictor and softplus offset in H18.
Three paired initialization seeds 501,502,503; identical initialization per seed
across the three learned variants. Fit each on the same three training traces,
4 epochs, batch 64, Adam lr=0.001, SmoothL1, gradient norm cap 1. Use a fixed
seed-derived training permutation shared across variants. No early stopping,
epoch search, architecture search, test tuning, or discarded initialization.

The probe fits the predictor only; no PPO optimizer or policy-bias KL acceptance
step is used because no controller is being updated. Its result tests predictive
capacity under this data distribution, not the complete online H18 update rule.
Record every fitted variant and initialization, even if the gate fails.

## Checks before scoring

- Six complete trajectories with unique transition keys; no overlap between splits.
- All four phase IDs have training support at every intersection, at least 16
  executed targets per phase/intersection across the training set.
- Traffic features, actions, targets, timestamps and ordering are identical across
  learned variants. Probability sums and observed/empty flags are consistent.
- The label permutation preserves each current intersection-wide type multiset.
  It must alter phase-local composition in at least 10% of observed transitions;
  record this proportion separately in train and held-out. Otherwise the placebo
  is uninformative and the gate is INCONCLUSIVE, never silently replaced.
- Full route/OD/input hashes match the existing H18 baseline setup. No synthetic
  driver parameter is described as a measured calibration.

## Frozen decision rule

Compute chosen-action MSE on each held-out trajectory for each fitted model.
For each variant/trajectory, average the THREE model-seed MSEs, NOT predictions
from an ensemble. The unit for win counts is the held-out simulation seed (n=3),
not the 17280 transitions or nine model/trajectory combinations.

For count-only and shuffled controls separately, compute paired relative MSE
reduction: (control MSE - aligned MSE) / control MSE * 100. Both must satisfy:

1. Mean paired reduction at least 1% across held-out seeds.
2. At least 2/3 held-out seeds have a positive reduction.
3. No individual held-out seed is degraded by more than 5%.

Aligned predictions must also beat persistence in mean paired MSE reduction and
on at least 2/3 held-out seeds. Nonpositive baseline MSE makes percentage-based
comparison nonidentifiable; report INCONCLUSIVE, do not divide by an invented epsilon.

The 1% predictive threshold is a predeclared practical entry threshold selected
by the AI, not statistical evidence or the user's 10% traffic-control target.
Report all MSE/MAE values, per-seed differences, parameter counts and data hashes.
No significance claim is authorized by n=3.

## Consequences

- FAIL: no H18 long control batch under this hypothesis. Retain data, checkpoints
  and negative result. Diagnose prediction identifiability or coupling before a
  separately preregistered revision; do not lower thresholds after seeing scores.
- INCONCLUSIVE: fix a demonstrated data/provenance/perturbation problem and retain
  the failed audit; do not classify it as model effectiveness success or failure.
- PASS: evidence only for incremental prediction on this controlled data. A frozen
  equal-budget four-group control screen is still required, followed by untouched
  confirmation seeds. Ten-percent queue improvement and traffic guardrails remain
  untested. Predictive success alone does not establish driver-behavior control value.

## Implementation status at registration

Collector: NOT_IMPLEMENTED. Common dataset: NOT_COLLECTED. Predictive evaluator:
NOT_IMPLEMENTED. No predictive scores are available. This document reserves a
transparent next step; it must not be cited as executed evidence.
