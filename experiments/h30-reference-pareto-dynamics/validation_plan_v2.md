# H30 validation plan v2: joint-action support, before any traffic

Date2026-10-06. This supersedes only the H30C intervention schedule and support
definition of validation_plan_v1.md, preserving that document and its hash.
No H30 traffic has run and no training/holdout result informed this amendment.
All seeds, causal10s labels, fixed environment, metrics, coefficient counts,
lambda, quantile, predictive/action/control gates and stop rules remain fixed.
The software-only prototype registration is unchanged; no live run is yet
authorized. A concrete pre-data harness registration must bind v1 PLUS v2 and
the metric/source clarification in the architecture report before fresh smoke.

## Design review finding

Training only single-node interventions while searching multi-node joint plans
would be unsupported extrapolation. A network-wide outcome target does not
solve the support problem. Do not assume a single-node model identifies
simultaneous upstream/downstream interactions or deploy a sum of local gains.

## Fixed paired collection schedule

At each10s source snapshot use one reference branch and two candidate branches.
Each starts from the EXACT same saved engine/RNG/world/observer state and fixed
departures. Candidate cardinality cycles over [1,2,4,8,16] with source snapshot
index modulo5; candidate2 uses the next cardinality in that list. Node subsets
are deterministic cyclic shifts of the native registered16-node ordering.
Selected nodes change their reference phase by1+((snapshot_index+node_index)
modulo3), modulo4. Nonselected nodes retain reference phase. Branches last10s
including strict yellow, then are discarded as OFFLINE LABELS, never read by
online control. An additional identical-reference branch is required at the
initial, middle and final source snapshot of every seed for replay equality.
Record every chosen vector and all16 observed outcomes, not just changed nodes.
No branch is dropped because its metric or safety outcome is unfavorable.

Snapshots belong to an unchanged neutral N-MPC trajectory; branch outcomes
must not change that source trajectory. Count every simulated branch tick in
budget and retain raw tick records, restoration hashes and all failures.
Every seed reports the number of source windows and paired branches, not
pretending correlated branches are independent experimental seeds.

## Search support before intervention

Support verification is initially FALSE. A future live predictor may enable a
joint proposal only after its phase-transition pattern, changed-node cardinality,
traffic-density range and downstream-capacity range are represented in training
and their fresh heldout predictive coverage has passed. No implementation may
replace this with a global sample-count flag. Intermediate cardinalities3,5-7,
9-15 in a coordinate sweep are not implicitly covered by powers-of-two data;
their candidates must abstain unless separately registered support data exist.
The initial search therefore uses cardinalities exactly [1,2,4,8,16] only;
two complete sweeps can still supply candidates, but unsupported prefixes do
not update a plan. The final combined vector must itself pass the same audit.

Aggregate holdout improvement must not hide degradation in represented
cardinality or density strata: report every stratum, and a failing stratum
disables the corresponding candidate support rather than tuning a coefficient.
No new collection is triggered just to fill a disappointing heldout regime.
If acceptance remains a no-op or never validates multi-node proposals, stop
and report that the proposed coordinated mechanism is unestablished.

This amendment is a methodological correction before data, not evidence that
the model can identify joint effects, produce safe phases or meet dual10%.
