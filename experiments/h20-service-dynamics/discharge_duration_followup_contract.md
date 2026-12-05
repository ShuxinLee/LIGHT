# Prospective duration follow-up contract

Motivation from measurement_v1: 4530 multi-vehicle cohorts,3804 fixed-horizon
eligible and106 discharge deficits. Size2/3 counts are constant, while duration
varies within size. Larger cohorts suffer policy-dependent phase censoring.

Next bounded hypothesis: pre-onset behavior/history improves original-cohort
completion-time likelihood conditional on queue size, vehicle positions/speeds,
executed phase and downstream occupancy, compared with matched traffic-only and
within-context shuffled controls. This is observational executed-policy prediction,
not counterfactual green extension or causal behavior benefit.

Before collection/fitting, implement a separately tested label converter. Complete
cohorts use the last original vehicle's crossing interval minus exact onset.
For any phase change, lane change, disappearance or physical exclusion, censor
the entire cohort at the earliest unresolved-loss interval START. Stop using
later crossings as a completion event. Horizon/end censoring must retain observed
exposure. Empty and size1 cohorts are excluded from this new primary target,
but retained in raw data. No complete-case-only fit. Zero-exposure rows counted
separately. Current records do not store every individual censor timestamp:
do not infer an exact earliest time if multiple stages are possible. Audit whether
prospective instrumentation is necessary before allocating new simulation seeds.

Freeze train/test/model seeds, model capacity, history availability controls,
loss, censor diagnostics, compute budget and advancement thresholds in a full
prediction protocol before any new fitting. The seed321 pilot remains excluded
from heldout evidence. Do not tune based on any previously evaluated heldout set.
This contract alone authorizes label-audit implementation, not long training.
