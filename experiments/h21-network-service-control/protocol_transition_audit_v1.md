# H21 offline transition reconciliation v1

Frozen before execution. Read only live_trace_v1 seeds904/905 and registered SUMO
network. No new simulation, no fitting, no heldout selection. One CPU worker,
300s wall budget. Preserve sources; write only a new transition_audit_v1 directory.

Reconstruct each adjacent snapshot transition using network XML connections and
explicit lane-to-edge mapping. Classify same-edge changes separately from confirmed
controlled crossings, ambiguous destinations, disappearance and unresolved changes.
Reconcile reconstructed crossing identities/times and category totals with the
original observer. Snapshot0.0 is absent: exclude interval[0,.5] explicitly; do not
invent its state. Compare total counts only if first snapshot contains no vehicles
and no crossing was logged in that first interval; otherwise mark scope mismatch.

Gate:1200snapshots,1199adjacent intervals each0.5s, zero collision/teleport, exact
crossing multiset reconciliation, original unknown count equals reconstructed
same-edge+unresolved, and unresolved/ambiguous/disappearance counts all zero.
Report green-at-both-endpoints counts only as observed signal exposure, never
saturation eligibility. Movement-specific demand and receiving availability throughout
interval are not established by vehicle presence alone. No saturation labels.

If reconciliation passes, next preregister a realized movement-discharge predictor
with explicit traffic constraints and matched history ablation, not an unobservable
latent capacity target. First audit causal feature coverage and independently split
engineering/train/test trajectories; current two seeds are engineering only.
If gate fails, investigate only discrepant records; do not recollect full batch.
