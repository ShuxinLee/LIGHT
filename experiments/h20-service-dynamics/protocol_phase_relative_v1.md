# Final bounded phase-relative training diagnostic

Registered before fitting. Motivation: pooled histories discard phase membership
and120column prior design exceeds12training states. Both previous candidates
remain failed. This is one7column candidate, not a hyperparameter search.

Use831/832/833 only; never inspect841-843 for this test. Current-phase membership
from audited pre300s snapshots/static map, not historic lane identities. Each
phase vector: queue,count,mean_speed,downstream_count,history_available flag,
history_sample_count,mean_acceleration. Empty history => last three zeros.
Traffic comparator has last slotzero, same availability/count. No oracle styles.
Candidate design is phasevector(action)-phasevector(baseline). Both7columns,
no actiononehot or intercept. Identical baseline yields exactlyzero.

Budget6fits: leave-one-training-seed-out, traffic/history, ridgealpha1. Train-only
std scaling without centering; zero std=>1. Target existing300-600s queue mean
delta; no metric changes. Ties select lowest actionID. Report all folds and ranks.
Gate: overall history MAE lower and regret lower in2/3folds, no fold deterioration
above5%mean absolute nonzero actioneffect. Zero denominator=>inconclusive.
Pass authorizes fresh independent protocol only, never a control efficacy claim.
Fail ends this phase-relative candidate; no extra alpha/features/seed search.
Do not run more offline linear variants after failure without a full branch review.
No new simulation or policytraining under this protocol.
