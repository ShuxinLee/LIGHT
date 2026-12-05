# Bounded baseline-anchored contrast diagnostic

Registered after ridge_v2 DO_NOT_PROMOTE. That independent pilot is a failure,
not superseded. No re-evaluation on841-843 for selecting this hypothesis.
Training baseline targets are exactly0; additive action-block predictions have
training baseline MAE0.124224 traffic and0.102545 history. This motivates a
structural constraint, not proof it explains the failed action-ranking gate.

Define contrast design phi(s,a)-phi(s,a_baseline). Predict paired cost with
alpha1 ridge, same train-only noncentering scale and no intercept. Baseline
prediction must be exactly0 for any fitted weights. Both traffic/history use
the same contrast construction. No action/reward/simulator changes.

Budget:6 deterministic fits, leave-one-training-seed-out over831/832/833, two
variants. Only existing training rows, no841-843 inputs/outcomes in the CV job.
No alpha tuning, architecture grid or extra fit replicas. Queue-delta MAE and
within-state mean regret, tieslowestactionID. Promote to independent protocol
registration only if history MAE lower overall and history regret lower in at
least2/3 CV folds without any fold deterioration beyond5%mean absolute nonzero
action effect. Zero denominator is inconclusive. Otherwise stop this contrast
candidate. No CV result is independent evidence or policy performance.

Before any new independent simulation, freeze fresh seeds and full comparison
budget in a separate protocol; do not recycle841-843. No training now.
