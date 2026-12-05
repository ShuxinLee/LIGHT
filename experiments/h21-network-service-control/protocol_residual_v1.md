# H21 one bounded current-bypass residual predictor

Frozen before collection and fitting. Hypothesis: retaining direct current traffic
access while learning a zero-initialized temporal correction avoids the previous
recurrent-only bottleneck. This mechanism explanation remains unproven.

Fresh trajectories907/908training,909evaluation once;600s each under existing
deterministic S4 checkpoint321. Two capture workers maximum, strict yellow3s,
fixed original paths/OD/departures, demand1. No control interventions or updates.
Prior904/905not read for fitting/evaluation. Trace gate identical live_trace_v1,
plus exact crossing reconstruction over observed adjacent snapshots. Initial0s
scope excluded explicitly; require all other transition checks. Do not rewrite
failed transition_audit_v1.900s per child and source/checkpoint hashes retained.

Dataset construction unchanged realized_prediction_v1: eleven past samples5s,
1s realized crossing target,20.5..598.5s, no action-boundary crossing. Eight traffic
features with fixed scaling. No latent capacity, vType, or exogenous behavior claim.

Both arms: current MLP8->16(tanh)->1 plus GRU8->16 and linear16->1 temporal
correction initialized exactly zero; softplus(sum). Traffic arm repeats current
snapshot11times; history arm uses actual history. Identical parameter count,
initialization912 and minibatch order. Train both end-to-end independently, Adam
.001,batch1024,5epochs,CPU2threads. Two fits only, no retuning/early stopping.
Fit wall budget600s. Save all weights/losses/predictions and hash inputs.

Gate on909: both beat training-mean constant Poisson NLL; history improves both
MAE and NLL by>=2% versus current and positive-target MAE does not worsen.
Report prevalence, prediction mean and correlated row counts, not significance.
If pass: independent additional predictive/rollout validation must be frozen before
control deployment. If fail: stop this candidate and assess the measurement/model
family, not tune909. Queue/delay10%control acceptance remains untested either way.
