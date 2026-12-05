# Independent original-cohort duration prediction v1

Frozen before new collection or fitting. Train simulation seeds681,682,683;
heldout simulation seeds691,692,693; model initialization seeds781,782,783.
The seed321 measurement pilot and previous predictive heldouts are excluded.
S4 checkpoint321 frozen for every trajectory;3600seconds,7200 half-second steps,
strict3s yellow, same network/OD/departures/routes/actions/reward as measurement.
Two workers, six trajectories, twelve predictor fits, no policy training.
Verify seed/output uniqueness and register all runtime/input/source hashes before
launch; refuse existing outputs. Do not repeat completed trajectories.

Hypothesis: behavior composition or causal motion history improves original
queued-cohort duration prediction beyond rich traffic features under this fixed
executed policy. Not a causal estimate of extending green or a new policy value.

Primary population: original cohort size>=2, positive exposure or completion
event. Use tested discharge_duration conversion. Retain phase/horizon/end
censors. Unknown earliest individual censor time fails the data gate, rather
than dropping that cohort. Report all exclusion/censor counts by simulation seed
and initial queue size. Phase censoring is policy dependent; survival likelihood
is an observational scoring device, not evidence of independent causal censoring.

Input features, all pre-onset: cohort size; lane count; queue; mean/min/max vehicle
position; mean/max speed; mean acceleration; mean/max downstream occupancy;
history-available fraction; mean history sample count; four executed-action
one-hot entries. These17 common features are shared by every model. Positions
are raw along-lane positions; do not silently reinterpret as stop-line distance.
History samples represent partial front-only records. No outcome/exposure/phase
duration or future state enters predictors or normalization.

Three additional slots yield20 inputs: traffic=zeros; oracle=Calm/Neutral/
Aggressive cohort proportions; shuffled=permuted oracle triples; history=mean
recorded acceleration, its population standard deviation and fraction below
-0.5m/s2 over available pre-onset samples, allzero if absent. Availability is in
the common inputs. Synthetic types are explicitly an upper bound, not calibration.
Shuffle triples within simulation/intersection/300s bin/cohort-size stratum using
seed791, independent of outcomes. Require at least10% changed rows per trajectory;
otherwise label placebo inconclusive, never enlarge strata after looking at scores.

Matched MLP20->32 tanh->2; lognormal interval-mass/right-survival loss from
startup_likelihood.py. Sigma softplus+0.05. Train-only mean/std scaling, std floor
replacement1 for constant features. Adam lr0.001, batch256,20epochs, no tuning,
early stopping or checkpoint selection. Retain every fitted model and scaler.
At least100 completed multi-vehicle events per trajectory, all six original
safety gates PASS, immutable hashes, finite losses and converter audit required.

Average model-initialization scores within each heldout simulator seed first.
Oracle must improve mean NLL>=1% vs traffic AND shuffled, at least2/3 simulator
seeds positive in both contrasts, worst seed degradation<=5%. History must meet
the same directional/mean/worst criteria vs traffic. If baseline NLL<=0, mark
INCONCLUSIVE_SCALE, no alternate post-hoc percentage denominator. Report raw
loss differences and per-seed scores. Three initializations are not nine traffic
replications. Primary failures retained; no threshold adjustment.

A pass permits only separate action-relevance protocol development. No automatic
PPO update, short control screen or200ep authorization. A failure ends this
registered predictive candidate; compare with residual-service evidence without
pooling incompatible labels. Preserve10% queue AND approximate-delay final-control
criterion as untested, unrelated to the1% predictive screening threshold.
