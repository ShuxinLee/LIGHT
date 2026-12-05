# H21 residual candidate: DO_NOT_PROMOTE

Fresh capture907/908/909,600s each, all trace gates pass. No collision/teleport,
strict yellow checks pass, frozen inputs unchanged. Child times20.308/20.103/24.376s;
checkpoint/hash preparation is additional wall time. Two workers maximum.
Scoped transition audits pass with initial missing interval explicitly excluded.

Two fits, initialization912,5epochs each;907/908train,909once-only evaluation.
200448training rows and100224evaluation rows across192movements. Correlated rows
are not independent seeds. This is not independent formal control validation.

|Model|MAE|Poisson NLL|Positive-label MAE|
|---|---:|---:|---:|
|Training mean|0.06481131|0.14688425|0.96632552|
|Current bypass + repeat-current correction|0.05745389|0.11349946|0.85033494|
|Current bypass + historical correction|0.05746971|0.11351095|0.85052347|

Both beat constant NLL, but history fails both2%gain gates and positive-error gate.
The very small differences do not support a benefit or a strong harm claim.
Stop this candidate; do not retune909. Relative comparison to the previous model
is confounded by different training trajectories/budget; do not attribute changes
across experiments solely to the bypass structure.

Prediction pipeline62.360s. Two residual unit tests PASS; independent saved-result
arithmetic11/11PASS, no refits. All weights, data and predictions preserved under
outputs/behavior_signal_summary/dbh_h21/residual_prediction_v1/.

Current history contains queue/count/speed/phase history, not external classified
behavior. Two historical encoders failing cannot prove every behavior-aware control
approach fails. Conversely, they do not justify adding this branch to online control.

Next bounded evidence step, before another fit: training-only907/908audit of actual
discharge headway/startup event availability and causal alignment, reusing traces.
No905/909evaluation reuse. Determine whether genuinely measured service-event
features are available beyond current traffic variables. If unavailable, close
this observation-history family rather than another architecture sweep. No new
training until that hypothesis and decision gate are frozen. No control gain claim.
