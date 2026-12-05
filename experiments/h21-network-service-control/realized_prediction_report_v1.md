# H21 realized discharge predictor v1: DO_NOT_PROMOTE

Two fits completed,5epochs each, initialization906. Training trajectory904 and
engineering evaluation905 each contain100224movement-time rows across192movements.
Rows share times/history and are not independent seeds. One engineering evaluation
trajectory cannot support a statistical or general control conclusion.

|Model|MAE|Poisson NLL|Positive-label MAE|
|---|---:|---:|---:|
|Training-mean constant|0.0654255|0.1493211|0.9663852|
|Current traffic|0.0671466|0.1236458|0.8744920|
|Traffic history|0.0684668|0.1410124|0.9502292|

History fails all three comparative gates; both neural models beat constant NLL
but neither beats constant MAE. Positive prevalence is3.41036%; report all metrics
to avoid celebrating a majority-zero predictor. No efficacy interpretation.
Training losses decrease in both arms; lower training loss alone is not advancement.

Construction and fitting26.642s; boundary test PASS; independent saved-prediction
arithmetic audit11/11 PASS without refitting. Files include source hashes, full
datasets, both models and predictions. Initial missing interval remains excluded;
original transition audit failure is not rewritten. No simulation/policy update.

Decision: stop this recurrent-only predictor configuration; do not tune against905.
History is traffic-response history, not externally identified driver style, so
this test does not isolate an external behavior-information contribution.

Next bounded hypothesis to preregister: retain an explicit current-state prediction
path and test a zero-initialized history residual, rather than forcing the recurrent
encoder to carry both current state and history. This is a hypothesis, not a proven
diagnosis of the failure. Use fresh trajectories and matched parameters/budget,
record all prior collection cost. No online controller authorization until new
prediction and rollout/safety gates pass. Do not launch an unbounded sweep.
