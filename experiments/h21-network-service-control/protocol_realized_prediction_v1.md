# H21 realized discharge paired engineering prediction v1

Frozen before dataset construction/fitting. Prior transition gate failure retained;
this distinct scope excludes missing initial interval, starts20.5s, ends598.5s.
Train trajectory904, engineering evaluation trajectory905. Both previously audited:
neither is a final independent test. No formal control efficacy assertion.

Each sample uses11snapshots from[t-5,t], predicts confirmed movement crossings
over(t,t+1] with crossing interval start>=t. Start times20.5+k seconds; omit
samples straddling10s decision boundaries. Assert actual requested actions stay
unchanged across target interval. No future state/signal input; label-only future.
Features by fixed movement: incoming count/20, stopped count(speed<.1)/20,
mean speed/15(empty0), outgoing count/20, protected green indicator, permissive
green indicator, yellow indicator, current phase time/30. No vType, future route,
or simulator driver label. History is traffic-response history, not identified style.

Architecture shared MovementServiceModel(features8,hidden16), nonnegative output
means expected crossings per1s. Compare full11-step history to repeat-current11times;
same parameter count, initial seed906, batches and budget. Five epochs exactly,
Adam lr.001, batch1024, CPU2threads, two sequential fits only, no search or early
selection. Poisson NLL(no factorial) training, clamp predicted mean>=1e-6.
Do not normalize on test data. No coefficient changes after evaluation.

Save datasets, predictions, weights, loss traces and source hashes to fresh
outputs/behavior_signal_summary/dbh_h21/realized_prediction_v1. Budget600s,
no new simulation. Baseline: training-set constant mean. Report MAE, Poisson NLL,
positive-label MAE, target prevalence and average predictions. Correlated rows are
not independent seeds. No statistical significance claim.

Engineering advancement: both models beat constant NLL; history improves current
MAE and NLL by>=2% and does not worsen positive-label MAE. Otherwise stop this
predictor configuration and inspect evidence; never refit against905. Passing only
authorizes separately frozen fresh-trajectory validation, not controller success.
