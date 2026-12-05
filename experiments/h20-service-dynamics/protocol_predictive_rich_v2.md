# H20 richer-control falsification, prospectively frozen

Train simulation seeds621/622/623, heldout631/632/633. None of the first gate
trajectories enters these fits. Common frozen S4 seed321 epoch200 policy;
7200 half-second steps; unchanged strict yellow, routes, OD, departures, reward
and action. Two independent process workers. No policy training.

Use v1 residual-green-front crossing risk sets and censoring. Rich traffic
features: distance, speed, lane count, halted queue, current acceleration,
front gap capped by100m lookup, leader-present mask, lane speed limit,
mean connected downstream count and occupancy. Add history-span to ALL models.
Four capacity-matched 14-input models: rich traffic (extra three columns zero),
rich+oracle type, rich+within-lane/300sec shuffled type (seed751), and rich+past
30sec acceleration mean/std/deceleration fraction. History uses available past
vehicle observations only. Historical motion is not an externally calibrated
driving-style category. No route or future movement query.

One hidden layer32 tanh,20 half-second hazard logits; model seeds721/722/723,
Adam0.001,batch256,20 epochs,no early stopping. Scaling from training only for
each input column. All variants fit/evaluate identical exposed landmarks;
zero-exposure observations retained raw. Prediction-seed unit averaging over
model seeds, not n=9 independent traffic seeds.

Oracle gate: >=1% mean NLL gain vs rich traffic AND shuffled, >=2/3 test seeds
positive and worst degradation<=5%. History gate: same vs rich traffic only;
this is temporal-information evidence, NOT proof of behavioral heterogeneity.
All six physical gates must pass; >=100 events/trajectory; type shuffle must
change>=10% exposed labels in every trajectory. Freeze inputs and implementation
hashes. No heldout tuning, failed seed removal or replacement.

Neither gate authorizes a 200ep run: remaining checks include startup service,
action relevance and an updating paired PPO smoke. Final policy acceptance is
>=10% in BOTH delay and queue vs matched strong baseline on new independent tests.
