# Independent startup prediction protocol v1

Freeze before new collection: train simulation seeds651/652/653; heldout661/662/663;
model seeds761/762/763. One common frozen S4 seed321 epoch200 collector policy;
7200 half-second steps; identical fixed routes/OD/profiles and strict3sec yellow.
Two independent workers. Pilot321 and previous predictive trajectories excluded.

Primary population: initially queued nonempty front-vehicle onsets. Retain raw
empty/unqueued records but report separately. Events have uncertain onset and
crossing, use recorded latency interval. Censor exposure is max(0, observation_end
minus onset upper bound). Zero exposure records retained raw, excluded from fit.
Target is original-front crossing latency, not total lost time at saturation.

Capacity-matched MLP15->32 tanh->2 lognormal parameters; positive scale softplus+.05.
Common inputs: distance,speed,lane count,queue,current acceleration,history sample
count,history span,queued flag,and4 one-hot executed actions (12 inputs). Three
additional columns: zero for traffic,oracle one-hot type,shuffled oracle type,or
past acceleration mean/std/deceleration proportion. Current adapter lacks the
last history proportion: must implement it before collection, then freeze hashes.
History is partial past front-vehicle observations, not calibrated external style.
Shuffle within each trajectory/lane/300sec stratum with seed771; no outcome used.
Train-only scaling. Adam.001,batch256,20 epochs,no early stopping or test tuning.
Use stable interval-lognormal mass for events and survival for right censoring.

Primary predictive score is heldout mean negative log probability per record,
averaged over three model initializations within each simulation seed. Oracle
requires >=1% loss reduction vs both traffic and shuffled; history requires>=1%
vs traffic; each comparison >=2/3 seeds positive and worst degradation<=5%.
Relative reduction defined only if comparator mean NLL>0; otherwise report
INCONCLUSIVE_SCALE and absolute differences without changing thresholds.
All six safety/label audits must pass; >=100 queued events/trajectory and>=10%
oracle shuffle perturbation among fitted records. No failed seed removal.

Before executing: focused likelihood tests; source/route/checkpoint/runtime hashes;
unused-seed/output audit; independent launcher preflight. Passing only permits
action-relevance evaluation and updating smoke, not long PPO training. Control
delay and queue>=10% remains untested until independent policy comparison.
