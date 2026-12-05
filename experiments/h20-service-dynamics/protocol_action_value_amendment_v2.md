# Prospective action-value design amendment

Registered after seed830 engineering collection, before seeds831-833/841-843
collection or any model fitting. Original v1 protocol is retained unchanged.
All splits, budgets, outcomes, safety gates and promotion rules remain v1.

Structural issue: additive ridge on concatenated state and candidate onehot
has Q(s,a)=w_s*s+w_a[a]. State/history terms cancel in every action difference.
It cannot test state-dependent action ranking, even if prediction MAE improves.

Replace the additive design with four disjoint action-specific state blocks.
Remove candidate onehot from the33-vector, prepend a constant to the remaining
29 variables, and activate only the candidate block:120 dimensions. Both
traffic/history use this identical layout and ridge alpha1; each block gets
train-only scaling, no held-out tuning. Fit with no additional intercept.
Scale by training column standard deviation without centering to preserve sparse
action blocks; zero variance uses scale1. Inactive entries remain zero.
History slots are zero in traffic-only. More informative inputs are the intended
treatment, not a claim of equal effective rank. Report actual matrix rank and
conditioning;12 training states remain severely underpowered.

Unit validation must demonstrate a history-by-action term can reverse preference
and that future inputs are rejected. Passing is engineering evidence only.
Before78-run collection implement and test exhaustive alternative assignment,
baseline sharing, all four location records and all original gates. Seed830
smoke validates only rank5 and does not validate that complete batch runner.
