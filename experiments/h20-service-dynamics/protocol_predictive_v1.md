# H20 oracle residual-service predictive gate v1

Frozen prospectively after measurement pilot, before these six trajectories.
Training SUMO seeds 601/602/603; heldout SUMO seeds 611/612/613. A common frozen
S4 epoch200 seed321 policy collects every trajectory, without updates. Each
trajectory is 7200 half-second steps. Fixed demand, profiles, routes, strict
yellow and reward/action definitions remain unchanged. Pilot321 is excluded.

Every ten seconds select the front vehicle of each lane whose controlled
movements are all green. Inputs are current distance, speed, lane count, halted
queue. Add three one-hot oracle driver classes only for the behavior model.
Track time to confirmed connected-lane crossing up to ten seconds. Phase changes,
lane changes, disappearance, physical anomalies and trajectory end censor before
the ambiguous sample. Uncrossed vehicles remain as right-censored observations.
Zero-exposure records are retained in raw data, excluded from likelihood.
This tests residual green service only, NOT initial startup delay or causal
benefits of alternative actions. vType is an oracle controlled upper bound.

Compare matched 7-input MLPs (32 hidden units, tanh, 20 discrete half-second
hazards): traffic-only sets the three type columns to zero; oracle uses types;
shuffled permutes them within each trajectory, lane, and 300-second time stratum
with RNG seed731, without reading outcomes. Identical sample splits and four
traffic features; traffic scaling fitted on training only. Model seeds701/702/703.
Adam lr0.001, batch256, 20 epochs, all data; no early stopping or heldout tuning.
Likelihood sums hazard/survival terms on observed intervals and averages over
landmarks. Report heldout loss per simulation seed averaged over model seeds.

PASS requires all six physical safety audits; >=100 events per trajectory;
>=10% shuffled-label perturbation among exposed landmarks; oracle mean heldout
NLL improves >=1% versus BOTH controls; improvement in >=2/3 heldout simulation
seeds versus each control, no seed worse by >5%. Otherwise FAIL or INCONCLUSIVE.
No replacement of failed seeds. Loss reduction is not control improvement.
Even PASS authorizes only further observable-feature/startup/action-relevance
validation, NOT long PPO training. Keep all raw logs and failed results.

Final control acceptance remains >=10% improvement in BOTH final-test delay
and queue versus matched strong baseline on independent validation, not a
guaranteed outcome. These prediction seeds are not final control test seeds.
