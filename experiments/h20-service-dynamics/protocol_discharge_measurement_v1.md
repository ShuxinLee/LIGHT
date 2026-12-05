# Multi-vehicle discharge measurement, v1

Registered before implementation or new simulation. Hypothesis: original queued
vehicle discharge contains observable variation beyond first-front latency under
the frozen S4 policy. This is a measurement gate, not a predictive or control gate.

At each exact applied-green onset, freeze all incoming-lane vehicle identities
whose pre-action speed is below0.1m/s (not only the first10). Retain their positions,
speeds, synthetic types, causal motion-history availability, lane count/queue,
executed phase identity and downstream lane occupancy. No future feature values.
Initial-green without a transition is excluded. Empty cohorts are recorded apart.

Track each original identity until connected-lane crossing, lane change,
disappearance, physical exclusion, phase interruption, horizon or end. Count only
confirmed incoming-to-connected-lane crossings, once per identity; later arrivals
never enter this frozen cohort. Collision/teleport exclusion precedes crossing.
Lane change/disappearance are censoring, not a failed discharge. Preserve actual
counts and every censor cause, even when the cohort is unsuitable for prediction.

Horizon:10 seconds after applied onset at unchanged0.5s simulation resolution.
Track phase interruption before crediting crossings in that interval. Report
count and exposure separately. A fixed10s count label is eligible only if all
original vehicles have verified crossings by10s, or the full10s is observed
without unresolved vehicle censoring or phase interruption. Completed cohorts
remain completed even if the phase subsequently changes. Never divide partial
counts by exposure and label that a counterfactual full-green service rate.

Budget: focused unit tests, then one unique full3600s frozen S4seed321 replay;
no new seed fit, PPO update or parameter sweep. Hash source, network, route,
runtime configuration and checkpoint files before execution. Old outputs intact.
Require identical final traffic endpoint, existing safety gate PASS, explicit
raw identity linkage, counts bounded by cohort size, and label-censor consistency.
Report eligible cohort count, size distribution, discharge-count distribution,
phase exposure and downstream features. Measurement availability does not prove
that behavior adds predictive value. At least100 eligible cohorts of size>=2
and at least two observed discharge-count values are required to justify designing
a subsequent heldout prediction protocol; otherwise report limited evidence.

No change to OD, departures, route paths, action, reward, vehicle parameters,
simulation step or strict3s yellow. No hypothetical-action claims from this
single-policy data. Stop on engineering/safety failure and retain all output.
