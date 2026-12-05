# Exact signal-onset instrumentation probe

This is a new engineering hypothesis after predictive_v1, not a retrospective
change to its labels, thresholds, seeds or decision. No model selection or policy
training is authorized by this protocol.

Hypothesis: a read-only hook after phase execution and before simulation advance
can record the exact simulator timestamp when green is applied, alongside
features captured before phase execution. This removes onset uncertainty without
changing the 0.5 second simulation step, vehicle parameters or signal policy.

Budget: unit tests first, then at most one full-horizon frozen S4 seed321 replay
in a unique exact_onset_probe_v1 output. Replaying seed321 is an instrumentation
noninterference check only, not independent efficacy or predictive validation.
Register source/checkpoint/input hashes before that replay. No existing output
may be overwritten. Keep the original interval collector unchanged.

Required tests: initial-green exclusion; capture after phase action but before
simulation advance; no future-feature leakage; original-front identity; crossing
bounds measured relative to exact onset; phase/physical-event censoring.

Pass requires identical final endpoints to the frozen S4 replay, unchanged input
hashes, original safety audit pass, consistent event linkage, and explicit exact
onset timestamps. Separately report label identifiability: frequency of positive
lower bounds and positive-exposure censors. Instrumentation passing does not
guarantee an identifiable prediction task.

If labels still all include zero with no positive censors, abandon first-front
latency as an informative target at this resolution. Do not reduce simulator step
or tune the heldout seeds to obtain a positive result. A new registered target
such as multi-vehicle green discharge must precede any further predictive fit.

No new independent seeds are allocated until measurement is accepted. Fixed OD,
departures, route paths, reward, phase actions and 3-second yellow remain intact.
