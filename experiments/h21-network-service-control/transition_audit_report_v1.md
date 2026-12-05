# Transition reconciliation and eligibility decision

Registered v1 gate: FAIL_INITIAL_SCOPE, retained without changing thresholds.
Runtime21.122s; two classifier tests PASS; no simulation, fit or policy update.
Result: outputs/behavior_signal_summary/dbh_h21/transition_audit_v1/decision.json.

|Seed|Confirmed|Same-edge changes|Unresolved|Both endpoints green|Other exposure|
|---|---:|---:|---:|---:|---:|
|904|3690|5763|0|2424|1266|
|905|3697|5620|0|2445|1252|

Crossing multisets match exactly in observed adjacent snapshots, with no missing
or extra crossing identities. Original unknown totals equal same-edge lane changes.
Snapshot counts/time steps/clean safety checks pass. However, first snapshot0.5s
is not empty (seed904has18newly departed vehicles), while0s snapshot is absent.
The preregistered empty-first-snapshot condition fails for both seeds. Do not
rewrite v1 as PASS or infer initial state. This is a scope limitation in stored
engineering data, not evidence against a controller that has not yet been fitted.

Localized next action: future feature/label datasets exclude[0,.5] and require
causal history warmup. No need to rerun these whole simulations to recover a
nonessential interval. Any later scoped gate must name its restricted interval.

2518crossings are not green at both endpoints. This alone is not a safety violation:
endpoint sampling, transition timing and permissive states require separate review.
Do not relabel them as saturated green capacity. Full-interval upstream demand,
receiving availability and driver latent capacity are not identifiable from these
observations alone. Saturation-label authorization remains false.

Model target decision: retain H21 network predictive control but learn realized
movement discharge conditional on phase/traffic/history rather than claiming a
latent driver capacity label. This is a substantive measurement correction and
must be frozen before fitting. Compare against matched traffic-only predictor;
prediction gains still do not establish closed-loop gains. All seeds here remain
engineering, not independent final evidence. Reward/actions/routes unchanged.
