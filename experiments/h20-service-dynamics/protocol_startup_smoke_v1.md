# Startup collector full-horizon measurement smoke v1

Frozen before execution. Reuse S4 seed321 epoch200 policy and simulation seed321
solely for instrumentation validation, not an independent predictor test. Unique
startup_smoke_v1_seed321 prefix;7200 half-second steps;strict3sec yellow;unchanged
route, OD, action, reward and profiles. No policy updates. One process.

Acceptance: existing safety gate passes; final endpoint equals S4; checkpoints
and frozen inputs match; >100 startup records with actual action/intersection
identity; both empty and nonempty onsets represented. Every event links to a
confirmed original-front crossing within its interval; features timestamped no
later than onset; empty lanes have no latency; censored rows have no event label.
Observe queued and unqueued onsets separately; no minimum benefit criterion.
Unit tests must pass. Failures remain preserved; no relabeling to obtain PASS.
Passing authorizes independent startup data registration, not policy training.
