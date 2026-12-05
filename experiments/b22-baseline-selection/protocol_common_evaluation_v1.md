# B22 common-evaluation live validation v1

Frozen before execution on 2026-09-15. The repository has no Git metadata, so
the runner records SHA-256 hashes before launching. This stage cannot rank methods.

## Hypothesis

At the same existing decision boundaries, an evaluator reading only world lane
statistics produces method-independent queue and dimensionless approximate-delay
metrics. Native and common queue must agree for every configuration. Native and
common delay must agree for learned controllers whose agents use `average=all`;
rule-controller delay is expected to differ because its native implementation sums
lanes. This expected difference confirms the discovered incompatibility.

## Frozen scope

- Seed1101; repaired S4 synthetic spatially heterogeneous route.
- Fixed OD, departures and route paths; demand scale1.0.
- Four signal phases at16intersections;0.5s SUMO tick;10s decision interval.
- Eight configurations from B22 smoke; SOTL uses only a checkpoint-free adapter.
- Learned configurations execute one600s training episode and600s final test;
  rules execute600s final test. Native reward and action selection are unchanged.
- Two workers. Outputs are separate from previous smoke and paper results.

## Pass gates

Each process completes, final test contains60decision samples and960 intersection
samples, route/network hashes remain unchanged, queue absolute difference is below
1e-5, learned native/common delay difference is below1e-5, values are finite, and
only-signal-control flags remain enabled. Rule delay mismatch is recorded rather
than treated as failure. No efficacy or safety winner is selected here.

## Stop rule and next stage

Any failed common metric gate blocks baseline screening. If all pass, freeze a
separate learning-readiness protocol with train/test teleport counts separated,
then run matched-budget seed screening. Do not retroactively modify smoke_v1.
