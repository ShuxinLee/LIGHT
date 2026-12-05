# H15 Analysis: Partial Parameter Sharing

## Frozen experiment

- Baseline: `Shared-PPO-LC` (exact H4 implementation).
- Candidate: `Shared-PPO-LocalAdapters`.
- Screening seeds: 291, 292, and 293.
- Training: 50 episodes, 3600 train steps, and 3600 test steps.
- Primary metric: average queue length, lower is better.
- Fixed boundaries: fixed OD, fixed route paths, Scheme A reward, and
  signal-phase-only actions.

## Integrity

All six runs completed. Every run reached episode 50 and produced final test
metrics. The literal harmful-runtime scan found no match, no controller or
worker remained, and the post-run static audit passed all 231 checks.

The mechanism was active in all candidate runs: the shared H4 trunks remained
shared, all 16 actor and critic adapter pairs were present, adapter routing was
consistent, learned adapter projections were nonzero, and the baseline remained
isolated from candidate modules.

## Paired result

| Seed | Queue improvement | Travel-time improvement | Delay improvement | Throughput improvement |
|---:|---:|---:|---:|---:|
| 291 | -1.195% | -0.151% | +0.201% | -0.158% |
| 292 | -0.368% | -0.010% | -0.352% | +0.023% |
| 293 | -0.869% | -0.055% | -0.780% | -0.090% |

Mean paired changes were -0.811% queue, -0.072% travel time, -0.310% delay,
and -0.075% throughput. The candidate lost the queue comparison in all three
paired seeds. The one-percent guardrails passed, but the preregistered 2/3 queue
win gate did not.

## Decision

H15 is rejected at screening. Independent confirmation seeds 301, 302, and 303
remain untouched and unauthorized. The result is evidence against this specific
rank-4 actor-and-critic local-adapter intervention; it does not establish that
every form of intersection-specific value estimation is harmful.

Evidence source:
`outputs/behavior_signal_summary/dbh_redesign_h15_screening_50ep/decision.csv`.
