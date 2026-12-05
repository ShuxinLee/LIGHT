# B22 Matched-Budget Screen Parallelism Amendment 3

## Scope

This amendment changes execution concurrency only. It does not change the frozen
methods, configurations, seeds, training budgets, route files, departure times,
actions, rewards, evaluation metrics, advancement rules, or safety rules in
`protocol_screen_v1.md`.

## Authorization and measured state

The user explicitly requested three additional concurrent runs after six B22
children had been verified. Immediately before this amendment, the observed state
was:

- completed: 9;
- running: 6;
- pending: 9;
- failed: 0;
- WSL available memory: 12,578 MB;
- WSL swap used: 0 MB;
- GPU memory: 2,851 / 16,303 MB;
- GPU utilization: 4%.

## Frozen additional claims

Exactly three additional sidecars may claim these tail tasks:

1. `b22_ppo_lc_screen_s1112`;
2. `b22_ppo_lc_screen_s1111`;
3. `b22_ppo_screen_s1113`.

Each sidecar must verify the original registration hashes, require its target to
be `PENDING`, acquire an exclusive per-target lock, write a separate registration,
and use the original screen executor. The sidecars are launched sequentially and
health-checked after every claim.

## Operational ceiling and stop rules

- Maximum actual B22 child concurrency: 9.
- No tenth child or additional sidecar is authorized by this amendment.
- Stop adding workers if WSL available memory falls below 6,000 MB, swap becomes
  nonzero, or a Killed, CUDA/OOM, duplicate-claim, controller, or status error is
  observed.
- Already running healthy tasks continue under their frozen protocol.

The added concurrency provides no scientific evidence and must not be used for an
early ranking. Results remain eligible only after the complete registered screen
and its frozen analysis.
