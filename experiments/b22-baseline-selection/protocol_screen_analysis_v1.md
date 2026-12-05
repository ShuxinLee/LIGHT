# B22 matched-budget screen analysis v1

Frozen after all 24 registered runs completed and before their metric values were
opened for comparative analysis. This document operationalizes the decision rules
already fixed in `protocol_screen_v1.md`; it does not change any run or metric.

## Inputs and integrity gate

- Use exactly the 24 decisions registered in `screen_v1/registration.json`.
- Require three runs for every method and seeds 1111, 1112 and 1113.
- Require every status to be `COMPLETED`, every engineering check to pass, every
  registered hash to remain unchanged, and no harmful exception pattern in run logs.
- Keep every seed. Do not substitute, delete, or rerun a seed during analysis.

If the integrity gate fails, stop before ranking and report the failed checks.

## Metrics

The co-primary metrics are the common read-only queue and dimensionless speed-loss
delay, both lower-is-better. Travel time and throughput are guardrails. Reward is
excluded. Report each seed, arithmetic mean, and sample standard deviation.

Paired differences use matching seeds. Queue and delay improvements relative to PPO
are `(PPO - method) / PPO * 100`. Travel-time degradation is
`(method - PPO) / PPO * 100`; throughput loss is `(PPO - method) / PPO * 100`.
With three seeds these are descriptive screening statistics, not significance claims.

## Eligibility, Pareto set and advancement

A learned method is safety eligible only when all three runs are safety eligible.
The guardrail is operationalized using the project's already frozen one-percent
tolerance: mean travel-time degradation and mean throughput loss relative to PPO
must each be no greater than 1%. Negative values are improvements.

Among learned methods satisfying safety and guardrail eligibility, method A
dominates method B when A has no higher mean queue and no higher mean delay, with
at least one strict improvement. The non-dominated methods form the Pareto set.

The balanced ratio `0.5 * (queue / PPO_queue + delay / PPO_delay)` is descriptive
only. If more than two eligible methods are Pareto non-dominated, it selects at most
two for confirmation. Heuristic methods remain references and cannot advance as
trainable attachment backbones. If fewer than two learned methods are eligible, do
not manufacture a champion; retain the result and audit the limiting failure.

Any advanced candidate still requires a fresh 200-episode confirmation on seeds
1121, 1122 and 1123 before it can be named the strongest baseline.
