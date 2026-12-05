# H6 Protocol: Behavior-Conditioned Parameter Sharing

## Status

Selected after H4 independent confirmation; not launched.

## Falsifiable hypothesis

A shared PPO policy can use reliability-aware driving-behavior context to recover
intersection-specific control responses that parameter sharing alone cannot express.
If the context is useful, `Shared-DBH-FiLM-PPO` should reduce queue relative to
`Shared-PPO-LC` under paired unseen seeds without harming travel time, delay, or
throughput.

## Mechanistic rationale

H4 showed a reproducible but modest 3/3 paired queue benefit from shared parameters.
H5 showed that the same reliability-aware FiLM idea did not improve independently
trained PPO agents. H6 tests the interaction between these two findings rather than
repeating either one: the shared policy supplies pooled learning, while behavior
context supplies intersection- and time-specific conditioning.

## Entry audit

Before implementation or training, the behavior provider must demonstrate:

1. nonzero observed coverage;
2. nonconstant Calm/Neutral/Aggressive proportions or entropy across intersection-time records;
3. explicit separation of observed records from fallback records;
4. no route guidance, rerouting, or dynamic assignment;
5. no change to OD, route paths, action space, reward, or evaluation metrics.

If the available context is default-only or effectively constant, H6 is not run.

## Frozen comparison

- Baseline: `Shared-PPO-LC`.
- Candidate: `Shared-DBH-FiLM-PPO`.
- Traffic observation: the exact lane-count state used by H4.
- Behavior context: the reliability-aware context already audited for H5.
- Architecture: one actor and one critic shared by all intersections; per-intersection
  GAE is computed before pooled PPO minibatching.
- FiLM modulation: identity initialized and applied to shared hidden features.
- Signal control only; fixed OD and fixed route paths.
- Interface: libsumo.
- Device: CUDA.
- Steps and test steps: 3600/3600.
- Parallelism: 2.

## Frozen seeds and lengths

- Screening: seeds 111/112/113, 50 episodes.
- Independent confirmation: seeds 121/122/123, 200 episodes.
- No screening seed may be reused for confirmation.

## Frozen decisions

Screening advances only if the candidate wins queue in at least 2/3 paired seeds,
mean travel-time, delay, and throughput degradation are each no worse than 1%,
and behavior-use diagnostics show nonconstant candidate conditioning without a
harmful runtime error.

Confirmation succeeds only with at least 10% mean queue reduction, at least 2/3
paired queue wins, and the same one-percent guardrails. The 10% threshold remains
frozen and is not a hyperparameter-tuning objective. All negative runs are retained.

## Diagnostics

Record observed/fallback coverage, behavior-context variance, FiLM scale/shift
variance, per-intersection action distributions, and the existing four control
metrics. Reward is not used for cross-algorithm ranking.
