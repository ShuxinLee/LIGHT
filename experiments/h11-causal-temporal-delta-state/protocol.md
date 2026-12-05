# H11 Causal Temporal-Delta State Protocol

## Research question

Does a minimal causal traffic-trend observation improve the strongest frozen
shared PPO baseline when the instantaneous lane-count observation is partially
observable with respect to arrivals and queue dissipation?

H11 is motivated by the clean negative H10 result and is deliberately orthogonal
to behavior fusion and phase-pressure residuals. It tests temporal information,
not a new reward, action, route, PPO loss, or post-result hyperparameter search.

## Frozen methods

- Baseline: `Shared-PPO-LC`, unchanged from H4.
- Candidate: `Shared-TemporalDelta-PPO`.
- Both methods use the same current raw lane-count observation, current phase
  representation, shared PPO actor/critic backbone, optimizer, clipped PPO
  objective, GAE implementation, Scheme A reward, signal-phase action space,
  fixed OD, fixed route paths, CUDA device, and libsumo interface.
- Behavior input, behavior reward, rerouting, route guidance, and dynamic
  assignment are disabled for both methods.

The candidate adds exactly one causal input block. At decision step `t`, let
`x_t` be the lane-count vector already used by H4. The added feature is

```text
d_t = clip((x_t - x_(t-1)) / 20.0, -1.0, 1.0)
```

The scale `20.0` is frozen before implementation and reuses the repository's
existing preregistered lane-count scale. The first decision of every episode
uses `d_0 = 0`. The cache is reset between episodes and updated only after the
current action-time observation has been formed. No future state, test data, or
cross-episode state may enter `d_t`.

## Frozen initialization and rollout alignment

- The actor and critic first-layer input matrices are expanded by exactly the
  lane-count dimension.
- Existing H4 input columns and every downstream parameter must initialize
  identically to `Shared-PPO-LC` under the same seed.
- New temporal-delta columns initialize to exact zero. Before learning, candidate
  actor logits and critic values must therefore equal the H4 baseline for any
  finite delta input.
- A nonzero finite gradient must reach the new actor and critic columns when a
  nonzero delta is supplied.
- The action-time delta used to sample an action must be cached with the old
  action probability and value estimate. PPO updates must not recompute it from
  later observations.
- The baseline must not instantiate, query, log, or consume the temporal cache.

## Frozen evaluation

- Entry smoke: paired baseline/candidate, seed 211, one episode, 300 train and
  300 test steps, `max_parallel=1`. Smoke effectiveness is not compared.
- Screening: paired seeds 211, 212, and 213; 50 episodes; 3,600 train steps and
  3,600 test steps; `max_parallel=2`.
- Confirmation, only if the complete screening gate passes: independent paired
  seeds 221, 222, and 223; 200 episodes; 3,600 train/test steps;
  `max_parallel=2`.
- Primary metric: average queue length, lower is better.
- Guardrails: mean travel-time, delay, and throughput degradation must each be
  no worse than 1%. Throughput improvement uses the higher-is-better direction.

The screening gate requires all of the following:

1. Candidate queue wins in at least two of three paired seeds.
2. All three metric guardrails pass.
3. Finite and temporally nonconstant deltas are observed at at least 12 of 16
   intersections, with both positive and negative changes represented across
   the completed candidate batch.
4. Learned actor and critic temporal-column norms are finite and nonzero in
   every candidate seed.
5. Initialization equivalence, baseline isolation, runtime boundaries, and all
   harmful-error checks pass.

Confirmation success additionally requires at least 10% mean queue reduction,
at least two of three independent queue wins, and the same guardrails. The 10%
value is an aspirational confirmation threshold; it is not a loss term and must
not be used to tune scaling, seeds, stopping, metrics, or architecture.

## Required entry gates before screening

1. Source audit proves read-only lane-count access and causal cache ordering.
2. Unit tests cover reset-to-zero, exact delta calculation, clipping, episode
   isolation, action-time rollout caching, initialization equality, gradient
   flow, baseline isolation, and fixed signal-control boundaries.
3. Protocol, implementation, configs, analyzer, road-network, and route hashes
   are frozen before the paired smoke.
4. The paired smoke completes without harmful errors and the frozen entry
   analyzer verifies mechanism activity without reading effectiveness metrics.
5. The complete screening and confirmation analyzer is frozen before any
   50-episode run.

All runs, including negative and failed runs, are retained. No seed, threshold,
normalization, metric direction, route, reward, action, or stopping rule may be
changed after any H11 effectiveness result is observed.

