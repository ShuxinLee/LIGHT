# H7 Protocol: Behavior-Conditioned Residual Action Logits

## Status

Frozen after H6 independent confirmation. Screening completed on seeds
131/132/133 and failed the preregistered 2/3 queue-win gate; independent
confirmation was not authorized. The protocol below is retained unchanged as
the pre-result decision record.

## Falsifiable hypothesis

Sparse but nonconstant driving-behavior context may be diluted when it modulates
the shared hidden representation. A reliability-gated residual applied directly
to the actor's phase logits may produce useful intersection-specific phase
preferences while preserving the exact `Shared-PPO-LC` policy at initialization
and whenever behavior reliability is zero.

If this mechanism is useful, `Shared-DBH-LogitResidual-PPO` should reduce queue
relative to `Shared-PPO-LC` on paired unseen seeds without harming travel time,
delay, or throughput. Failure rejects this direct action-conditioning mechanism;
it does not establish that denser or better calibrated behavior data are useless.

## Motivation from completed evidence

- H4 parameter sharing reproduced a small 3/3 queue benefit at confirmation.
- H5 FiLM on independent agents failed independent confirmation.
- H6 shared FiLM reproduced a 3/3 queue benefit of 1.524%, but failed the frozen
  10% confirmation threshold despite passing all guardrails and diagnostics.
- H7 is not a FiLM-scale or width adjustment. It tests a different causal locus:
  direct actor-logit conditioning with the H4 critic left unchanged.

H4 and H6 used different independent seed sets, so their effect magnitudes are
not treated as a direct head-to-head comparison.

## Frozen architecture

- Baseline: `Shared-PPO-LC` from H4.
- Candidate: `Shared-DBH-LogitResidual-PPO`.
- Traffic observation: exact H4 lane-count observation.
- Shared backbone, PPO clipped objective, pooled minibatches, and
  per-intersection GAE: exact H4 implementation.
- Behavior context: exact H6 six-dimensional context containing
  Calm/Neutral/Aggressive shares, entropy, observed indicator, and reliability.
- Base phase logits: produced by the H4 shared actor.
- Residual head: `delta_i = W_2 tanh(W_1 c_i)`, with hidden width 32 and no
  behavior-dependent critic path.
- Candidate logits: `logits_i = logits_base_i + rho_i * delta_i`, where `rho_i`
  is the audited behavior reliability.
- `W_2` is zero initialized. At initialization, all candidate logits equal the
  baseline logits. When `rho_i = 0`, fallback logits equal baseline logits even
  after training.
- The critic remains the H4 control-state critic. This isolates actor action
  conditioning from value-function conditioning.
- Fixed OD, fixed route paths, signal-only phase actions, unchanged reward, and
  unchanged evaluation metrics.
- No graph, attention, confidence branch, reward shaping, rerouting, route
  guidance, or dynamic assignment.

## Frozen seeds and lengths

- Smoke: seed 131, 1 episode, 300 train steps, and 300 test steps.
- Screening: seeds 131/132/133, 50 episodes, 3600 train steps, and 3600 test steps.
- Independent confirmation: seeds 141/142/143, 200 episodes, 3600 train steps,
  and 3600 test steps.
- Screening and confirmation seeds are disjoint.
- Interface: libsumo.
- Device: CUDA.
- Maximum parallelism: 2.

## Frozen entry checks

Before screening, tests and smoke must verify:

1. zero-initialized candidate logits equal baseline logits for every context;
2. zero-reliability fallback logits equal baseline logits after residual weights
   become nonzero;
3. observed nonzero-reliability context can produce residual-head gradients and
   nonzero residual logits;
4. the critic path is unchanged from H4;
5. actor and critic parameters are shared across intersections;
6. GAE boundaries remain per intersection before pooled minibatching;
7. action space, reward, OD, route paths, and evaluation metrics are unchanged;
8. no rerouting, route guidance, dynamic assignment, or harmful runtime error is
   present.

If any entry check fails, screening does not launch.

## Frozen screening decision

Advance only if all conditions hold:

1. candidate queue is better on at least 2/3 paired screening seeds;
2. mean travel-time degradation is no worse than 1%;
3. mean delay degradation is no worse than 1%;
4. mean throughput degradation is no worse than 1%;
5. residual diagnostics pass; and
6. no harmful runtime error occurs.

The 10% queue target is reported at screening but is not required to enter
independent confirmation.

## Frozen confirmation decision

Confirmation succeeds only if all conditions hold:

1. mean queue reduction is at least 10%;
2. candidate queue is better on at least 2/3 paired confirmation seeds;
3. mean travel-time, delay, and throughput degradation are each no worse than 1%;
4. residual diagnostics pass; and
5. no harmful runtime error occurs.

No seed, threshold, metric direction, architecture, residual width, or diagnostic
criterion may change after results are inspected. All negative runs are retained.

## Diagnostics

Record residual-logit mean, standard deviation, and maximum absolute magnitude;
observed versus fallback counts; exact fallback residual magnitude; action-policy
KL relative to the base-logit distribution; per-intersection action distribution;
and the four frozen control metrics. Reward is not used for cross-algorithm
ranking.
