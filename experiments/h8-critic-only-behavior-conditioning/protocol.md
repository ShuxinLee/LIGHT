# H8 Protocol: Critic-Only Behavior Conditioning

## Status

Selected and frozen after the completed H7 screening; not implemented or launched.

## Falsifiable hypothesis

Sparse driving-behavior context may be more useful for estimating context-dependent
returns than for directly changing signal-phase logits. A reliability-aware critic
can potentially reduce value and advantage-estimation error while the actor remains
the exact `Shared-PPO-LC` control policy.

If this mechanism is useful, `Shared-DBH-Critic-FiLM-PPO` should reduce queue
relative to `Shared-PPO-LC` on paired unseen seeds without harming travel time,
delay, or throughput. Failure rejects critic-only use of the currently available
sparse behavior context. It does not establish that denser, dynamically varying,
or better calibrated behavior data are useless.

## Motivation from completed evidence

- H4 parameter sharing produced a small reproducible queue benefit but failed the
  frozen 10% confirmation threshold.
- H6 jointly conditioned the actor and critic with FiLM and retained a 1.524%
  confirmed directional queue gain, while still failing the 10% threshold.
- H7 conditioned only the actor logits. It passed runtime mechanism diagnostics
  but won only 1/3 queue pairs and changed mean queue by -0.733% at screening.
- H8 completes the causal-location decomposition by conditioning only the critic.
  It is not a retune of H6 or H7.

## Frozen architecture

- Baseline: `Shared-PPO-LC` from H4.
- Candidate: `Shared-DBH-Critic-FiLM-PPO`.
- Actor: exact H4 shared actor, with the exact H4 traffic observation and no
  behavior input or behavior-dependent parameter.
- Critic control path: exact H4 shared critic control path.
- Behavior context: exact H6 six-dimensional context containing
  Calm/Neutral/Aggressive shares, entropy, observed indicator, and reliability.
- Critic conditioning: identity-initialized FiLM residual applied only to the
  critic hidden representation. The scale and shift output layer is zero
  initialized, and modulation is multiplied by audited reliability.
- At initialization and whenever reliability is zero, candidate value estimates
  equal the H4 critic values exactly.
- PPO clipped objective, pooled minibatches, per-intersection GAE, reward, phase
  action, OD, route paths, train/test lengths, and evaluation metrics remain
  unchanged.
- No actor behavior path, auxiliary reward, graph, attention, confidence branch,
  rerouting, route guidance, or dynamic assignment.

The candidate is a training-time context test. Because the actor never reads
behavior, success would support behavior-aware value estimation, not a claim that
the deployed actor directly adapts its phase choice to behavior state.

## Frozen seeds and lengths

- Smoke: seed 151, 1 episode, 300 train steps, and 300 test steps.
- Screening: seeds 151/152/153, 50 episodes, 3600 train steps, and 3600 test steps.
- Independent confirmation: seeds 161/162/163, 200 episodes, 3600 train steps,
  and 3600 test steps.
- Screening and confirmation seeds are disjoint from each other and from H1-H7.
- Interface: libsumo.
- Device: CUDA.
- Maximum parallelism: 2.

## Frozen entry checks

Before screening, tests and smoke must verify:

1. candidate actor parameters and outputs exactly equal the H4 actor for every
   behavior context;
2. zero-initialized candidate critic values equal H4 critic values;
3. zero-reliability fallback values equal H4 values after FiLM parameters become
   nonzero;
4. observed nonzero-reliability context produces gradients only through the
   critic behavior path;
5. no future behavior, reward, queue, or test information enters the context;
6. actor and critic parameters remain shared across intersections;
7. GAE boundaries remain per intersection before pooled minibatching;
8. action space, reward, OD, route paths, and evaluation metrics are unchanged;
9. no rerouting, route guidance, dynamic assignment, or harmful runtime error is
   present.

If any entry check fails, screening does not launch.

## Frozen screening decision

Advance only if all conditions hold:

1. candidate queue is better on at least 2/3 paired screening seeds;
2. mean travel-time degradation is no worse than 1%;
3. mean delay degradation is no worse than 1%;
4. mean throughput degradation is no worse than 1%;
5. critic behavior diagnostics pass; and
6. no harmful runtime error occurs.

The 10% queue target is reported at screening but is not required to enter
independent confirmation.

## Frozen confirmation decision

Confirmation succeeds only if all conditions hold:

1. mean queue reduction is at least 10%;
2. candidate queue is better on at least 2/3 paired confirmation seeds;
3. mean travel-time, delay, and throughput degradation are each no worse than 1%;
4. critic behavior diagnostics pass; and
5. no harmful runtime error occurs.

No seed, threshold, metric direction, architecture, FiLM scale, or diagnostic
criterion may change after results are inspected. All negative runs are retained.

## Diagnostics

Record critic FiLM scale/shift magnitude, reliability and observed/fallback
coverage, exact fallback value difference, value prediction error, explained
variance, advantage mean/std by observed versus fallback context, and the four
frozen control metrics. Reward is not used for cross-algorithm ranking.

