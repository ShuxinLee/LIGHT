# H15 Partial Parameter-Sharing Protocol

## Status

Selected and protocol-frozen after H14 screening; not implemented and not launched.

## Falsifiable hypothesis

The exact H4 fully shared PPO backbone may gain sample efficiency while losing
intersection-specific representational capacity. A small zero-initialized local
adapter at each intersection should preserve the shared trunk and pooled learning,
while allowing stable local specialization. If this explanation is correct,
`Shared-PPO-LocalAdapters` should reduce queue relative to `Shared-PPO-LC` on at
least two of three paired screening seeds without violating the one-percent
travel-time, delay, or throughput guardrails.

## Why this is orthogonal

H10-H14 changed the information supplied to the policy or critic through pressure,
temporal delta, global context, one-hop context, or recurrence. H15 does not add
traffic, behavior, neighbor, future, route, return, or outcome information. It
changes only the sharing granularity of the H4 actor and critic.

## Frozen comparison

- Baseline: exact H4 `Shared-PPO-LC`.
- Candidate: `Shared-PPO-LocalAdapters`.
- Shared components: the complete H4 actor and critic trunks and their pooled PPO
  update remain shared across all 16 intersections.
- Local components: one actor adapter and one critic adapter per intersection.
- Adapter location: residual branch from the second hidden representation to the
  actor logits or scalar critic value.
- Adapter form: `B_i(tanh(A_i h_i))`, with rank 4.
- Initialization: `A_i` uses the frozen standard linear initialization; `B_i` is
  initialized exactly to zero. Candidate logits and values must therefore equal
  the paired H4 baseline before learning.
- No adapter bias, behavior input, agent-ID feature concatenation, graph context,
  recurrence, auxiliary loss, reward shaping, or action masking is permitted.
- Per-intersection GAE is computed before pooled advantage normalization, exactly
  as in H4. Each pooled sample retains its intersection index so training routes it
  through the same local adapter used at action time.
- PPO clipped objective, optimizer settings, update interval, lane-count state,
  Scheme A reward, signal-phase action, OD, route paths, evaluation metrics, CUDA,
  and libsumo remain unchanged.

## Frozen implementation constraints

1. There is one shared actor trunk object and one shared critic trunk object.
2. There are exactly 16 distinct actor adapters and 16 distinct critic adapters.
3. Adapter rank is fixed at 4; no rank or scale sweep is allowed.
4. All shared and local parameters are optimized in the same frozen PPO update.
5. Rollout records include intersection identity only for internal adapter routing;
   identity is not added to the traffic observation.
6. Action-time, value-time, and training-time adapter indices must agree exactly.
7. Baseline code, configuration, random-number stream, and logs remain isolated
   from all H15 adapter modules and markers.

## Frozen stages and seeds

- Smoke: seed 291, one episode, 300 train steps, and 300 test steps, both methods.
- Screening: paired seeds 291/292/293, 50 episodes, 3600 train steps, and 3600
  test steps, both methods.
- Independent confirmation, only if screening passes: paired seeds 301/302/303,
  200 episodes, 3600 train steps, and 3600 test steps, both methods.
- Maximum parallelism: 1 for smoke and 2 for screening or confirmation.
- No screening seed may be replaced or reused for confirmation.

## Entry gate

Before screening, the paired smoke and static audit must show:

1. exact candidate/baseline logits and values before the first update;
2. one shared actor/critic trunk and 16 distinct local adapter pairs;
3. finite nonzero actor and critic adapter norms after the smoke update;
4. finite nonzero adapter-induced logit and value shifts after learning;
5. correct and consistent intersection routing in action, rollout, and training;
6. per-intersection GAE boundaries before pooled optimization;
7. baseline isolation and no harmful runtime error;
8. fixed OD, route hashes, reward, signal action, and signal-only boundaries.

Smoke effectiveness must not be compared.

## Frozen screening decision

Screening advances only if all conditions hold:

1. candidate queue wins in at least two of three paired seeds;
2. mean travel-time degradation is no worse than 1%;
3. mean delay degradation is no worse than 1%;
4. mean throughput degradation is no worse than 1%;
5. local-adapter diagnostics and baseline isolation pass;
6. no harmful runtime error or fixed-boundary violation is present.

The 10% queue reduction is aspirational and is not used to tune H15.

## Frozen confirmation decision

Confirmation succeeds only with at least 10% mean queue reduction, at least two
of three paired queue wins, the same one-percent guardrails, valid adapter
diagnostics, and no harmful runtime error. All negative and interrupted runs are
retained. No threshold, seed, metric direction, route, action, reward, adapter
rank, or optimizer setting may change after runtime output is observed.

## Interpretation boundary

H15 is a backbone test of partial parameter sharing, not evidence that behavior
state is useful. Behavior conditioning may be combined with this backbone only
after untouched independent confirmation validates H15. A negative H15 result
rejects this fixed rank-4 local-residual design, not every selective-sharing method.
