# H12 Centralized-Critic Global-Context Protocol

## Hypothesis

The H4 parameter-shared actor may already extract the useful local control signal,
while its local-only critic remains partially informed about simultaneous congestion
at the other 15 intersections. A training-only centralized critic that receives one
fixed, synchronized network summary may reduce value-estimation error and improve the
shared policy without changing decentralized signal actions.

## Frozen intervention

- Baseline: `Shared-PPO-LC`, the exact H4 parameter-shared PPO implementation.
- Candidate: `Shared-CentralizedCritic-PPO`.
- Actor: exactly the H4 actor with local lane-count/phase input only. It receives no
  global context during training or testing.
- Local state: the exact H4 feature vector `s_i^t`.
- Global context: `g^t = (1 / N) * sum_j s_j^t`, computed elementwise from all linked
  intersections at the same rollout index.
- Candidate critic input: `[s_i^t, g^t]`.
- The existing local critic columns initialize exactly as H4. Only the added global
  context columns are zero-initialized, preserving the initial H4 value function.
- Current and next global contexts are built separately from synchronized current and
  next rollout states. GAE remains separate per intersection before pooled training.
- No attention, graph convolution, recurrence, learned pooling, behavior input, or
  intersection identity embedding is authorized.
- PPO clipped objective, optimizer settings, rollout interval, reward Scheme A,
  signal-phase action, OD, route paths, train/test steps, CUDA, and libsumo remain
  unchanged.

## Frozen diagnostics and entry gate

- Baseline actor and critic initial outputs must match the H4 implementation exactly.
- Candidate actor must be structurally and numerically identical to H4 and must not
  receive global context.
- Global context must be synchronized, finite, and nonconstant during the smoke run.
- The candidate critic global-context columns must receive nonzero gradients and
  become nonzero after a smoke optimizer update.
- Baseline logs must contain no H12 provider or centralized-critic marker.
- Fixed-route, signal-only, no-reroute, no-route-guidance, no-dynamic-assignment, and
  harmful-error checks must pass.
- The smoke probe may use the same symmetric short-run optimizer-update override for
  both methods if required to exercise an update; formal settings remain unchanged.
- Smoke effectiveness is not compared.

## Frozen evaluation

- Smoke: seed 231, one episode, 300 train/test steps, both methods,
  `max_parallel=1`.
- Screening: paired seeds 231/232/233, 50 episodes, both methods,
  `max_parallel=2`.
- Screening gate: candidate queue wins in at least 2/3 paired seeds; mean travel-time,
  delay, and throughput degradation is no worse than 1%; all mechanism, isolation,
  boundary, and harmful-error checks pass.
- The 10% mean queue reduction remains aspirational and is not a tuning objective.
- Confirmation, only if screening passes: unseen paired seeds 241/242/243,
  200 episodes, both methods.
- Confirmation success: at least 10% mean queue reduction, at least 2/3 queue wins,
  the same one-percent guardrails, complete mechanism evidence, and no harmful error.

All negative runs are retained. Seeds, thresholds, metric directions, aggregation,
route/action/reward definitions, and the actor architecture must not be changed after
observing results.
