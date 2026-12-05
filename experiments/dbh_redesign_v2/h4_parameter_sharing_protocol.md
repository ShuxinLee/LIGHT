# H4 Parameter-Sharing Protocol

## Motivation

The Changsha 4x4 experiment instantiates 16 independent PPO agents. The trainer
records one transition per intersection at every decision but calls `train()` on
each independent agent. Each policy must therefore collect its own 1024-step
rollout, fragmenting experience across geometrically similar intersections.

H4 tests centralized parameter sharing with decentralized signal-phase actions.
It does not introduce graph communication, global observations, reward changes,
route changes, or joint action selection.

## Trigger and timing

Implement H4 only after the complete H1-H3 frozen batch is analyzed. This
protocol and its seeds are frozen before H2/H3 outcomes are known.

## Methods

1. **Independent PPO-LC:** reproduce the current strongest baseline on the H4
   seeds with one actor/critic and rollout buffer per intersection.
2. **Shared PPO-LC:** use one actor, one critic, and one pooled on-policy buffer
   across all 16 intersections. Every intersection still observes only its local
   incoming lane counts and selects its own local phase.
3. **Shared DBH-FiLM-PPO:** add the six-value reliability-aware behavior context
   to the shared PPO-LC backbone through identity-initialized FiLM.

The shared methods must aggregate transitions before optimization. Merely sharing
network references while retaining racing or repeatedly-cleared buffers is not a
valid implementation.

## Frozen data split

- Screening episodes: 50
- Screening seeds: 91, 92, 93
- Confirmation episodes: 200
- Confirmation seeds: 101, 102, 103
- Train/test steps: 3600/3600
- Interface/device: libsumo/CUDA
- Parallelism: 2 unless an audited resource change is made

## Comparisons and gates

### H4a: sample-efficiency effect

Compare Shared PPO-LC with Independent PPO-LC by paired seed. Advance H4a if:

1. Queue improves in at least two of three seeds.
2. Mean travel-time, delay, and throughput degradation is no worse than 1%.
3. No harmful error or action-distribution collapse occurs.

### H4b: incremental behavior effect

Compare Shared DBH-FiLM-PPO with Shared PPO-LC by paired seed. Behavior
conditioning is supported only if:

1. Queue improves in at least two of three seeds.
2. Mean queue improvement is at least 0.5%.
3. Mean travel-time, delay, and throughput degradation is no worse than 1%.

The 0.5% incremental floor prevents a numerically negligible behavior effect from
being presented as the source of a larger parameter-sharing gain.

## Implementation invariants

- Local observation and local signal-phase action at execution time.
- PPO clipped objective unchanged.
- Existing `scheme_a` reward unchanged.
- Fixed OD and route paths.
- No rerouting, route guidance, dynamic assignment, graph attention, or global
  state input.
- One optimizer update per pooled rollout; no duplicate update caused by the
  trainer's per-agent `train()` loop.
- Save/load must preserve one shared actor and critic without file races.
- All unfavorable seeds and failed attempts remain in the status file.

## Interpretation

If Shared PPO-LC improves but Shared DBH-FiLM-PPO does not improve over it, the
gain belongs to parameter sharing rather than driving-behavior information. A
behavior-aware main-method claim would then remain unsupported.
