# H4 Parameter-Sharing Protocol

## Hypothesis

Homogeneous signalized intersections can learn a more sample-efficient policy when
they share PPO actor/critic parameters and pool on-policy experience. The expected
mechanism is reduced per-intersection data fragmentation, not a change to the traffic
state, PPO objective, reward, signal action, OD, or route paths.

## Frozen implementation

- Baseline: PPO-LC with one actor/critic per intersection.
- Candidate: Shared-PPO-LC with one actor/critic shared by all 16 intersections.
- Each intersection retains a separate rollout buffer.
- GAE is computed separately for each intersection trajectory, then samples and
  unnormalized advantages are pooled; advantage normalization occurs over the pooled
  batch. No return recursion crosses intersection boundaries.
- PPO clipped objective, optimizer settings, lane-count observation, reward Scheme A,
  signal-phase action, OD, route paths, 3600 train/test steps, CUDA, and libsumo remain
  unchanged.

## Frozen evaluation

- Smoke: seed 91, one episode, 300 train/test steps, both methods.
- Screening: seeds 91/92/93, 50 episodes, both methods.
- Screening gate: candidate queue wins in at least 2/3 paired seeds and mean travel
  time, delay, and throughput degradation is no worse than 1%.
- The 10% mean queue reduction remains aspirational and is not used to tune the gate.
- Confirmation, only if screening passes: unseen seeds 101/102/103, 200 episodes.
- Confirmation success: at least 10% mean queue reduction, at least 2/3 queue wins,
  and the same one-percent guardrails.

All negative runs are retained. Seeds, thresholds, metric directions, and route/action/
reward definitions must not be changed after observing results.
