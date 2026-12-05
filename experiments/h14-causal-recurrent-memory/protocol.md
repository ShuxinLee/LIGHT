# H14 Causal Recurrent Memory Protocol

## Falsifiable hypothesis

The retained H4 shared PPO policy sees only the current local control feature.
H11 showed that one manually chosen one-step delta is insufficient, while H12
and H13 showed that adding concurrent global or one-hop spatial context is not
reliably beneficial. H14 tests whether a learned causal summary of each
intersection's own observation history improves queue control without changing
the environment, reward, action, OD, or route paths.

## Frozen comparison

- Baseline: exact `Shared-PPO-LC` from H4.
- Candidate: `Shared-Recurrent-PPO`.
- Behavior input: disabled in both methods. H14 is a backbone test. A later
  behavior-conditioning test is permitted only if H14 passes independent
  confirmation.
- Reward: unchanged Scheme A.
- Action: unchanged local signal-phase choice.
- OD and route paths: unchanged and hash-audited.
- PPO clipped objective, GAE definition, formal optimizer schedule, train/test
  steps, and evaluation metrics: unchanged.

## Frozen recurrent mechanism

- Each intersection owns separate actor and critic recurrent hidden states.
- Input at decision time is the exact H4 local feature; no neighbor, route,
  future, reward, return, or evaluation information is available.
- Actor and critic use separate one-layer GRUs with hidden width 32.
- The GRU hidden state feeds a bias-free residual head into the H4 actor logits
  and H4 critic value. Residual heads are initialized to zero, preserving exact
  H4 outputs at initialization while leaving a learnable temporal path.
- Hidden states reset at every environment episode and never cross intersections.
- Rollouts store the pre-action actor/critic hidden states used to produce the
  old action probability and value.
- Training uses contiguous per-intersection sequences of 16 decision steps,
  never crossing episode boundaries. Recomputed PPO probabilities must use the
  stored sequence-start hidden state. GAE remains per intersection before pooling.
- Smoke may set `update_interval=16` symmetrically for both methods solely to
  exercise optimizer and recurrence integration. Formal screen and confirmation
  retain the exact H4 update interval.

## Frozen diagnostics and entry gate

The candidate must log finite hidden states, nonconstant hidden-state trajectories,
zero cross-intersection and cross-episode carryover, exact action/rollout hidden
consistency, nonzero learned recurrent-residual norms after smoke optimization,
baseline isolation, and signal-only boundaries. Smoke effectiveness is not compared.

## Frozen experiment matrix

- Paired smoke: seed 271, 1 episode, 300 train steps, 300 test steps,
  `max_parallel=1`.
- Screening: seeds 271/272/273, 50 episodes, 3600 train/test steps,
  `max_parallel=2`.
- Independent confirmation: seeds 281/282/283, 200 episodes, 3600 train/test
  steps, `max_parallel=2`, only if screening passes.

## Frozen decision rules

Screening passes only if:

1. Queue improves in at least 2/3 paired seeds.
2. Mean travel-time, delay, and throughput degradation is no worse than 1%.
3. All recurrent diagnostics, baseline isolation, fixed-route, and signal-only
   checks pass.
4. No harmful runtime error occurs.

Independent confirmation additionally requires at least 10% mean queue reduction.
The 10% value is an aspirational preregistered validation threshold, not a tuning
objective. All negative runs are retained. No result-dependent seed, metric,
threshold, hidden width, sequence length, or optimizer change is permitted.
