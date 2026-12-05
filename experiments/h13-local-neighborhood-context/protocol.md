# H13 Protocol: Topology-Local Neighborhood Context

## Status

Selected after H12 independent confirmation; protocol frozen before implementation.

## Falsifiable hypothesis

The network-wide elementwise mean used only by the H12 critic diluted spatially
actionable information. A parameter-shared PPO policy that receives a strictly
one-hop, topology-local mean of neighboring intersection states in both actor and
critic should reduce queue relative to `Shared-PPO-LC` under paired unseen seeds.

The hypothesis is rejected if the candidate fails the frozen paired queue gate,
violates any one-percent guardrail, or cannot demonstrate synchronized, causal,
read-only use of the frozen road-network adjacency.

## Mechanistic rationale

- H4 retained a reproducible 3/3 queue improvement from parameter sharing.
- H6 retained the strongest confirmed directional effect, but the gain was only
  1.524% and behavior conditioning did not reach the frozen target.
- H12's dense global context was active yet lost queue in 0/3 confirmation seeds.
- Prior network-level TSC work motivates communication among physically adjacent
  intersections. H13 tests the smallest topology-aligned version of that idea;
  it is not a graph-attention or global-state experiment.

## Frozen comparison

- Baseline: `Shared-PPO-LC`, exact H4 implementation and hyperparameters.
- Candidate: `Shared-LocalNeighbor-PPO`.
- Local observation: exact H4 lane-count state.
- Neighbor context for intersection i: degree-normalized elementwise mean of the
  current local states of its directly connected signalized intersections,
  excluding i itself.
- Adjacency: one-hop physical connectivity read once from the frozen SUMO network;
  the union of incoming and outgoing direct connections, made symmetric.
- Actor input: `[local_state, neighbor_mean]`.
- Critic input: `[local_state, neighbor_mean]`.
- The H4 local actor and critic modules are reused. Only added neighbor-context
  first-layer columns are new, bias-free, and initialized to zero so the initial
  policy and value function exactly match H4.
- Current and next neighbor contexts are constructed separately at matching
  rollout indices. GAE remains per intersection before pooled PPO minibatching.
- Action-time joint observations are supplied through a candidate-only read-only
  trainer hook. The baseline execution path must remain byte-for-byte isolated
  from H13 context construction.
- No behavior input, learned attention, learned adjacency, recurrence, pressure
  residual, reward coupling, route information, or future state is authorized.
- PPO objective, optimizer schedule, reward Scheme A, signal-phase action, OD,
  route paths, train/test metrics, libsumo interface, and CUDA device are unchanged.

## Frozen seeds and lengths

- Smoke: paired seed 251, 1 episode, 300 train steps, 300 test steps.
- Screening: paired seeds 251/252/253, 50 episodes, 3600 train/test steps.
- Independent confirmation: paired seeds 261/262/263, 200 episodes, 3600
  train/test steps.
- Screening and confirmation max parallelism: 2.
- Smoke max parallelism: 1.
- Screening seeds cannot be reused for confirmation.

The smoke may use a symmetric candidate/baseline `update_interval=16` only to
exercise optimizer-update diagnostics. Formal 50/200-episode configs must retain
the exact inherited H4 optimizer schedule.

## Frozen entry gates

Before smoke:

1. the frozen roadnet and route hashes match the research state;
2. all 16 linked intersections are represented in the adjacency;
3. adjacency is finite, binary, symmetric, has no self-loop and no isolated node;
4. every adjacency edge corresponds to direct physical road connectivity;
5. baseline and candidate use identical OD, route, reward, action, seeds, and
   evaluation metrics;
6. the initial candidate actor logits and critic values exactly equal H4 outputs;
7. H13 source, configs, runner, analyzer, tests, and hashes are frozen before smoke;
8. only the candidate can invoke the joint-observation hook.

After smoke, screening is authorized only if:

- both runs complete without harmful runtime errors;
- synchronized action-time and rollout-time neighbor contexts agree;
- context is finite and nonconstant and includes only frozen one-hop neighbors;
- actor and critic neighbor-column norms become nonzero after an optimizer update;
- actor outputs respond to a nonzero neighbor-context probe;
- the baseline log and model remain isolated from H13 markers and parameters;
- fixed OD, fixed route paths, signal-only action, and Scheme A reward checks pass.

Smoke effectiveness is not compared.

## Frozen decisions

Screening advances only if the candidate wins queue in at least 2/3 paired seeds,
mean travel-time, delay, and throughput degradation are each no worse than 1%,
all mechanism/isolation/boundary diagnostics pass, and harmful-error count is zero.

Independent confirmation succeeds only with at least 10% mean queue reduction,
at least 2/3 paired queue wins, the same one-percent guardrails, complete mechanism
and boundary diagnostics, and zero harmful runtime errors. Ten percent remains an
aspirational preregistered target, not a tuning objective. All negative runs remain.

## Required diagnostics

Record adjacency size, degree distribution, connected components, linked
intersections, context temporal variance, action-time/rollout-time consistency,
actor and critic neighbor-column norms, actor logit shift, critic value shift,
per-intersection action distributions, and the four frozen control metrics.
Reward is not used for cross-method ranking.
