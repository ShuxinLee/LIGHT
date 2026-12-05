# H16 Frozen Protocol: Intersection-Specific Critic Heads

## Falsifiable hypothesis

The fully shared H4 critic must fit value functions from intersections with
different local traffic distributions. H15 shows that adding local capacity to
both actor and critic is harmful. H16 isolates the remaining explanation:
intersection-specific value heads may improve advantage estimation while the
decentralized actor remains the exact H4 shared policy.

The prediction is that `Shared-PPO-LocalCriticHeads` will reduce mean test queue
relative to the exact `Shared-PPO-LC` baseline in at least two of three paired
screening seeds without violating the frozen guardrails. Failure to satisfy that
rule falsifies this particular critic-personalization hypothesis.

## Frozen intervention

- Baseline: exact H4 `Shared-PPO-LC`.
- Candidate: `Shared-PPO-LocalCriticHeads`.
- Actor: exact shared H4 actor, with no local actor parameter or identifier input.
- Critic: exact shared H4 `fc1` and `fc2` trunk plus one scalar output head per
  linked intersection.
- Initialization: every local critic head is copied exactly from the H4 critic
  output head. Candidate and baseline values are therefore equal before learning.
- Routing: an internal intersection rank selects the critic head for value
  estimation and training; rank is not appended to the observation.
- GAE: computed separately for each intersection before pooled PPO updates.
- Advantage normalization: unchanged global pooled normalization from H4.
- PPO clipped objective, optimizer settings, update interval, action definition,
  reward, OD, route paths, and evaluation metrics: unchanged.
- Behavior state, graph context, recurrence, future information, route inputs,
  auxiliary losses, and actor personalization: disabled.

## Mechanism diagnostics

The candidate must record and pass all of the following:

1. one shared actor and one shared critic trunk;
2. 16 distinct scalar critic heads, one per linked intersection;
3. exact baseline/candidate actor and value equality at initialization;
4. exact rollout value/next-value and training-time critic-head routing;
5. finite per-head parameters and finite values;
6. nonzero learning in the local heads after smoke;
7. measurable head divergence after learning without actor divergence;
8. baseline isolation from every H16 marker and local-head module.

Smoke effectiveness must not be compared.

## Frozen experiment matrix

- Smoke: seed 311, 1 episode, 300 train steps, 300 test steps,
  `max_parallel=1`.
- Screening: seeds 311/312/313, 50 episodes, 3600 train steps, 3600 test steps,
  `max_parallel=2`.
- Independent confirmation: seeds 321/322/323, 200 episodes, 3600 train steps,
  3600 test steps, `max_parallel<=2`, only if screening passes.

## Frozen screening gate

Screening advances only if all conditions hold:

1. the candidate wins average queue length in at least 2/3 paired seeds;
2. mean travel-time degradation is no worse than 1%;
3. mean delay degradation is no worse than 1%;
4. mean throughput degradation is no worse than 1%;
5. all local-critic-head diagnostics pass;
6. baseline isolation and fixed-route signal-only boundaries pass;
7. no harmful runtime error occurs.

The 10% queue reduction remains the frozen independent-confirmation target, not
an optimization objective and not a reason to select seeds or discard runs.

## Stop rules

- A failed smoke or static audit blocks screening.
- A failed screening gate rejects H16 and leaves confirmation unauthorized.
- Partial screening or confirmation metrics are not interpreted.
- All failed and negative runs are retained.
