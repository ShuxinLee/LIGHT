# B26 head-of-queue behavior service-value audit

Registered after B25 failed and before B26 analysis code was executed. B25 showed
that aggregate action-aligned vType composition reduced prediction error but did
not change any held-out action choice. B26 tests a narrower mechanism: behavior
parameters of vehicles that are actually queued near the stop line may describe
phase startup and discharge potential better than aggregate phase composition.

## Scope and provenance

- No simulation, policy update, reward change, action change, route mutation or
  seed replacement is permitted.
- Reuse only the frozen H20 96-outcome counterfactual dataset. Fit on simulator
  seeds 831/832/833 and evaluate on 841/842/843.
- Evaluation seeds 841/842/843 are already touched. This is exploratory and can
  authorize only a fresh independent counterfactual validation, never PPO training.
- SUMO vTypes and their parameters are controlled synthetic oracle inputs, not
  calibrated field behavior.

## Frozen representation

Both models use the same four disjoint action blocks, train-only uncentered
standardization and ridge alpha 1 used in B25. The traffic-only model reserves six
zero behavior slots. The candidate fills those slots from vehicles on incoming
lanes served by the candidate phase at exactly 300 s.

For each incoming lane, select at most the three vehicles nearest the stop line
that are no farther than 80 m upstream and have speed no greater than 2 m/s. The
six behavior-only features are: Calm, Neutral and Aggressive fractions among lane
leaders; Calm and Aggressive fractions among all selected near-queue vehicles; and
the mean controlled service index `sqrt(accel / 2.4) / tau`, divided by the neutral
index. An empty service set maps to six zeros. The window, speed threshold, depth,
profile parameters and formula are frozen here before execution.

Every selected vehicle must belong to the reconstructed candidate phase, have a
known route-file vType and satisfy the frozen distance/speed rules. Network lane
lengths, route types, captures, phase map, protocol and code are hashed.

## Outcome and gate

The target is the H20 paired change in network mean stopped count over 300--600 s.
Report held-out MAE and per-seed action-selection regret. Pass only if all integrity
checks pass, held-out MAE is at least 2% lower than traffic-only, action regret is
lower on at least two of three evaluation seeds, and no seed's regret deterioration
exceeds 5% of its mean absolute nonzero action effect.

Failure closes the current-state head-of-queue vType service branch. Passing
authorizes only fresh counterfactual validation on new simulator seeds. It does not
authorize PPO training, a control-benefit claim or a 10% claim.
