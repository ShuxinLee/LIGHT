# B27 incremental head-queue service over observed-history audit

Registered after B26 completed and before B27 implementation or execution. B26
reduced held-out queue-change MAE by 9.52% and changed one of twelve exploratory
action choices, but lowered action regret on only one of three touched evaluation
seeds. B27 is the final permitted reuse of this evaluation set. It asks whether
the B26 head-of-queue vType signal adds action-ranking value after the model already
receives the observed ten-second acceleration summary used by H20.

## Frozen comparison

- Dataset and split remain H20 simulator seeds 831/832/833 for fitting and the
  already-touched seeds 841/842/843 for exploratory evaluation.
- Both models receive identical current phase traffic, current-phase flags,
  history availability, and observed `accel_mean`, `accel_std`, and
  `deceleration_share` from the causal 290--300 s window.
- Both models reserve the same six additional slots. The control sets them to zero;
  the candidate fills them with the exact B26 head-of-queue behavior features.
- Use four disjoint action blocks, train-only uncentered scaling, ridge alpha 1 and
  lowest-action tie breaking. No model-family, window, feature or alpha sweep is
  allowed.

## Gate and terminal rule

All source/integrity checks must pass. The candidate must reduce held-out MAE by at
least 2%, reduce mean action-selection regret on at least two of three evaluation
seeds, and avoid regret deterioration above 5% of each seed's mean absolute
nonzero action effect. Passing authorizes only a newly registered counterfactual
validation with untouched simulator seeds. Failure closes current-state synthetic
vType feature engineering on the H20 dataset. In either case, these touched seeds
must not be reused for another feature proposal.

No simulation, policy training, reward/action/route change, seed removal, control
benefit claim or 10% claim is permitted in B27.
