# B25 phase-vType action-value information audit

Registered after B24 completed and before the B25 analysis code was executed.
B24's direct phase-behavior actor residual failed its paired control screen. This
audit asks the narrower prerequisite question: do the exact current phase-level
vType features used by B24 add action-ranking information beyond the matched
traffic state?

## Scope and provenance

- No simulation, PPO update, reward change, action change, route mutation or seed
  replacement is permitted.
- Reuse the frozen H20 counterfactual action dataset only: simulator seeds
  831/832/833 for fitting and 841/842/843 for evaluation, four intersections and
  four legal phase actions per state, for 96 action outcomes.
- The evaluation seeds were already inspected by the earlier H20 history audit.
  B25 is therefore an exploratory diagnostic, not independent confirmation. A
  positive result can authorize only a fresh independently registered action-value
  validation; it cannot authorize PPO training or a control-effectiveness claim.
- Vehicle type is read from the fixed controlled synthetic route file and is an
  `ORACLE_SYNTHETIC_TYPE` feature, not a calibrated field observation.

## Frozen representations

Both models use the H20 four disjoint action blocks and ridge alpha 1. Each block
contains an intercept, the 16 phase traffic variables, four current-phase flags,
three history-availability variables and six reserved behavior slots. Traffic-only
sets all six slots to zero. The phase-vType model fills four slots for the candidate
phase with Calm/Neutral/Aggressive counts divided by 20 and a nonempty indicator;
the final two slots remain zero. Counts are clipped at 1 exactly as in B24.

Incoming lanes are reconstructed from the immutable network connections and the
previously audited phase-state map. The vehicle multiset at decision time 300 s is
read from the saved pre-action capture; every phase count must equal the previously
stored `phase_traffic.count`. Every vehicle ID must map to one of the three frozen
vTypes. Any mismatch stops the audit.

## Outcome and fitting

The primary target remains the H20 paired change in network mean stopped count over
300--600 s relative to the shared baseline continuation. Fit once on seeds
831--833, evaluate once on 841--843, use train-only uncentered standardization and
ridge alpha 1, and break exact predicted ties by the lowest action ID. Report
held-out MAE, per-seed action-selection regret, matrix rank and conditioning.

## Exploratory gate

The phase-vType representation passes only if all integrity checks pass, held-out
MAE is at least 2% lower than traffic-only, mean action regret is lower on at least
two of three evaluation seeds, and no seed's regret deterioration exceeds 5% of
its mean absolute nonzero action effect. Failure stops this representation branch.
Passing authorizes only a fresh independent counterfactual validation with new
simulator seeds. It does not authorize B24 recovery, PPO training or a 10% claim.

