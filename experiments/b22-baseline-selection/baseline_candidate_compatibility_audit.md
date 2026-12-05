# B22 baseline candidate compatibility audit

## Included in matched-budget screening

FixedTime, MaxPressure, SOTL, DQN, PressLight, PPO, PPO-LC and Shared-PPO-LC.
The last three are PPO configurations that test observation/parameter-sharing
choices, so the study must not describe all eight as independent algorithm families.

All included candidates completed process/interface smoke after the isolated SOTL
checkpoint adapter. The common evaluator passed for all eight. Learned policies
are not ranked by one-episode smoke, and their smoke teleport events remain recorded.

## Audited but deferred

- FRAP: existing `configs/tsc/frap.yml` defines eight `grid4x4` phase pairs, while
  the repaired Changsha scenario exposes four actions at every controlled junction.
  The current network name also has no registered FRAP signal mapping. A defensible
  mapping requires a separate movement/phase audit; copying the example grid mapping
  would not be a valid baseline.
- MPLight: it shares the same eight-pair assumption and builds one shared agent from
  that mapping. It is deferred for the same reason.
- SAC: no `configs/tsc/sac.yml` or other reproducible SAC configuration was found.
  Its implementation additionally multiplies the native queue reward by12 and needs
  a dedicated configuration/update smoke before complete-method comparison.
- CoLight and other graph/multi-agent implementations are outside this bounded
  baseline round because no current repaired-network interface audit exists.

Deferred means not yet comparable, not method failure. No algorithm code, action,
reward or route was changed during this audit.
