# Orthogonal Follow-up Protocol if H2/H3 Fail

## Trigger

Run this protocol only if neither DBH-FiLM-PPO nor DBH-Experts-PPO passes the
frozen initial screening gate. The trigger is evaluated after all seeds
51/52/53 complete and the blind analyzer produces its decision.

## Motivation

H2 and H3 both inherit the advanced traffic state tested by H1. H1 has now been
rejected on all three paired screening seeds. A failure of H2 or H3 would
therefore confound behavior conditioning with the failed state expansion. The
follow-up isolates behavior conditioning while restoring the exact PPO-LC
traffic observation.

## Frozen hypothesis H5

**Reliability-aware FiLM on the frozen PPO state:** keep the original incoming
lane-count traffic observation and the original PPO objective, reward, action,
OD, and route paths. Provide behavior composition through a separate six-value
context `[calm, neutral, aggressive, entropy, reliability, observed]`. Apply an
identity-initialized FiLM residual to the original PPO hidden representation.

The control branch must be architecturally identical to the reproduced PPO-LC
baseline at initialization. Behavior reliability depends on observed/fallback
status and trip count; high entropy alone must not imply low confidence.

## Unseen data split

- Screening episodes: 50
- Screening seeds: 71, 72, 73
- Confirmation episodes: 200
- Confirmation seeds: 81, 82, 83
- Train/test steps: 3600/3600
- Interface/device: libsumo/CUDA

Seeds 51/52/53 and 61/62/63 are not used to select H5. The follow-up seeds are
frozen before H2/H3 outcomes are observed.

## Comparisons

1. Reproduce PPO-LC on seeds 71/72/73.
2. Run PPO-LC-Reliability-FiLM on the same seeds.
3. Pair all metrics by seed.

## Screening gate

Advance only if all conditions hold:

1. Queue improves in at least two of three paired seeds.
2. Mean travel-time degradation is no worse than 1%.
3. Mean delay degradation is no worse than 1%.
4. Mean throughput degradation is no worse than 1%.
5. No harmful run error occurs.

The aspirational 10% mean queue reduction is reported but is not used to alter
the model, seeds, metric direction, or stopping rule after results are seen.

## Prohibited changes

- No reward modification.
- No action-space modification.
- No OD or route-path modification.
- No rerouting, route guidance, or dynamic assignment.
- No seed replacement or deletion of unfavorable runs.
- No reuse of H5 screening seeds for final confirmation.
