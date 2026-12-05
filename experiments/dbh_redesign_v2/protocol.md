# DBH-DRL v2: Preregistered Screening Protocol

## Objective

Improve the frozen PPO signal-control baseline under the same Changsha 4x4 fixed-OD,
fixed-route, libsumo environment. The aspirational target is a 10% reduction in mean
queue length. The target does not authorize metric changes or result filtering.

## Frozen comparison groups

1. `PPO-LC`: current lane-count PPO baseline.
2. `PPO-ATS`: PPO with advanced traffic observation but no behavior context.
3. `DBH-FiLM-PPO`: PPO-ATS with reliability-aware behavior FiLM.
4. `DBH-Experts-PPO`: PPO-ATS with behavior-conditioned residual experts.

## Invariants

- OD, route edges, departure times, action space, action interval, yellow time, reward,
  train/test duration, interface, and evaluation code are identical across groups.
- `only_signal_control=true`; route guidance, rerouting, EMV injection/preemption,
  dynamic assignment, behavior reward, graph, and confidence legacy modules are off.
- Every run uses an isolated prefix, log, output directory, and status row.

## Screening

- Episodes: 50.
- Seeds: 51, 52, 53.
- Primary metric: final-test average queue length, lower is better.
- Secondary metrics: travel time and delay (lower), throughput (higher).
- Advance rule: queue wins in at least 2/3 paired seeds, no harmful runtime error,
  and no more than 1% mean degradation in travel time or delay.

## Confirmation

- Episodes: 200.
- Fresh seeds: 61, 62, 63.
- Re-run PPO-LC and the best one or two screened candidates.
- Report paired seed differences, mean/std, and all failures.

## Success interpretation

- `TARGET_MET`: queue improves by at least 10% and secondary guardrails pass.
- `PROMISING`: queue improves by 3-10% with guardrails passing.
- `MARGINAL`: improvement is positive but below 3%.
- `NOT_SUPPORTED`: guardrails fail or paired results are inconsistent.

