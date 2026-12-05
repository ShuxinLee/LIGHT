# H24 analysis clarification before inspecting screen outcomes

No outcome-driven tuning. The protocol and every running configuration remain
frozen. This document clarifies arithmetic and a source-level metric limitation.

- Retain all three screen seeds1601-1603 and all three methods. Recompute queue
  and dimensionless delay from180 raw decision-boundary samples per run. Do not
  use training reward for method ranking.
- Report arithmetic method means and sample standard deviations (ddof=1).
  Aggregate lower-is-better gain is100*(baseline_mean-candidate_mean)/baseline_mean.
  Also retain every paired seed difference, per-seed percentage gain and seed
  win count. Do not replace aggregate gain with a selected seed or median.
- Apply every frozen gate literally. Paired safety means no extra collision or
  teleport starts against either neutral N-MPC or MP on any retained seed. The
  engineering audit's native-MP relative safety check also remains in force.
- Native travel time is a censored simulation statistic at1800s, not a fully
  drained trip outcome; throughput and travel time are descriptive guardrails.
- Independent audit must reproduce sample counts, raw means, aggregates, paired
  wins, guardrails, frozen hashes and every decision predicate separately.

## Metric-definition limitation found by inspecting unchanged source

`common/read_only_metrics.py` reads `world.get_info("lane_waiting_count")`.
`Intersection.observe` increments that count for vehicles with a recorded positive
waiting-history value, including previously stopped vehicles that now move. Its
detector uses the existing next-TLS distance filter. Thus the inherited label
"stopped vehicles" is inaccurate: this is a legacy detected waiting-history count
proxy, summed over incoming lanes per intersection. No reward or evaluator source
has been modified to hide this finding. Screen arithmetic and thresholds still
use exactly the unchanged common evaluator.

The delay remains a dimensionless incoming-road mean of lane speed-loss ratios,
not seconds per vehicle. Current H24 results cannot certify dual10% actual stopped
queue and delay acceptance, even if the exploratory proxy gate passes. Any final
validation needs a separately registered metric-definition/baseline audit and
fresh untouched test seeds. Requested departures/routes are fixed by input hash;
actual insertion time can differ because signal control changes available space.
