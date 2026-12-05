# H33B1 Causal Telemetry Source Gate

Freeze new source/test/reviewer/this protocol and H33A source/protected SHA before
source execution. No traffic, native world launch, fit, teacher or heldout read.
Software seed33100 only; CPUone thread; source suite and independent review each
<=180s. Exclusive outputs at dbh_h33/causal_source_v1; no overwrite/rerun PASS.

Source hypotheses: current firstTLS intent is explicit, not actual future turn;
actual incoming-edge->unique controlled internal via observes a crossing; a
direct receiving-lane jump may only use the PRIOR observed intended link and
current receiver, no route continuation. Moving within an incoming edge, changes
in firstTLS, green and disappearance alone NEVER count as discharge. A mismatch
between previous intent and actually observed via is recorded, not silently
claimed equal. Coverage gates in a future live protocol must address mismatches.

Observed stopped duration sums only intervals with both endpoints observed
stopped(speed<.1). Preserve accumulated observed duration across intervening
motion; consume it only for CURRENT stopped vehicles. First observation0 is a
lower bound, not historical stopping time. Missing vehicle labels contribute0.
Actual telemetry must be consecutive0.5s ticks; any sampling gap fails instead
of extrapolating stopped duration from distant endpoints.

Receiver is current SUMO lane.getLastStepOccupancy PERCENT divided by100, not
time occupancy from an induction loop or an invented storage/headway parameter.
Source: https://sumo.dlr.de/docs/TraCI/Lane_Value_Retrieval.html . No claim this
threshold bounds downstream future space or joint physical safety.

Metrics reconstruct incoming stopped SUM per node, mean16nodes; signed
lane-road-node speed-loss delay, negatives retained. Unknown current incoming
intent, ambiguous controlled link/via or incomplete receiver data fail explicitly.
No missing-data exclusions or topology-proportional fabricated vehicle labels.

PASS: all software fixtures, independent explicit event/duration/feature/metric
equations and native static mapping checks pass; all protected/source SHA match.
Only then implement/freeze a separately registered actual live H33B2 harness.
This gate never authorizes traffic or learning. One local versioned source-only
recovery at most on evidenced engineering failure; preserve original failure.
