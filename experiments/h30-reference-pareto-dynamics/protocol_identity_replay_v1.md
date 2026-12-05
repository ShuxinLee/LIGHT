# H30B exact replay and causal features, before traffic

2026-10-06. Bind design_v1, architecture protocol, validation_plan_v1 AND v2
and h30a_architecture_report metric clarification. No predictive or control
result is used in this registration. Closed experiments remain closed.

## Falsifiable engineering hypothesis

Native libsumo save/load with RNG and17-digit precision, plus explicit Python
random/numpy states, world detector/history/trajectory caches and intersection
phase/observer state can reproduce the ORIGINAL reference continuation, not
just two equally biased replays. No change to original world/agent/trainer.
Failure means this paired collection mechanism is not established. No silent
unpaired substitute or relabeling software correctness as traffic benefit.

## Registered budget and stages

One fresh seed30100, one unchanged neutral N-MPC300s source,0.5s ticks,10s
decisions,3s strict yellow, all16 native4-action nodes. At every30decision
boundary snapshot, execute original20ticks and two restored identical-reference
20tick branches. Record the entire uninterrupted source FIRST, saving all30
boundary snapshots and its final state; only then execute both replays for
each snapshot and restore its saved final state after each pair. This prevents
an unverified load from altering any later source window. Maximum1800
simulatedticks/900physicalseconds
including branches, one worker, wall timeout900s. No interventions, training,
checkpoints, regression model fitting, holdout or formal inputs are used.

Before first engine start run software fixtures, protected old and H30A hash
checks, forbidden-setter scan; freeze actual new source/config/net/route/library
hashes, generated sim/world/neutral settings and command. Runtime files live in
the configured WSL-local directory; immutable network/route bytes are copied
there and verified. Generated path differences and serialization RNG/precision
options are explicit, not a change to demand/dynamics. Original input files
stay unchanged. Sync results to a unique repository output with SHA256 manifest;
never overwrite an old registration or run. Mutex plus exclusive claim prevent
duplicate launch. Failed output is retained, not automatically retried.

## Causal feature schema (frozen before collection)

Exactly12common columns as validation v1: Q/total incoming lane storage, native
dimensionless delay, mean negative SchemeA/200, changed-node fraction, mean
prospective effective green fraction after known pending/new yellow, moving
vehicles at distance<=speed*10s / current incoming count, candidate-served
fraction of those moving vehicles, mean affected receiver occupancy/capacity,
minimum affected receiver free-space fraction (clipped0..1), summed candidate
minus reference phase pressure/current count, candidate-served stopped/current
stopped count, candidate-minus-reference served stopped/current stopped count.
Denominators at least1, fixed lane storage=floor(length/7.5m), at least1.
Affected receivers are the union of both phases at changed nodes. No changed
nodes => occupancy0/free-space1; no phase pressure difference. Unknown firstTLS
attribution is retained as excluded, never fractionally assigned using future
route continuation. Current firstTLS movement on same incoming edge is intended
movement, not a label of actual future crossing. Current acceleration/gap are
recorded equally for both arms but do not add columns to the frozen12-feature
model. No history label, future departure/route file or branch outcome enters
the feature function.

Six behavior columns: signed served candidate-minus-reference calm/neutral/
aggressive moving and stopped counts divided by current total incoming count.
All zero and availabilityFALSE if any observed incoming vehicle lacks a known
vType or movement intent. Synthetic vType is privileged controlled input.
Do not use grid proportions as per-vehicle labels. Reference and counterfactual
vectors for cardinalities1/2/4/8/16 are recorded as features only, NOT executed
or treated as identified support. H30C remains separately registered.

## Required independent reconstruction and stop rules

Compare original versus A, original versus B and A versus B EVERY tick:
clock, all active vehicle identities/lane/position/speed/acceleration/gap,
actual departure/arrival identities, routes/types, native signal state and
phase/transition clock, full Python caches, rewards, actual queue and delay.
Clock/count/ID/action/phase/cache-structure exact; finite algebra tolerance1e-6.
Full Python cached numeric fields are required exact after restore. Verify
fresh reference action and12+6features before and after restore. Rerun native
planner sensing only read-only; prohibit branch-derived feature updates.
Reject any clock shortening, early green, nonzero collision/teleport, illegal
phase, route/type mismatch, missing RNGstate or changed input hash. Independently
rebuild node incoming SUM stopped(speed<0.1) then network mean16, lane-road-node
delay and original SchemeA algebra/20tick means from every recorded tick.
Keep all mismatches, windows, exclusions and missing rows. For a mismatch still
complete the bounded engineering budget to characterize failure, unless an
exception/safety error prevents execution; never use this data for fitting.

PASS requires all30complete windows/1800ticks, full engine/cache/RNG/source and
arithmetic checks, zero safety errors and feature availability correctly scoped.
PASS permits only separate actual registration of H30C per v1/v2; not action
value, closed-loop experiment,200ep or final dual10%. FAIL stops H30 paired
collection and produces an infeasibility report without repeating this batch.

Primary serialization source: https://sumo.dlr.de/docs/Simulation/SaveAndLoad.html
It documents RNG opt-in and unsaved model internal state. No assertion that
SUMO serialization is exact until this live gate passes. No Word/PDF produced.
