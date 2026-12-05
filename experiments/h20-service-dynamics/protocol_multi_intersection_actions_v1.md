# Multi-intersection action relevance, registered before implementation

Purpose: measure short-horizon action costs at multiple network locations. This
is not a learned controller and does not establish driving-behavior benefit.
Frozen baseline checkpoint: original S4 seed321 epoch200. Independent simulator
seeds821,822,823. No policy updates. Fixed paths, OD, departures, scale1, strict
3s yellow and0.5s stepping. Freeze config guard required, metadata seeds explicit.

For each seed capture600s baseline and exact control replay. Select sorted
intersection ranks0,5,10,15, independently of queue or observed outcomes. At300s
replace only that intersection's phase request for10s with baseline phase+1
modulo legal phase count. Four separate interventions per seed, not simultaneous
changes. All other requested actions and future background actions follow tape.
Total18runs:3*(capture+control+4interventions). Maximum2workers initially;3 only
after measured memory/process stability. Per-run timeout900s. Unique output,
config and log paths; controller lock; no retries or overwritten completed runs.

Before each run hash resolved config, seed/runtime/net/route/type definitions,
source modules and checkpoints. Require exact control replay and intervention
prefix through300s, only designated request differences during300-310s, executed
yellow durations3s, no collision or starting teleport and unchanged input hashes.
Retain every failure. Failed safety/integrity blocks outcome interpretation; do
not omit failed states/seeds from counts. No effective phase change is labeled
inconclusive, not a method failure. No search over time/target after inspecting
results. All interventions must finish before aggregate interpretation.

Outcomes: network queued-vehicle-seconds and recorded lane-average speed-loss
over300-360s, with identical sampling and definitions to the engineering probe.
Report raw paired costs/differences at all12seed-location pairs. These diagnostic
aggregates are not substitutes for final-test queue/delay. A changed action may
harm traffic; all signs retained. At least one nonzero cost change in each seed
and all integrity gates pass establishes measurable action relevance only.

After this batch, freeze an action-conditioned behavioral model contract using
only pre-action features. Executed-green predictive models cannot be blindly
queried for unobserved phases. Separate model fitting, action-ranking validation
and controller screening seeds. No reward/action changes. Whole-network model
screening requires a genuine update smoke and matched repaired-environment PPO;
this protocol does not authorize skipping these or claiming10percent gains.
