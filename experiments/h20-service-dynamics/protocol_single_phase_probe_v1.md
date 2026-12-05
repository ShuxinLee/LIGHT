# Single-phase paired intervention engineering probe

Registered 2026-09-12 before implementation or launch. This is an engineering
gate, not a learned-controller effectiveness study. Previous identical-action
replay passed at seed321, 600 seconds; predictive losses are not control gains.

## Frozen budget and intervention

Use fresh simulator seed811 and the original frozen S4 seed321 policy checkpoint.
Do not retrain. Three fresh-process runs, each 600 simulation seconds, sequential:
capture baseline tape, exact baseline replay, single-intervention replay.
Use the same fixed OD, departures, routes and repaired strict3s yellow/.5s step.
The target intersection is the lexicographically first intersection ID, selected
without inspecting traffic costs. At the decision boundary t=300 seconds only,
replace its baseline requested phase a with (a+1) modulo the existing legal
phase count for [300,310). All other requests follow the baseline tape, including
the target after t=310. No changes to phase definitions, reward or vehicle routes.
If 300 seconds is not an existing decision boundary or phase count <2, stop.

## Evidence recorded

Before launch hash runner, collectors, world, agent and trainer source, resolved
agent/world/trainer configuration, SUMO config, network, routes, vTypes and the
checkpoint copies. Log simulator version, seeds and effective strict signal
settings. Resolve dependencies; missing provenance blocks launch. Unique output
directory, no overwrite, status PID and independent logs, timeout900s per run.

Keep per-half-step action/state tape and compare the capture/exact replay over
the whole horizon. Intervention prefix through t=300 must match exactly. Verify
only the designated action requests differ during the declared interval; record
actual yellow transitions separately from requests. Preserve post-intervention
vehicle trajectory differences: those are outcomes, not route modifications.

Record network sum of vehicles with speed <0.1m/s every half step and integrate
over [300,360) as queued-vehicle-seconds. Record the repository's existing delay
metric definition unchanged, after checking how it is computed; label its units
and aggregation. Missing metric is unavailable, never substituted. This local
60s probe is not a final-test result. Report signed differences for both outcomes,
not a favorable-only percentage or a claim of learned behavior benefit.

## Gates and next step

Gate: exact replay and prefix PASS, only registered requests modified, strict
yellow maintained, unchanged hashes, finite outcomes, no collision or teleport
in any run. If intervention changes no executed phase, mark INCONCLUSIVE_NO_EFFECTIVE
INTERVENTION, not algorithm failure. Do not move the time or target after results.
Any failure retains all runs and blocks predictive-action ranking. A successful
probe authorizes separate registration of multi-state action-value collection,
not training or model selection. No use of held-out predictive trajectories as
policy-validation seeds. Budget limited to these three runs, no automatic retries.
