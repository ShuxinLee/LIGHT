# Action relevance: paired replay feasibility gate

Registered before implementation/launch. Current source scan finds no repository
save/load-state path in the inspected world and behavior modules. Python strict
transition target/elapsed/green action and phase-time state exist separately from
SUMO. Therefore do not claim that a SUMO-only checkpoint restores the controller.

Use independent fresh-process replays from start, not partial state restoration.
Budget: two identical frozen-policy instrumentation runs, seed321, horizon600s,
0.5s step, strict3s yellow, no PPO update. This seed is engineering-only, not a
new independent effectiveness sample. First capture a deterministic per-step
action tape; second execute that exact tape from reset with the same seed and
inputs. Do not sample policy actions in the second replay. No phase interventions
until identical-action replay passes.

Record/hash every half-step's simulation time, actual TLS states, sorted vehicle
IDs, lane IDs, positions, speeds and route edges, plus controller transition
target/elapsed/green-action/current-phase-time. Compare first and second replay
at every step (floats tolerance1e-9); compare departure/arrival and physical-event
sequences too. Match input/checkpoint hashes. Any mismatch blocks causal pairing,
retains both logs and requires diagnosed engineering recovery, not rerunning until
luck produces a match. No rewards or existing action definitions are changed.

If PASS, separately freeze fresh seed/times/intersections and phase alternatives
for a paired intervention study. Same prefix, single legal phase intervention,
same future background action tape, strict yellow preserved. Evaluate short-horizon
traffic cost differences rather than labeling prediction score itself a value.
The predictive model has only executed-green observations; unsupported action
inputs and post-action covariates require explicit handling before model ranking.
This protocol does not yet authorize interventions, long training or a10% claim.
