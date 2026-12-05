# H21 live trace gate

PASS for the frozen trace gate, not service prediction or controller efficacy.

Command: WSL tc_cu128 Python, SUMO_HOME=/usr/share/sumo,
`python scripts/run_h21_live_trace.py` from repository root.
Outputs: outputs/behavior_signal_summary/dbh_h21/live_trace_v1/.

| Seed | Simulation steps | Intersections | Confirmed crossings | Unknown/lane changes | Reward checks | Max error | Child wall seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
|904|1200|16|3690|5763|19184|0|23.021|
|905|1200|16|3697|5620|19184|0|23.075|

Each step0.5s;600s per run. Every intersection has positive confirmed crossings.
Both harness decisions: clean=true,yellow=true,hashes_unchanged=true,trace_pass=true.
Logs have no matches for Traceback/Killed/TypeError/OutOfMemory/CUDA error.
Final real WSL Python process query empty; both child and controller exited.
Initial WSL available18929MB,swap0. Two workers. No model fitting/policy update.

Unknown/lane changes11383 are not discharges and not automatically missing-crossing
events: attribution requires further audit. Endpoint signal states do not establish
uncensored saturation observations. No model labels generated; no vType feature
collected by this observer. It covers all incoming vehicles rather than top10.

Base scheme_a replay is exact on observed cached lane statistics. Agent stay bonus,
reward scaling, planning-time predicted queue/speed and temporal aggregation are not
validated by this gate. Do not call this a full online reward/rollout validation.

Next: register a bounded all-movement eligibility and unresolved-transition audit,
using route-consistent observational matching (never route mutation), explicit
coverage and demand/receiving censorship. Then assess trainable sample counts before
any service fitting. Do not convert unknowns into zeros. Preserve these seeds as
engineering data, not independent formal tests. Final dual10% acceptance untested.
