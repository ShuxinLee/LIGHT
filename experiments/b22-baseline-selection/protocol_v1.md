# B22 strong-baseline selection, before behavior modules

User redirects research: suspend H21, do not add modules until baselines verified.
Candidate set: Fixed-Time, MaxPressure, SOTL, DQN, PressLight, PPO/IPPO,
PPO-LC (matched lane-count observation), Shared-PPO-LC. Last pair isolates sharing
more closely; all8are complete implementations, not claims about pure optimizer.
FRAP/other multiagent architectures are deferred until phase/interface audit,
not silently counted as completed baselines.

Use current repaired S4 Changsha4x4 network, spatially heterogeneous synthetic
vehicle route input, fixed departures/OD/paths,demand1,0.5s simulator ticks,
strict3s yellow and10s decision periods. This is not real-observed or all networks.
Historical pre-repair metrics and behavior-enhanced methods cannot determine winner.
Do not change original reward: DQN/PPO scheme_a, PressLight native pressure;
heuristics do not optimize learning rewards. Differences must be reported.
All behavior state/reward/gates/graph/confidence and emergency controls disabled.

Stage1smoke: seed1101,1episode600s train plus600s final test for learned methods;
heuristics test-only600s. Learning-start32decisions,batch32,update_interval32
for smoke only; buffer256. Verify actual optimizer calls AND parameter changes,
16agents/4phase actions, output uniqueness, no fatal errors, no collisions or
teleports. Smoke settings are NOT efficacy screening settings. Never rank smokes.
Native reward and safety executor remain unchanged. No model warm-start.
One failed method does not license changing its reward or hiding it. Record failure.

Stage2draft: learned methods50episodes*3600s, final3600s; seeds1111/1112/1113.
Heuristics one3600s evaluation per same seed, no fictional learning budget.
Original resolved algorithm hyperparameters retained; all compute budgets reported.
Formal config freeze and smoke audit must pass before scheduling this stage.
Stage3draft: leading learned candidates200episodes, independent1121/1122/1123,
plus heuristic comparators on same eval seeds. Freeze checkpoint selection and
distinct evaluation random streams before formal execution. Do not select seeds.

Primary queue and dimensionless speed-loss delay, both lower better. Per-method
mean/sample std and paired seeds; safety eligibility first. Report Pareto set when
queue and delay trade off; no forced unique winner. Descriptive balanced score can
be mean of queue/PPO and delay/PPO ratios, lower better, but never replaces both
metrics or hides travel time/throughput costs. Reward excluded from ranking.
Final baseline nomination requires independent confirmation, not smoke or history.

Two workers default; no auto increase. Unique config/sim/output/log, exclusive
controller and per-run claim; skip completed, no overwrites or broad reruns.
Training resources compared by simulator seconds, decisions and actual updates,
not equalizing algorithms by fake optimizer step counts. Keep negative evidence.
