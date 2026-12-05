# H29A Prototype Implementation Check

2026-10-04. Result: **PASS_ARCHITECTURE_ONLY**.

## Pre-edit scan and scope

- Repository: LibSignal-master, not the older app cwd project.
- Main folders: agent, common, configs, data, generator, scripts, tests, trainer,
  world and utils/traffic.
- Signal entry: run.py, trainer, world/world_sumo.py and registered agents.
- Legacy routing entry: world/world_sumo.py and EMVroute. Existing disabled-route
  boundaries are retained; raw run.py defaults contain legacy task naming and
  must not be used as a safe new experiment command.
- Current active training command: none. Last H28 collection used
  `python -u scripts/run_h28_prefix_count_validation.py --stage holdout --all --max-parallel 2`.
  This is recorded history, NOT a command to execute again.
- Config structure: layered YAML model/trainer/world includes. Native
  configs/tsc/mplight.yml has grid-specific phase_pairs; it is not a valid
  four-phase mapping without a dedicated compatibility adapter.
- New files: one pure layout/Q-model module, its test suite and H29 design,
  primary-source, settings and architecture-protocol records.
- Modified files: research-state.yaml, findings.md, research-log.md only.
- Unmodified: existing agents, world, trainer, reward adapter, configs/tsc,
  road network, OD/route, vTypes, past experiment outputs, retired/formal seeds.
- Risks: phase order, motion attribution, sparse/privileged behavior labels,
  changed reward generators, and claiming architecture tests as traffic evidence.

## Executed verification

```text
wsl.exe -d Ubuntu-20.04 --cd <actual-repository-WSL-path> --exec
/home/lee/anaconda3/envs/tc_cu128/bin/python -m unittest discover
-s tests -p test_h29_movement_competition.py -v

Ran 19 tests in 2.140s
OK
```

Covered: four-phase correspondence, no layout mutation, read-only masks, wrong
action maps, duplicate links, sixteen-node/four-action Q shape, initial neutrality,
parameter equality, baseline isolation, missing behavior, behavior/no-behavior
gradients, movement/phase permutations, padded phases, one valid phase, illegal
phase sets, wrong mask type, nonfinite traffic, malformed behavior and one finite
synthetic optimizer update.

The WSL launcher printed its existing localhost-proxy warning; the suite itself
reported no failures. No traffic process or control reward was exercised.

## Still unverified

Actual SUMO sixteen-node action map, motion/label attribution, live feature
collector, common reward equality, PFRL DoubleDQN wrapper, real optimizer/update
schedule, safe exploration, controller locking, smoke and traffic performance.
These are pending, not passed. The current code is not registered as an agent and
cannot be described as a completed training implementation or final algorithm.

The architecture acceptance record was saved after these synthetic prototype
tests, not claimed as preregistered traffic validation. No traffic data was used.

The same heartbeatdbh was reactivated for the new bounded integration direction,
preserving its thread/name and using a temporary180min quota-aware schedule.
Toolconfirmed ACTIVE; no duplicate. Shared short remaining10% and weekly53%,
short reset2026-10-04T17:11:01Z; defer new implementation/simulation below15%.
Final real WSL query: no experiment/controller/SUMO/test process,18897MiB available,
swap0. No new simulation or old-branch recovery was launched.
