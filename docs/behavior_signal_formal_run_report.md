# Behavior Signal Formal Run Report

## Current Stage

Stage 5D: Changsha changsha4x4 formal experiment execution.

## Network

- Network: changsha4x4
- SUMO net: data/raw_data/changsha4x4/changsha4x4.net.xml
- Interface: traci
- Signal intersections: J15, J16, J17, J18, J19, J20, J21, J23, J24, J25, J28, J3, J37, J4, J6, J7

## Behavior Data

- Formal behavior mix: data/behavior/changsha/grid_time_style_distribution_wide_formal.csv
- Intersection mapping: data/behavior/changsha/intersection_grid_mapping.csv
- simulation_start_time: 2022-02-07 07:15:00
- Readiness: PASS before preflight.

## Experiment Groups

1. FixedTime
2. MaxPressure
3. DQN
4. DQN + Behavior State
5. DQN + Behavior State + Behavior Reward
6. BHA-DDQN full

All groups keep `only_signal_control=true` and `disable_route_guidance=true`.

## Formal Parameters

- Seeds: 42, 43, 44
- episodes: 100
- steps: 3600
- test_steps: 3600
- Output root: outputs/behavior_signal_formal/changsha

## Preflight Result

Preflight used seed 42 with episodes=1, steps=300, test_steps=300.

- FixedTime: COMPLETED
- MaxPressure: COMPLETED
- DQN: COMPLETED
- DQN + Behavior State: COMPLETED
- DQN + Behavior State + Behavior Reward: COMPLETED
- BHA-DDQN full: COMPLETED

Status file: outputs/behavior_signal_summary/changsha_preflight_status.csv

During preflight, no observation shape, reward shape, or action space error was found in the completed runs. The logs confirmed `only_signal_control=True` and `disable_route_guidance=True`.

## Formal Run Result

Stage 5D-Run started the formal Changsha long-run script.

- Expected formal runs: 18
- Status file: outputs/behavior_signal_summary/formal_changsha_run_status.csv
- Status file found: yes
- Controller process: scripts/run_changsha_formal_experiments.ps1
- Current observed status: running
- COMPLETED: 2
- RUNNING: 1
- PENDING: 15
- FAILED: 0
- SKIPPED: 0

Observed completed runs:

- formal_changsha_1_fixedtime_seed42: COMPLETED
- formal_changsha_2_maxpressure_seed42: COMPLETED

Observed running run:

- formal_changsha_3_dqn_seed42: RUNNING, episode 8/100 completed in the latest observed BRF log.

Stage 5D-Monitor latest check:

- Controller PID 35656 is still running.
- Status counts: COMPLETED=2, RUNNING=1, PENDING=15, FAILED=0.
- Current running prefix: formal_changsha_3_dqn_seed42.
- Latest observed episode: 8/100 completed.
- No traceback, observation shape, reward shape, or action space error was found in the checked log tail.
- Logs still confirm `only_signal_control=True` and `disable_route_guidance=True`.

Stage 5D-Monitor-2 latest check:

- Controller PID 35656 is still running.
- Status counts remain: COMPLETED=2, RUNNING=1, PENDING=15, FAILED=0.
- Current running prefix: formal_changsha_3_dqn_seed42.
- Latest completed episode observed in BRF log: 8/100.
- The run has not entered group 4 (DQN + Behavior State) yet, so behavior_data loading for groups 4-6 has not been exercised in the formal long run at this checkpoint.
- No traceback, observation shape, reward shape, or action space error was found in the checked log tail.
- Logs still confirm `only_signal_control=True` and `disable_route_guidance=True`.

Stage 5D-Monitor-2 follow-up check at 2026-05-28 23:17:28 +08:00:

- Controller PID 35656 is still running.
- Status counts remain: COMPLETED=2, RUNNING=1, PENDING=15, FAILED=0.
- Current running prefix: formal_changsha_3_dqn_seed42.
- Running log: outputs/behavior_signal_formal/changsha/formal_logs/formal_changsha_3_dqn_seed42.log.
- Latest completed episode confirmed in BRF log: 8/100. The formal log tail has reached the following episode's Step #3600, but no episode 9 completion line was written at this checkpoint.
- The formal run has not entered group 4 yet; behavior_data loading for groups 4-6 has not been exercised in this long run checkpoint.
- No traceback, observation shape, reward shape, or action space error was found in the checked log tail.
- Logs still confirm `only_signal_control=True` and `disable_route_guidance=True`.

The preflight runtime indicates that the full 6 groups x 3 seeds x 100 episodes x 3600 steps job is a long-running compute task that should be launched intentionally from the generated script:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_changsha_formal_experiments.ps1
```

Formal run status file after execution:

outputs/behavior_signal_summary/formal_changsha_run_status.csv

## Summary Outputs

After formal runs finish, collect results with:

```powershell
D:\Anconda\envs\libsignal_bha\python.exe scripts\collect_behavior_signal_results.py --mode formal --city changsha --input_dir outputs/behavior_signal_formal/changsha --output_dir outputs/behavior_signal_summary/formal_changsha
```

Expected outputs:

- outputs/behavior_signal_summary/formal_changsha/summary_by_seed.csv
- outputs/behavior_signal_summary/formal_changsha/summary_mean_std.csv
- outputs/behavior_signal_summary/formal_changsha/summary_improvement.csv

Stage 5D-Check regenerated these summary files before formal runs existed, so they were empty. Stage 5D-Run must regenerate them after the formal 18-run status reaches completion. No missing result should be imputed.

## Next Gate

Stage 5E should not start until the formal 18-run status file reports the required runs as COMPLETED and the summary CSV files have been generated from formal outputs.

## Stage 5D-GPU-Speedup CPU Formal Abort

The CPU formal Changsha run was stopped before completion because the DQN baseline was too slow for practical completion of all 18 formal runs.

Abort snapshot before stopping:

- Abort status: ABORTED_FOR_GPU_SPEEDUP.
- Controller PID: 35656.
- Running child process: python.exe for `formal_changsha_3_dqn_seed42`.
- Current run at abort: `formal_changsha_3_dqn_seed42`.
- Latest observed episode at abort: 70/100.
- Status counts at abort: COMPLETED=2, RUNNING=1, PENDING=15, FAILED=0.
- Completed runs before abort:
  - `formal_changsha_1_fixedtime_seed42`
  - `formal_changsha_2_maxpressure_seed42`
- Formal CPU outputs are preserved under `outputs/behavior_signal_formal/changsha`.
- The aborted CPU outputs must not be used as formal results or mixed with GPU formal outputs.

Reason for abort:

- The active environment used `torch 2.1.1+cpu`, so DQN did not use the available NVIDIA GPU.
- The DQN implementation created CPU tensors and CPU models directly in `agent/dqn.py`.
- DQN updates are frequent in the current training loop: 3600 simulation steps per episode, 10-step action interval, 16 intersections, and model updates after the learning-start threshold.
- The current CPU DQN seed was still on episode 70/100 after more than one day, making the full 6 groups x 3 seeds formal plan impractical on the current setup.

Next gate:

- Build an isolated GPU environment and run GPU smoke/benchmark tests before restarting any formal experiments.
- Stage 5E remains blocked until a complete, non-aborted formal result set is generated and summarized.
