# Stage 5D-GPU-Speedup Report

## 1. CPU Formal Run Status

The previous Changsha CPU formal run was stopped intentionally and preserved for audit only.

- Status: ABORTED_FOR_GPU_SPEEDUP
- Controller PID: 35656
- Running prefix at abort: formal_changsha_3_dqn_seed42
- Latest observed progress: episode 70/100
- Status counts after abort:
  - COMPLETED: 2
  - ABORTED_FOR_GPU_SPEEDUP: 1
  - PENDING: 15
  - RUNNING: 0
  - FAILED: 0
- Preserved CPU output directory: outputs/behavior_signal_formal/changsha
- Preserved CPU status file: outputs/behavior_signal_summary/formal_changsha_run_status.csv

The aborted CPU outputs must not be mixed into formal GPU summaries or used as final formal results.

## 2. Slowdown Diagnosis

The observed slowdown is consistent with the DQN training hot path rather than SUMO alone:

- The CPU run reached only formal_changsha_3_dqn_seed42 after completing FixedTime and MaxPressure.
- DQN performs many small optimizer updates across 16 intersections.
- With steps=3600 and action_interval=10, each episode has about 360 decision points per intersection.
- With update_model_rate=4 and 16 agents, this can produce a large number of small CPU tensor updates per episode.
- The replay buffer reaches buffer_size=20000 around the middle of training, after which deque + random.sample adds sampling overhead.

SUMO/TraCI remains a possible bottleneck, but DQN CPU tensor creation and replay sampling were clear low-risk optimization targets.

## 3. Code Changes

- agent/dqn.py now supports configurable device selection:
  - use_gpu=true and CUDA available: cuda
  - otherwise: cpu fallback
- agent/bha_ddqn.py now supports the same device handling.
- Model and target model are moved to the selected device.
- Batch tensors and action inference tensors are created on the selected device.
- Model loading uses map_location.
- agent/replay_buffer.py adds a fixed-size ring replay buffer with numpy index sampling.
- agent/__init__.py imports torch before gym-based agents and treats missing torch_scatter as optional for unrelated CoLight imports.

No action space, observation construction, reward formula, route guidance, reroute, assignment, or EMV logic was changed.

## 4. GPU Environment

- Environment name: libsignal_bha_gpu
- Python path: D:\Anconda\envs\libsignal_bha_gpu\python.exe
- Python version: 3.10.20
- numpy: 1.23.5
- pandas: 1.5.3
- gym: 0.25.0
- torch installed in GPU env: 2.12.0+cpu
- CUDA available in torch: False
- Detected GPU by nvidia-smi: NVIDIA GeForce RTX 5070 Ti, driver 595.79, 16303 MiB

CUDA PyTorch installation is blocked at the package download step:

- pip install from https://download.pytorch.org/whl/cu128 repeatedly failed with ConnectionResetError 10054.
- conda install from pytorch/nvidia channels previously failed with ProxyError.
- Tsinghua pytorch-wheels cu128 index did not expose a matching torch wheel.

Because torch.cuda.is_available() is False, GPU formal training is not allowed yet.

## 5. GPU Scripts And Outputs

Added GPU-isolated configs and scripts:

- configs/experiments_behavior_signal_changsha_gpu/
- configs/tsc/exp_changsha_gpu_*.yml
- scripts/run_changsha_gpu_smoke.ps1
- scripts/run_changsha_gpu_speed_benchmark.ps1
- scripts/run_changsha_formal_experiments_gpu.ps1

GPU output isolation:

- GPU formal output root: outputs/behavior_signal_formal_gpu/changsha
- GPU status file: outputs/behavior_signal_summary/formal_changsha_gpu_run_status.csv
- GPU summary root: outputs/behavior_signal_summary/formal_changsha_gpu

## 6. GPU Smoke And Benchmark

- GPU smoke result: blocked/skipped because torch.cuda.is_available() is False.
- GPU benchmark result: skipped rows written to outputs/behavior_signal_summary/changsha_gpu_speed_benchmark.csv.

Current benchmark file records:

- DQN: SKIPPED_CUDA_UNAVAILABLE
- BHA-DDQN: SKIPPED_CUDA_UNAVAILABLE

## 7. Recommendation

Do not restart the full 18-run formal experiment until CUDA PyTorch is installed successfully in libsignal_bha_gpu and the GPU smoke test passes.

Recommended next environment action:

```powershell
D:\Anconda\envs\libsignal_bha_gpu\python.exe -m pip install --force-reinstall --no-deps torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128 --trusted-host download.pytorch.org
D:\Anconda\envs\libsignal_bha_gpu\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

If the network continues to reset the connection, download the matching cp310 win_amd64 CUDA wheel from a stable network and install it locally with pip.

## 8. Stage Gate

- GPU formal run allowed: No
- Stage 5E allowed: No
- Blocking item: CUDA-enabled PyTorch is not installed successfully in libsignal_bha_gpu.

## 9. Verification

Commands completed:

```powershell
D:\Anconda\envs\libsignal_bha\python.exe -m py_compile agent\__init__.py agent\dqn.py agent\bha_ddqn.py agent\replay_buffer.py scripts\collect_behavior_signal_results.py
D:\Anconda\envs\libsignal_bha_gpu\python.exe -m py_compile agent\__init__.py agent\dqn.py agent\bha_ddqn.py agent\replay_buffer.py scripts\collect_behavior_signal_results.py
D:\Anconda\envs\libsignal_bha\python.exe -m unittest tests.test_bha_ddqn tests.test_behavior_reward tests.test_behavior_state_observation tests.test_behavior_interface tests.test_only_signal_control tests.test_experiment_configs tests.test_formal_experiment_freeze
D:\Anconda\envs\libsignal_bha_gpu\python.exe -m unittest tests.test_bha_ddqn tests.test_behavior_reward tests.test_behavior_state_observation tests.test_behavior_interface tests.test_only_signal_control tests.test_experiment_configs tests.test_formal_experiment_freeze
```

Verification result:

- py_compile: PASS in both CPU and GPU environments.
- unittest suite: PASS in both CPU and GPU environments.
- GPU smoke: BLOCKED because CUDA torch is not installed.
- GPU benchmark: SKIPPED_CUDA_UNAVAILABLE rows written.

## 10. Stage 5D-GPU-InstallFix

Current GPU environment check before reinstall:

- Python: D:\Anconda\envs\libsignal_bha_gpu\python.exe
- torch before uninstall: 2.12.0+cpu
- torch.version.cuda before uninstall: None
- torch.cuda.is_available before uninstall: False
- GPU detected by nvidia-smi: NVIDIA GeForce RTX 5070 Ti, driver 595.79, 16303 MiB

Actions performed:

```powershell
D:\Anconda\envs\libsignal_bha_gpu\python.exe -m pip uninstall -y torch torchvision torchaudio
D:\Anconda\envs\libsignal_bha_gpu\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --timeout 300 --retries 10
```

Result:

- CPU torch was successfully uninstalled.
- CUDA 12.8 PyTorch installation failed.
- Failure type: repeated `ConnectionResetError 10054` while connecting to `https://download.pytorch.org/whl/cu128`.
- After the failed install, torch is not installed in `libsignal_bha_gpu`.
- GPU smoke was not run because CUDA torch is still unavailable.
- GPU benchmark was not run again because CUDA torch is still unavailable.

Offline installation recommendation:

Download the matching Windows Python 3.10 CUDA wheel from a stable network, then install from the local file:

```powershell
D:\Anconda\envs\libsignal_bha_gpu\python.exe -m pip install "D:\path\to\torch-2.11.0+cu128-cp310-cp310-win_amd64.whl"
D:\Anconda\envs\libsignal_bha_gpu\python.exe -m pip install torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
D:\Anconda\envs\libsignal_bha_gpu\python.exe -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

If torchvision/torchaudio are blocked by the same network issue, they can be skipped for LibSignal DQN/BHA-DDQN because the project does not use them in this workflow. The required gate is a CUDA-enabled `torch` import with `torch.cuda.is_available() == True`.

Stage gate after install fix:

- CUDA torch installed: No
- GPU smoke allowed: No
- GPU formal run allowed: No
- Stage 5E allowed: No

## 11. Stage 5D-WSL-GPU-Smoke

WSL GPU environment:

- Environment name: tc_cu128
- Python path: /home/lee/anaconda3/envs/tc_cu128/bin/python
- torch: 2.12.0+cu130
- torch.version.cuda: 13.0
- torch.cuda.is_available(): True
- GPU: NVIDIA GeForce RTX 5070 Ti
- CUDA tensor test: PASS
- SUMO Python tools: traci/sumolib/libsumo import OK
- SUMO binary observed during smoke: Eclipse SUMO 1.19.0

Additional WSL runtime packages installed for smoke compatibility:

- pfrl 0.4.0, installed with `--no-deps` to avoid touching CUDA torch
- lmdb 2.2.0
- duckdb, pyarrow, hdbscan, joblib, pyproj, scikit-learn, scipy

WSL smoke script:

- scripts/run_changsha_gpu_smoke_wsl.sh
- Output root: outputs/behavior_signal_formal_wsl_gpu/changsha
- Log root: outputs/behavior_signal_formal_wsl_gpu/changsha/gpu_smoke_logs

Smoke results:

- DQN smoke: PASS
  - Prefix: gpu_smoke_wsl_changsha_3_dqn
  - Log: outputs/behavior_signal_formal_wsl_gpu/changsha/gpu_smoke_logs/gpu_smoke_wsl_changsha_3_dqn.log
  - Device lines confirm `device=cuda` for ranks 0-15.
  - `only_signal_control=True` and `disable_route_guidance=True` confirmed.
  - No observation shape, reward shape, or action space error was found.
- BHA-DDQN smoke: NOT PASSED
  - Prefix: gpu_smoke_wsl_changsha_6_bha_ddqn
  - Log: outputs/behavior_signal_formal_wsl_gpu/changsha/gpu_smoke_logs/gpu_smoke_wsl_changsha_6_bha_ddqn.log
  - behavior_data initialized successfully.
  - `only_signal_control=True` and `disable_route_guidance=True` confirmed.
  - The process stalled after world initialization, before BHA-DDQN device lines were written.
  - The stalled Python process used high memory, so the WSL smoke process was stopped to avoid exhausting memory.
  - No observation shape, reward shape, or action space traceback was found in the available log.

Stage gate after WSL smoke:

- WSL GPU benchmark allowed: No
- GPU formal run allowed: No
- Stage 5E allowed: No
- Blocking item: BHA-DDQN WSL GPU smoke did not complete; investigate the stall/high-memory point before benchmark or formal.

## 12. Stage 5D-WSL-GPU-BHA-Diagnosis

Scope:

- Diagnose the BHA-DDQN WSL GPU smoke stall without changing algorithm, action, observation, or reward formulas.
- Keep WSL GPU outputs isolated under `outputs/behavior_signal_formal_wsl_gpu/changsha`.

Full behavior file diagnosis:

- Config diagnosed: `configs/tsc/exp_changsha_gpu_6_bha_ddqn_full.yml`
- Behavior file: `data/behavior/changsha/grid_time_style_distribution_wide_formal.csv`
- Behavior file size: about 820 MB
- Estimated rows: 7,157,757
- Last successful diagnostic step: `initialized_behavior_loader`
- Memory at script start: about 564 MB RSS
- Memory after project/config imports: about 608 MB RSS
- Memory after `BehaviorLoader`: about 2,642 MB RSS
- The diagnostic timed out before `BehaviorProvider`, `World`, or `BHADDQNDevice` initialization. The bottleneck is therefore the full behavior CSV load/index path, not BHA-DDQN CUDA forward.

Filtered behavior file:

- Script: `scripts/filter_changsha4x4_behavior_mix.py`
- Output file: `data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_filtered.csv`
- Report: `outputs/behavior_signal_summary/changsha4x4_behavior_filter_report.txt`
- Input rows: 7,157,757
- Filtered rows: 6
- Mapping intersections: 16
- Unique mapped grid pairs: 15
- Filtered grid pairs covered: 5
- Target time bins requested: 7 (`07:00` through `08:30`, including the formal one-hour window)
- Filtered time bins covered: 5 (`07:15`, `07:30`, `07:45`, `08:00`, `08:15`)
- `calm_share + neutral_share + aggressive_share`: exactly 1.0 for retained rows
- Missing grid/time rows were not fabricated. Missing intersections/times continue to use the existing default behavior fallback in `BehaviorProvider`.

Filtered BHA initialization diagnosis:

- Config diagnosed: `configs/tsc/exp_changsha_gpu_filtered_6_bha_ddqn_full.yml`
- Behavior loader rows: 6
- Behavior provider index size: 6
- Mapping size: 16
- `World` initialized successfully.
- `BHADDQNDevice` printed `device=cuda`.
- Reset and one action inference completed successfully.
- Peak observed RSS during diagnostic: about 1,021 MB
- Peak observed CUDA reserved memory: about 34 MB

WSL filtered GPU smoke:

- Script: `scripts/run_changsha_gpu_smoke_wsl.sh`
- Tested groups:
  - DQN baseline: `exp_changsha_gpu_smoke_3_dqn`
  - DQN + Behavior State: `exp_changsha_gpu_filtered_smoke_4_dqn_behavior_state`
  - DQN + Behavior State + Reward: `exp_changsha_gpu_filtered_smoke_5_dqn_behavior_state_reward`
  - BHA-DDQN full: `exp_changsha_gpu_filtered_smoke_6_bha_ddqn_full`
- DQN baseline smoke: PASS
- DQN + Behavior State smoke: PASS
- DQN + Behavior State + Reward smoke: PASS
- BHA-DDQN full smoke: PASS
- Logs confirm `device=cuda` for all DQN/BHA-DDQN agent ranks.
- Logs confirm `BehaviorData enabled=True` for behavior-aware groups.
- Logs confirm `only_signal_control=True` and `disable_route_guidance=True`.
- No observation shape, reward shape, or action space error was found.
- SUMO logs include `tcpip::Socket::recvAndCheck @ recv: peer shutdown` at shutdown after step 300; the Python runs still exited successfully and wrote final metrics, so this is treated as a normal TraCI close artifact for the smoke stage.

Stage gate after WSL BHA diagnosis:

- WSL GPU benchmark allowed: Yes, for speed diagnosis.
- GPU formal run allowed: Not yet; benchmark should be run first to confirm whether the remaining bottleneck is SUMO/TraCI or learning code.
- Stage 5E allowed: No.

## 13. Stage 5D-Formal-Behavior-Subset

Reason:

- The smoke-only filtered file `data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_filtered.csv` covers only 5 of 15 mapped behavior grid pairs and 6 rows, so it is not suitable as a final formal behavior input.
- A new formal subset was built from the full Changsha formal behavior mix without fabricating missing grid-time rows.

Time-window selection:

- Script: `scripts/select_changsha4x4_behavior_time_window.py`
- Candidate output: `outputs/behavior_signal_summary/changsha4x4_behavior_time_window_candidates.csv`
- Report: `outputs/behavior_signal_summary/changsha4x4_behavior_time_window_report.txt`
- Mapped grid pairs scanned: 15
- Mapped behavior rows scanned from full mix: 118,519
- Candidate windows evaluated: 54,181
- Selected `simulation_start_time`: `2023-04-29 01:00:00`
- Selection basis: highest coverage ratio. Peak-period candidates were not close to the maximum coverage; the best peak coverage was substantially lower than the selected window.

Formal subset:

- Script: `scripts/build_changsha4x4_formal_behavior_subset.py`
- Subset file: `data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_subset.csv`
- Missing report: `outputs/behavior_signal_summary/changsha4x4_formal_behavior_subset_missing.csv`
- Subset report: `outputs/behavior_signal_summary/changsha4x4_formal_behavior_subset_report.txt`
- Mapped grid count: 15
- Covered grid count: 14
- Covered grid-time pairs: 48
- Total possible grid-time pairs: 75
- Coverage ratio: 0.64
- Total trip count in subset: 92
- Subset rows: 48
- Share-sum bad rows: 0
- Missing grid-time pairs: 27
- Missing rows were not fabricated. Existing `BehaviorProvider` fallback remains responsible for missing intersection/time queries.

Formal subset configs:

- `configs/experiments_behavior_signal_changsha_gpu_formal_subset/`
- `configs/tsc/exp_changsha_gpu_formal_subset_4_dqn_behavior_state.yml`
- `configs/tsc/exp_changsha_gpu_formal_subset_5_dqn_behavior_state_reward.yml`
- `configs/tsc/exp_changsha_gpu_formal_subset_6_bha_ddqn_full.yml`

Stage gate after formal subset:

- WSL GPU formal preflight allowed: Yes, subject to user acceptance that the best available subset still has 27 missing grid-time pairs.
- Full GPU formal run allowed: Not yet; run formal preflight first.
- Stage 5E allowed: No.

## 14. Stage 5D-Formal-TimeWindow-Decision

Reason:

- The coverage-best subset selected `2023-04-29 01:00:00`, which has the strongest behavior-data coverage but is a weekend late-night/early-morning window.
- This is not representative enough for the paper-facing main urban signal-control experiment, so coverage-best is retained as a supplementary robustness window rather than the main formal window.

Decision outputs:

- All scored candidates: `outputs/behavior_signal_summary/changsha4x4_time_window_decision_all.csv`
- Coverage top 20: `outputs/behavior_signal_summary/changsha4x4_time_window_decision_top20_coverage.csv`
- Peak top 20: `outputs/behavior_signal_summary/changsha4x4_time_window_decision_top20_peak.csv`
- Demand top 20: `outputs/behavior_signal_summary/changsha4x4_time_window_decision_top20_demand.csv`
- Decision report: `outputs/behavior_signal_summary/changsha4x4_time_window_decision_report.md`

Candidate comparison:

- Coverage-best: `2023-04-29 01:00:00`
  - coverage_ratio: 0.64
  - covered_grid_count: 14 / 15
  - covered_grid_time_pairs: 48 / 75
  - total_trip_count: 92
  - peak window: No
  - weekend: Yes
- Peak-best by coverage: `2023-09-08 18:00:00`
  - coverage_ratio: 0.3867
  - covered_grid_count: 13 / 15
  - covered_grid_time_pairs: 29 / 75
  - total_trip_count: 34
  - peak window: Yes
  - weekend: No
- Demand-best: `2023-04-29 01:00:00`
  - coverage_ratio: 0.64
  - total_trip_count: 92
  - peak window: No
- Formal-score-best across all windows: `2023-04-29 01:00:00`
  - score: 0.5992
  - peak window: No

Recommended main formal window:

- `2023-09-08 18:30:00`
- Rationale: highest formal score among peak-period windows, selected for better paper-facing traffic-period representativeness.
- coverage_ratio: 0.3733
- covered_grid_count: 12 / 15
- covered_grid_time_pairs: 28 / 75
- total_trip_count: 33
- missing_grid_time_count: 47
- share_sum_bad_rows: 0

Formal main subset:

- `data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv`
- Missing report: `outputs/behavior_signal_summary/changsha4x4_formal_main_behavior_subset_missing.csv`
- Subset report: `outputs/behavior_signal_summary/changsha4x4_formal_main_behavior_subset_report.txt`
- Missing rows were not fabricated. `BehaviorProvider` fallback remains responsible for missing grid-time queries.

Formal main configs:

- `configs/experiments_behavior_signal_changsha_gpu_formal_main/`
- `configs/tsc/exp_changsha_gpu_formal_main_4_dqn_behavior_state.yml`
- `configs/tsc/exp_changsha_gpu_formal_main_5_dqn_behavior_state_reward.yml`
- `configs/tsc/exp_changsha_gpu_formal_main_6_bha_ddqn_full.yml`

Stage gate after time-window decision:

- WSL GPU formal preflight allowed: Yes.
- Full GPU formal run allowed: Not yet; run formal preflight first.
- Stage 5E allowed: No.

## 15. Stage 5D-WSL-GPU-Formal-Preflight

Scope:

- Validate the six formal-main experiment configurations on WSL GPU with short runs only.
- No formal 18-run training was started.
- No algorithm, action, observation, or reward logic was changed.

Preflight setup:

- Script: `scripts/run_changsha_formal_main_preflight_wsl_gpu.sh`
- Output root: `outputs/behavior_signal_formal_main_preflight_wsl_gpu/changsha/`
- Log root: `outputs/behavior_signal_formal_main_preflight_wsl_gpu/changsha/logs/`
- Status file: `outputs/behavior_signal_summary/formal_main_preflight_wsl_gpu_status.csv`
- Network: `changsha4x4`
- Interface: `traci`
- Seed: 42
- Episodes: 1
- Steps: 300
- Test steps: 300
- Main behavior window: `2023-09-08 18:30:00`
- Main behavior subset: `data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv`

Preflight status:

| Experiment | Prefix | Status | Runtime seconds |
|---|---|---:|---:|
| FixedTime | `formal_main_preflight_wsl_gpu_1_fixedtime` | COMPLETED | 481 |
| MaxPressure | `formal_main_preflight_wsl_gpu_2_maxpressure` | COMPLETED | 457 |
| DQN | `formal_main_preflight_wsl_gpu_3_dqn` | COMPLETED | 821 |
| DQN + Behavior State | `formal_main_preflight_wsl_gpu_4_dqn_behavior_state` | COMPLETED | 817 |
| DQN + Behavior State + Reward | `formal_main_preflight_wsl_gpu_5_dqn_behavior_state_reward` | COMPLETED | 801 |
| BHA-DDQN | `formal_main_preflight_wsl_gpu_6_bha_ddqn` | COMPLETED | 788 |

Log checks:

- `only_signal_control=True` confirmed for all six groups.
- `disable_route_guidance=True` confirmed for all six groups.
- Baseline groups 1/2/3 do not load behavior data.
- Behavior groups 4/5/6 load `BehaviorData enabled=True` with the formal-main subset.
- DQN groups print `DQNDevice ... device=cuda`.
- BHA-DDQN group prints `BHADDQNDevice ... device=cuda`.
- No observation shape error was found.
- No reward shape error was found.
- No action space error was found.
- No behavior_data read error was found.
- No high-memory failure was observed.
- SUMO `tcpip::Socket::recvAndCheck @ recv: peer shutdown` appears only after step 300 during shutdown; the Python runs exited successfully and wrote final metrics, so it is treated as a normal TraCI close artifact for this preflight stage.

Stage gate after formal-main preflight:

- WSL GPU formal 18-run training allowed: Yes, from the preflight/config-connectivity perspective.
- Stage 5E allowed: No; formal 18-run training and result summary must complete first.

## 16. Stage 5D-WSL-GPU-Performance-Diagnosis

Scope:

- Diagnose why the formal-main WSL GPU preflight is too slow.
- No formal 18-run training was started.
- No action, observation, reward formula, or BHA-DDQN theory was changed.
- Existing CPU-aborted and WSL smoke/benchmark/preflight outputs were preserved.

Runtime profile:

- Script: `scripts/profile_changsha_runtime_wsl.py`
- Output: `outputs/behavior_signal_summary/changsha_wsl_runtime_profile.csv`
- Configs profiled:
  - `configs/tsc/exp_changsha_gpu_formal_main_preflight_3_dqn_signal_only.yml`
  - `configs/tsc/exp_changsha_gpu_formal_main_preflight_6_bha_ddqn_full.yml`
- Forced diagnostic horizon: 1 episode x 300 train steps, `test_steps=0`.

Profile summary:

| Experiment | Runtime seconds | world.step / SUMO share | Observation share | Reward share | Agent update share | Behavior query share |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 121.15 | 81.94% | 0.05% | 0.14% | 0.00% | N/A |
| BHA-DDQN | 117.54 | 89.40% | 0.97% | 2.12% | 0.00% | 0.36% |

Interpretation:

- The dominant bottleneck is the SUMO/TraCI-backed `world.step` path, not GPU neural-network computation.
- The 300-step diagnostic has only 30 action decisions with `action_interval=10`; it is below the DQN `learning_start`, so no model update occurs in this short profile.
- BehaviorProvider lookup is not a material bottleneck after using the formal-main subset.

Path comparison:

- Minimal ext4 copy: `/home/lee/LibSignal-master-wsl-speedtest`
- Output: `outputs/behavior_signal_summary/changsha_wsl_path_speed_comparison.csv`

| Path | Experiment | Runtime seconds | Seconds / step |
|---|---:|---:|---:|
| `/mnt/e` | DQN | 121.15 | 0.404 |
| `/mnt/e` | BHA-DDQN | 117.54 | 0.392 |
| WSL ext4 | DQN | 159.86 | 0.533 |
| WSL ext4 | BHA-DDQN | 151.58 | 0.505 |

Interpretation:

- In this controlled profile, `/mnt/e` was not slower than WSL ext4.
- Moving the project to ext4 alone is not the main solution.

Fast preflight:

- Script: `scripts/run_changsha_formal_main_preflight_wsl_gpu_fast.sh`
- Status: `outputs/behavior_signal_summary/formal_main_preflight_wsl_gpu_fast_status.csv`
- Change: fast configs set `test_steps=0` and keep training at 1 episode x 300 steps.
- CLI debug parsing was fixed so `--debug False` is honored by fast scripts.
- No algorithm, observation, reward, action, or route-guidance logic was changed.

Fast preflight status:

| Experiment | Runtime seconds |
|---|---:|
| FixedTime | 9 |
| MaxPressure | 7 |
| DQN | 144 |
| DQN + Behavior State | 105 |
| DQN + Behavior State + Reward | 129 |
| BHA-DDQN | 248 |

Interpretation:

- Removing the extra 300-step test phase gives a very large gain for FixedTime and MaxPressure.
- DQN-family runs are still dominated by TraCI/SUMO state-information collection and remain around 160-173 seconds per 300 training steps under `traci`.

libsumo check:

- Script: `scripts/test_changsha_libsumo_wsl.sh`
- Report: `outputs/behavior_signal_summary/changsha_libsumo_test_report.txt`
- Speed comparison: `outputs/behavior_signal_summary/changsha_traci_libsumo_speed_comparison.csv`

| Interface | Experiment | Runtime seconds | Seconds / step |
|---|---:|---:|---:|
| traci | DQN | 144 | 0.480 |
| libsumo | DQN | 11 | 0.0367 |

Interpretation:

- `libsumo` is usable for the Changsha DQN fast check and did not trigger the earlier phase-index failure in this test.
- `libsumo` is the only tested change that provides an order-of-magnitude speed improvement.
- Before launching full formal training, run a six-group `libsumo` formal-main preflight or formal-fast validation to confirm behavior-state and BHA-DDQN groups also pass under `libsumo`.

Stage gate after performance diagnosis:

- Do not start the original `traci` 18-run x 100-episode formal plan.
- Recommended next safe step: validate all six formal-main groups under `libsumo`.
- If `libsumo` six-group validation passes, use `libsumo` for formal training.
- If formal training must remain on `traci`, reduce scale to about 30 episodes x 3 seeds x 3600 steps, or 50 episodes only if the runtime budget allows.
- Stage 5E allowed: No; formal runs and summaries are still not complete.

## 17. Stage 5D-WSL-GPU-Libsumo-Preflight

Scope:

- Validate the six formal-main experiment configurations under WSL GPU + `libsumo`.
- No formal 18-run training was started.
- No action, observation, reward formula, BHA-DDQN structure, or route-guidance logic was changed.
- Existing CPU-aborted, GPU smoke, traci preflight, and benchmark outputs were preserved.

Preflight setup:

- Script: `scripts/run_changsha_formal_main_preflight_wsl_gpu_libsumo.sh`
- Output root: `outputs/behavior_signal_formal_main_preflight_wsl_gpu_libsumo/changsha/`
- Log root: `outputs/behavior_signal_formal_main_preflight_wsl_gpu_libsumo/changsha/logs/`
- Status file: `outputs/behavior_signal_summary/formal_main_preflight_wsl_gpu_libsumo_status.csv`
- Network: `changsha4x4`
- Interface: `libsumo`
- Seed: 42
- Episodes: 1
- Steps: 300
- Test steps: 0
- Main behavior window: `2023-09-08 18:30:00`
- Main behavior subset: `data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv`

Preflight status:

| Experiment | Prefix | Status | Runtime seconds |
|---|---|---:|---:|
| FixedTime | `formal_main_preflight_wsl_gpu_libsumo_1_fixedtime` | COMPLETED | 5 |
| MaxPressure | `formal_main_preflight_wsl_gpu_libsumo_2_maxpressure` | COMPLETED | 3 |
| DQN | `formal_main_preflight_wsl_gpu_libsumo_3_dqn` | COMPLETED | 8 |
| DQN + Behavior State | `formal_main_preflight_wsl_gpu_libsumo_4_dqn_behavior_state` | COMPLETED | 9 |
| DQN + Behavior State + Reward | `formal_main_preflight_wsl_gpu_libsumo_5_dqn_behavior_state_reward` | COMPLETED | 8 |
| BHA-DDQN | `formal_main_preflight_wsl_gpu_libsumo_6_bha_ddqn` | COMPLETED | 8 |

Log checks:

- `only_signal_control=True` confirmed for all six groups.
- `disable_route_guidance=True` confirmed for all six groups.
- Baseline groups 1/2/3 do not load behavior data.
- Behavior groups 4/5/6 load `BehaviorData enabled=True` with the formal-main subset.
- DQN groups print `DQNDevice ... device=cuda`.
- BHA-DDQN group prints `BHADDQNDevice ... device=cuda`.
- No phase-index out-of-bounds error was found.
- No observation shape error was found.
- No reward shape error was found.
- No action-space error was found.
- No high-memory failure was observed.

traci vs libsumo speed comparison:

- Output: `outputs/behavior_signal_summary/changsha_formal_main_traci_libsumo_preflight_comparison.csv`

| Experiment | traci seconds | libsumo seconds | Speedup |
|---|---:|---:|---:|
| FixedTime | 9 | 5 | 1.80x |
| MaxPressure | 7 | 3 | 2.33x |
| DQN | 144 | 8 | 18.00x |
| DQN + Behavior State | 105 | 9 | 11.67x |
| DQN + Behavior State + Reward | 129 | 8 | 16.13x |
| BHA-DDQN | 248 | 8 | 31.00x |

Formal libsumo script:

- Generated only; not executed in this stage.
- Script: `scripts/run_changsha_formal_main_wsl_gpu_libsumo.sh`
- Planned output root: `outputs/behavior_signal_formal_main_wsl_gpu_libsumo/changsha/`
- Planned status file: `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_run_status.csv`
- Planned summary root: `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo/`
- Planned scale: 6 groups x 3 seeds x 100 episodes x 3600 steps.

Stage gate after libsumo preflight:

- WSL GPU + `libsumo` formal 18-run training allowed: Yes, from the preflight/config-connectivity and speed perspective.
- Recommended formal scale: keep the planned 6 groups x 3 seeds x 100 episodes x 3600 steps, using `libsumo`.
- Stage 5E allowed: No; formal 18-run training and result summary must complete first.

## 18. Stage 5D-WSL-GPU-Libsumo-Formal-Run

Initial run status:

- Formal script: `scripts/run_changsha_formal_main_wsl_gpu_libsumo.sh`
- Output root: `outputs/behavior_signal_formal_main_wsl_gpu_libsumo/changsha/`
- Status file: `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_run_status.csv`
- Planned scale: 6 groups x 3 seeds x 100 episodes x 3600 steps.
- Seeds: 42, 43, 44.
- Interface: `libsumo`.
- Network: `changsha4x4`.
- Main behavior window: `2023-09-08 18:30:00`.
- Main behavior subset: `data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv`.

Progress snapshot after the first long-run launch:

- COMPLETED: 9
- RUNNING: 1
- PENDING: 8
- FAILED: 0
- Current running prefix: `formal_main_wsl_gpu_libsumo_4_dqn_behavior_state_seed42`
- Current observed episode: 13 / 100
- `only_signal_control=True` confirmed in the running log.
- `disable_route_guidance=True` confirmed in the running log.
- `DQNDevice ... device=cuda` confirmed in the running log.
- No phase-index, observation-shape, reward-shape, or action-space error was observed in the current log snapshot.

Stage gate:

- Stage 5E allowed: No. Formal 18-run training and summary are still in progress.
- Because the paper-facing run uses 100 episodes, convergence must be checked after completion. If the 100-episode reward/travel-time curves remain unstable, extend training rather than treating the first 100 episodes as final evidence.

## 19. Stage 5D-WSL-GPU-Libsumo-Parallel-Pending-Run

Parallel pending-run safety check:

- Current serial controller: `scripts/run_changsha_formal_main_wsl_gpu_libsumo.sh`
- Current status file: `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_run_status.csv`
- Current output root: `outputs/behavior_signal_formal_main_wsl_gpu_libsumo/changsha/`
- Current log root: `outputs/behavior_signal_formal_main_wsl_gpu_libsumo/changsha/logs/`

Risk finding:

- The running serial controller skips `COMPLETED` runs only.
- It does not skip rows already marked `RUNNING`.
- Therefore, starting an additional parallel pending runner while the serial controller is still alive can cause duplicate claiming after the current serial run finishes.
- To avoid duplicate prefixes and duplicate log writers, the parallel runner was not started in this stage.

Current snapshot before any parallel launch:

- COMPLETED: 10
- RUNNING: 1
- PENDING: 7
- FAILED: 0
- Current running prefix: `formal_main_wsl_gpu_libsumo_4_dqn_behavior_state_seed43`
- Controller PID observed in WSL: `332`
- Active `run.py` PID observed in WSL: `1368`

Parallel runner prepared for later controlled resume:

- Script: `scripts/run_changsha_formal_main_wsl_gpu_libsumo_parallel_pending.sh`
- Lock file: `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_run_status.lock`
- Default `max_parallel`: 2
- Hard cap: 3
- Claim rule: only `PENDING` rows can be atomically changed to `RUNNING`.
- Skip rule: `COMPLETED`, `RUNNING`, and `FAILED` rows are not claimed.
- Recorded fields include status, start/end time, runtime, pid, exit code, log path, and error summary.

Why multi-run parallelism is the intended acceleration path:

- Single-run runtime is dominated by SUMO/libsumo environment stepping and Python-side simulation control, so giving one run more GPU does not materially accelerate the simulator.
- Multiple independent seeds/configurations can use otherwise idle CPU/GPU capacity while preserving each run's algorithm, action, observation, reward, route, and behavior-data settings.
- Parallelism must be controlled through status-file locking to avoid duplicate formal runs.

Stage gate:

- Parallel pending runner launched: No.
- Duplicate-claiming risk: Yes, while the original serial controller is alive.
- Recommended next action: let the current serial run finish, then either stop the old serial controller before starting the locked parallel pending runner, or patch/restart the serial controller so it skips both `COMPLETED` and `RUNNING`.
- Stage 5E allowed: No. Formal 18-run training and summary are still incomplete.

## 20. Stage 5D-WSL-GPU-Libsumo-Formal-Recovery

Recovery reason:

- The formal status file contained a stale `RUNNING` row for `formal_main_wsl_gpu_libsumo_4_dqn_behavior_state_seed44`.
- WSL process inspection found no active `run.py` process and no active `run_changsha_formal_main_wsl_gpu_libsumo` controller process.
- The stale row was therefore a status-file residue, not a real running experiment.

Recovery safeguards:

- Status backup: `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_run_status.backup_before_recovery.csv`
- Recovery audit: `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_recovery_audit.csv`
- No algorithm, action, observation, reward, BHA-DDQN structure, episode count, step count, route file, or behavior-data logic was modified.
- No existing output was deleted.
- No formal summary was generated in this stage.

Recovered completed runs:

- `formal_main_wsl_gpu_libsumo_4_dqn_behavior_state_seed44` was changed from stale `RUNNING` to `COMPLETED_RECOVERED`.
- `formal_main_wsl_gpu_libsumo_5_dqn_behavior_state_reward_seed44` was confirmed complete and marked `COMPLETED_RECOVERED`.
- Both logs reached `episode:100/100`, had final-test evidence, and had logger/model outputs.

Pending recovery runs:

- `formal_main_wsl_gpu_libsumo_5_dqn_behavior_state_reward_seed42`
- `formal_main_wsl_gpu_libsumo_5_dqn_behavior_state_reward_seed43`

Recovery resume:

- Recovery runner: `scripts/run_changsha_formal_main_wsl_gpu_libsumo_parallel_pending.sh`
- Launch method: WSL bash started from Windows `Start-Process`
- `max_parallel`: 2
- Only `PENDING` rows were claimed.
- `COMPLETED` and `COMPLETED_RECOVERED` rows were skipped.

Post-launch status:

- COMPLETED: 14
- COMPLETED_RECOVERED: 2
- RUNNING: 2
- PENDING: 0
- FAILED: 0
- Running prefixes:
  - `formal_main_wsl_gpu_libsumo_5_dqn_behavior_state_reward_seed42`
  - `formal_main_wsl_gpu_libsumo_5_dqn_behavior_state_reward_seed43`

Health check:

- Duplicate prefix: none observed.
- Duplicate log path: none observed.
- `only_signal_control=True` and `disable_route_guidance=True` were confirmed in both recovery logs.
- `BehaviorData` and `BehaviorReward` were initialized in both recovery logs.
- `DQNDevice ... device=cuda` was confirmed in both recovery logs.
- No phase-index, observation-shape, reward-shape, action-space, behavior-data, or CUDA error was observed in the recovery log snapshot.

Stage gate:

- Stage 5E allowed: No. Two recovery runs are currently running and the formal 18-run summary must not be generated until all runs finish.

## 21. Stage 5D-WSL-GPU-Libsumo-Formal-Completion

Final run status:

- Status file: `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_run_status.csv`
- COMPLETED: 16
- COMPLETED_RECOVERED: 2
- RUNNING: 0
- PENDING: 0
- FAILED: 0
- All 18 Changsha WSL GPU + libsumo formal runs are complete.

Recovery-completed runs:

- `formal_main_wsl_gpu_libsumo_4_dqn_behavior_state_seed44`
- `formal_main_wsl_gpu_libsumo_5_dqn_behavior_state_reward_seed44`

Last recovery runs:

- `formal_main_wsl_gpu_libsumo_5_dqn_behavior_state_reward_seed42`
- `formal_main_wsl_gpu_libsumo_5_dqn_behavior_state_reward_seed43`

Summary generation:

- Collector command:
  `python scripts/collect_behavior_signal_results.py --mode formal --city changsha --input_dir outputs/behavior_signal_formal_main_wsl_gpu_libsumo/changsha --output_dir outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo`
- The collector was adjusted so that an explicit `--input_dir` is treated as a strict scan root. This prevents earlier smoke, small, preflight, Windows formal, and `data/output_data` artifacts from being mixed into the WSL GPU + libsumo formal summary.

Summary outputs:

- `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo/summary_by_seed.csv`
- `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo/summary_mean_std.csv`
- `outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo/summary_improvement.csv`

Summary checks after the Stage 5D formal summary repair:

- `summary_by_seed.csv`: 18 rows.
- Each of the 6 experiment groups has seeds 42, 43, and 44.
- Unknown group rows: 0.
- Smoke/small/preflight mixed rows: 0.
- `summary_mean_std.csv`: 6 rows, one per method.
- `summary_improvement.csv`: contains `vs_fixedtime`, `vs_dqn_baseline`, and `bha_vs_dqn_behavior_state_reward`.
- Empty metric cells: 0.
- `average_waiting_time` is derived from the STEP logger's per-step `total_waiting_time`.
- `number_of_stops` is derived from the STEP logger's per-step `stopped_vehicle_count`.
- FixedTime/MaxPressure final queue, delay, reward, throughput, and travel time are parsed from BRF final records.

Validation:

- `python -m py_compile scripts/collect_behavior_signal_results.py`: passed.
- `python -m unittest tests.test_bha_ddqn tests.test_behavior_reward tests.test_behavior_state_observation tests.test_behavior_interface tests.test_only_signal_control tests.test_experiment_configs tests.test_formal_experiment_freeze`: passed, 60 tests.

Stage gate:

- Stage 5E result diagnosis/refinement allowed: Yes.
- Final paper conclusion allowed directly from 100ep results: No.
- Because the formal training used 100 episodes, convergence curves must be checked before treating the results as final paper evidence. If the learning curves remain unstable, extend training.

## 20. Stage 5E Result Diagnosis

- 200ep formal summary is complete: 12 runs, no RUNNING/PENDING/FAILED in the provided status file.
- BHA-DDQN current best-metric count: 0 / 7.
- BHA-DDQN currently best metrics: none.
- DQN-family convergence status: stable_5pct_both=True.
- formal_main_subset coverage_ratio: 0.37333333333333335.
- Current conclusion: do not finalize paper claims unless convergence and ablation diagnostics are stable.
- Recommended next action: consider 300 episodes or hyperparameter checks if reward/queue remain unstable.
- Diagnostic artifacts:
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/metric_definition_check.csv
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/convergence_diagnosis.csv
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/ablation_diagnosis.csv
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/behavior_coverage_effect_check.csv
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/result_diagnosis_report.md

## 22. Stage 5D Extend 200ep Summary Diagnosis

- 200ep DRL extension summary directory: outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep
- 100ep comparison directory: outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo
- BHA-DDQN best-metric count at 200ep: 0 / 7
- BHA-DDQN best metrics: none
- Monotonic ablation metrics at 200ep: 0 / 7
- Positive 200ep-vs-100ep improvements: 21 / 28
- 200ep convergence stable by reward+queue 5% rule: True
- Recommend considering 300ep: False
- Recommend hyperparameter/tuning check: True
- Ready for formal paper-result writing without caveat: False
- Artifacts:
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/comparison_100ep_vs_200ep.csv
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/convergence_100ep_vs_200ep.csv
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/formal_200ep_result_report.md
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/figures/fig_100ep_vs_200ep_metrics.png
  - outputs/behavior_signal_summary/formal_main_wsl_gpu_libsumo_extend_200ep/figures/fig_100ep_vs_200ep_convergence.png

## Stage 5G Algorithm Screening 50ep Summary

- Status: 21/21 algorithm screening runs completed.
- Scope: DQN+BS, PPO, PPO+BS, MAPPO, MAPPO+BS, PressLight, PressLight+BS.
- CoLight and CoLight+BS were deferred because graph adjacency, torch_scatter, and behavior-state compatibility still require checks.
- PressLight and PressLight+BS are valid for control-effect screening, but current PressLight implementation remains CPU-heavy, so wall-clock runtime/GPU speedup should not be used as a fair algorithm-performance claim.
- Screening summary directory: `/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master/outputs/behavior_signal_summary/algorithm_screening_50ep`.
- Recommended 200ep candidates: DQN+BS, PPO+BS, PressLight, PressLight+BS.
- Recommended follow-up: patch PressLight device support before runtime claims; fix CoLight compatibility separately before including it.

## Stage 5H Top-Algorithm 200ep Summary Diagnosis

- Status: 12/12 top-algorithm 200ep candidate runs completed.
- Candidates: DQN+BS, PressLight, PressLight+BS, PPO/IPPO+BS.
- Current best by main metrics: PPO/IPPO+BS.
- PPO/IPPO+BS vs DQN+BS stable advantage: True.
- DQN+BS remains a strong baseline.
- PressLight+BS seed44 is an adverse outlier; all-seed results must be used for formal reporting.
- Reward is not used as a cross-algorithm main ranking metric because reward scales differ by algorithm family.
- Summary directory: outputs/behavior_signal_summary/top_algorithm_200ep.
- Next step: review top_algorithm_200ep_diagnosis_report.md before paper-result writing.

## Stage 5I PPO Base vs PPO+BS 200ep

- PPO base status file: `outputs/behavior_signal_summary/ppo_base_200ep_run_status.csv`
- Summary directory: `outputs/behavior_signal_summary/ppo_base_200ep`
- PPO+BS vs PPO base travel time wins: 3/3
- PPO+BS vs PPO base queue wins: 3/3
- PPO+BS vs PPO base delay wins: 3/3
- PPO+BS vs PPO base throughput wins: 2/3
- Reward is not used as the main cross-method ranking criterion.

## Stage 5I PPO Base vs PPO+BS 200ep

- PPO base status file: `outputs/behavior_signal_summary/ppo_base_200ep_run_status.csv`
- Summary directory: `outputs/behavior_signal_summary/ppo_base_200ep`
- PPO+BS vs PPO base travel time wins: 3/3
- PPO+BS vs PPO base queue wins: 3/3
- PPO+BS vs PPO base delay wins: 3/3
- PPO+BS vs PPO base throughput wins: 2/3
- Reward is not used as the main cross-method ranking criterion.

## Stage 5J Statistical Robustness and Paper Figure Freeze

- Final paper result directory: `outputs/behavior_signal_summary/final_paper_results`
- PPO/IPPO base 200ep has completed 3/3 seeds.
- PPO/IPPO+BS shows stable behavior-state gain over PPO/IPPO base in travel time, queue, and delay for 3/3 seeds.
- PPO/IPPO+BS is selected as the current main candidate method.
- DQN+BS is retained as a strong baseline with close performance.
- PressLight and PressLight+BS are retained as pressure-based comparisons; PressLight+BS seed44 is retained and noted as seed-sensitive.
- Reward is not used for cross-algorithm main ranking.
- Continuing to 300ep is not recommended at this point.
- The project can move into paper result writing with cautious wording.
