# Behavior-Signal Formal Configuration Freeze Report

## Current Stage

Stage 5C-Data: formal behavior-data path and mapping preparation. No formal
long experiment has been launched in this stage.

## Experiment Groups

1. `1_fixedtime_signal_only.yml`: FixedTime signal-control baseline.
2. `2_maxpressure_signal_only.yml`: MaxPressure signal-control baseline.
3. `3_dqn_signal_only.yml`: DQN signal-control baseline.
4. `4_dqn_behavior_state.yml`: DQN with behavior-aware state only.
5. `5_dqn_behavior_state_reward.yml`: DQN with behavior-aware state and reward.
6. `6_bha_ddqn_full.yml`: BHA-DDQN with behavior-aware state and reward.

All six groups are frozen with:

- `only_signal_control: true`
- `disable_route_guidance: true`
- `disable_emv_injection: true`
- `disable_emv_preemption: true`
- default interface: `traci`

## Formal Parameters

- seeds: `42, 43, 44`
- episodes: `100`
- steps: `3600`
- test_steps: `3600`
- network: `sumo1x1`
- thread_num: `1`

## Behavior Data Readiness

Status: **NOT READY**

`scripts/inspect_behavior_style_file.py` searched the project-related roots and
did not find `grid_time_style_distribution_wide.csv`.

Current values in behavior experiment configs:

- `style_distribution_file`: empty
- `intersection_mapping_file`: empty
- `simulation_start_time`: empty
- `time_bin_minutes`: `15`

Required user inputs:

- `style_distribution_file`: must point to the real `grid_time_style_distribution_wide.csv`
- `intersection_mapping_file`: must point to a validated `intersection_grid_mapping.csv`
- `simulation_start_time`: must match the SUMO simulation start time, for example `2024-01-01 07:00:00`

Formal training is blocked until `scripts/check_behavior_data_ready.py` reports
`Status: PASS`.

## Intersection Mapping Readiness

Status: **NOT READY**

`scripts/inspect_signal_intersections.py` read the current `sumo1x1` SUMO
network from:

`data/raw_data/cologne1/cologne1.net.xml`

Signalized intersections found: `1`

- `intersection_id`: `cluster_357187_359543`
- `tls_id`: `cluster_357187_359543`
- coordinate: `(11796.42, 13327.95)`

The generated mapping template is:

`data/behavior/intersection_grid_mapping_template.csv`

Current mapping method: `manual_required`

Current mapping status: **not a formal empirical spatial mapping**

The mapping file must contain:

- `intersection_id`
- `grid_x`
- `grid_y`

The readiness checker also verifies empty values and duplicate
`intersection_id` records.

If a user needs only a technical connectivity check on `sumo1x1`, the template
builder supports a clearly marked single-grid mapping mode. That output is
tagged `TECHNICAL_VALIDATION_ONLY_NOT_FOR_FORMAL_EMPIRICAL_RESULT` and must not
be used as a formal empirical result.

## Python Environment

Formal scripts are frozen to use:

`D:\Anconda\envs\libsignal_bha\python.exe`

Expected package versions:

- numpy `1.23.5`
- pandas `1.5.3`
- gym `0.25.0`
- torch installed in the clean `libsignal_bha` environment

## SUMO Environment

Recommended SUMO path:

`D:\SUMO\sumo-1.23.1`

Expected environment:

- `SUMO_HOME=D:\SUMO\sumo-1.23.1`
- `%SUMO_HOME%\bin` in `PATH`
- `%SUMO_HOME%\tools` in `PYTHONPATH`
- `traci` importable
- `sumolib` importable

`libsumo` is not used for formal experiments in this freeze because the known
phase-index issue is outside Stage 5C.

## Output Directories

- formal run logs: `outputs/behavior_signal_formal/`
- formal summaries: `outputs/behavior_signal_summary/formal/`
- readiness report: `outputs/behavior_signal_summary/behavior_data_check_report.txt`
- planned manifest: `outputs/behavior_signal_summary/experiment_manifest.csv`

## Summary Metrics

The collector keeps the formal metrics separate from small/smoke runs:

- `average_queue_length`
- `average_delay`
- `average_waiting_time`
- `throughput`
- `average_travel_time`
- `average_reward`
- `number_of_stops`

Formal summary files:

- `summary_by_seed.csv`
- `summary_mean_std.csv`
- `summary_improvement.csv`

## Permission To Enter Formal Long Experiments

Current status: **NOT ALLOWED**

Blocking items:

1. Provide the real `grid_time_style_distribution_wide.csv`.
2. Validate or create `intersection_grid_mapping.csv` from a real spatial mapping.
3. Fill `simulation_start_time` in behavior experiment configs.
4. Run `D:\Anconda\envs\libsignal_bha\python.exe scripts\fill_behavior_config_paths.py` with the real paths.
5. Run `D:\Anconda\envs\libsignal_bha\python.exe scripts\check_behavior_data_ready.py` and confirm `Status: PASS`.

## 5C-Data-2 Behavior Data And Network Matching Judgment

Search roots checked:

- `E:\OneDrive\博士工作`
- `E:\OneDrive\博士研究生`
- `E:\OneDrive`
- `D:\私家车数据`
- `D:\`

Search result:

- `grid_time_style_distribution_wide.csv`: not found
- `grid_time_style_distribution_long.csv`: not found
- `trip_style_for_env_model.parquet`: not found
- `features_for_style.parquet`: not found
- `style_share_summary.csv`: not found
- `driver_style_profile.csv`: found, but it is not a direct formal behavior-distribution input

Candidate files found:

- `E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_zhengzhou_driving_styles.py`
- `E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_shanghai_driving_styles.py`
- `E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_chengdu_driving_styles_v6.py`
- `E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\shanghai_style_outputs_v6\driver_style_profile.csv`
- copied reference scripts under `behavior_heterogeneity_signal_control_codex_project\references\driving_style_code\`

The three driving-style scripts are expected to produce:

- `trip_style_for_env_model.parquet`
- `grid_time_style_distribution_long.csv`
- `grid_time_style_distribution_wide.csv`
- `driver_style_profile.csv`
- `style_share_summary.csv`

But their configured source files and output folders are currently not present
on this machine:

- Zhengzhou input: `D:\私家车数据\processed\zhengzhou_to_zhengzhou_all_months.csv`
- Zhengzhou output: `D:\私家车数据\processed\zhengzhou_style_outputs_v6`
- Shanghai input: `D:\私家车数据\processed\shanghai_to_shanghai_all_months.csv`
- Shanghai output: `D:\私家车数据\processed\shanghai_style_outputs_v6`
- Chengdu input: `D:\私家车数据\processed\chengdu_to_chengdu_all_months.csv`
- Chengdu output: `D:\私家车数据\processed\chengdu_style_outputs_v6`

Recommended regeneration commands, after the corresponding raw input CSV is
restored:

```powershell
D:\Anconda\envs\libsignal_bha\python.exe "E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_zhengzhou_driving_styles.py"
D:\Anconda\envs\libsignal_bha\python.exe "E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_shanghai_driving_styles.py"
D:\Anconda\envs\libsignal_bha\python.exe "E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_chengdu_driving_styles_v6.py"
```

Formal empirical matching scheme:

- Use a SUMO `net.xml` from the same city or study area as the behavior data.
- Confirm signalized intersections have coordinates.
- Confirm the behavior file's `grid_x/grid_y` definition and coordinate system.
- Build a real `intersection_grid_mapping.csv` with `intersection_id,grid_x,grid_y`.
- Fill `style_distribution_file`, `intersection_mapping_file`, and `simulation_start_time`.

Technical validation scheme:

- Continue using `sumo1x1` / `cologne1`.
- Use it only to test pipeline connectivity.
- The current `cologne1` network is not spatially matched to Zhengzhou,
  Shanghai, or Chengdu behavior data, so it cannot support a formal empirical
  behavior-signal conclusion.
- A blank technical template was generated at
  `data/behavior/intersection_grid_mapping_technical_template.csv`.
- The template is marked
  `TECHNICAL_VALIDATION_ONLY_NOT_FOR_FORMAL_EMPIRICAL_RESULT`.

Recommendation:

- For formal experiments, use the city for which both a regenerated
  `grid_time_style_distribution_wide.csv` and a same-city SUMO network can be
  confirmed. Based on current files, no city is ready yet.
- `cologne1/sumo1x1` should remain technical validation only.
- Current permission to enter Stage 5D: **NOT ALLOWED**.

## 5C-Data-3 Behavior Distribution File Generation Status

Goal: regenerate the formal `grid_time_style_distribution_wide.csv` from the
driving-style identification pipeline.

Script path check:

| city | INPUT_CSV | input exists | OUTPUT_DIR | output exists | expected wide exists |
|---|---|---|---|---|---|
| Zhengzhou | `D:\私家车数据\processed\zhengzhou_to_zhengzhou_all_months.csv` | false | `D:\私家车数据\processed\zhengzhou_style_outputs_v6` | false | false |
| Shanghai | `D:\私家车数据\processed\shanghai_to_shanghai_all_months.csv` | false | `D:\私家车数据\processed\shanghai_style_outputs_v6` | false | false |
| Chengdu | `D:\私家车数据\processed\chengdu_to_chengdu_all_months.csv` | false | `D:\私家车数据\processed\chengdu_style_outputs_v6` | false | false |

Raw CSV candidate search:

- `D:\私家车数据` and `D:\私家车数据\processed` are not currently available.
- 90 CSV files matched broad path/name keywords under the searched OneDrive
  roots, but none matched the three expected `INPUT_CSV` files.
- The only `all_months` candidate found was
  `E:\OneDrive\博士工作\2.论文\驾驶行为异质性\数据处理\数据\changsha_to_changsha_all_months_1.csv`.
  This is not an input for the Zhengzhou, Shanghai, or Chengdu scripts and must
  not be treated as their formal behavior data.

Dry-run schema check:

- Not executed for Zhengzhou, Shanghai, or Chengdu because the expected input
  CSV files are missing.
- No driving-style identification script was launched.

Wide-file status:

- `grid_time_style_distribution_wide.csv`: not generated
- wide file path: unavailable
- `time_bin` range: unavailable
- grid count: unavailable

Recommended commands after restoring the corresponding raw trajectory CSV:

```powershell
D:\Anconda\envs\libsignal_bha\python.exe "E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_zhengzhou_driving_styles.py"
D:\Anconda\envs\libsignal_bha\python.exe "E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_shanghai_driving_styles.py"
D:\Anconda\envs\libsignal_bha\python.exe "E:\OneDrive\博士工作\2.论文\驾驶行为异质性\碳排放分析\new code\identify_chengdu_driving_styles_v6.py"
```

Current blocker:

`NOT READY: missing raw trajectory input for driving style identification.`

Current permission to enter Stage 5D: **NOT ALLOWED**.

### 5C-Changsha-Mapping Final Status

This latest section supersedes the earlier NOT READY status from RunStyle.

- behavior_grid_metadata: `data/behavior/changsha/behavior_grid_metadata.json`
- min_lon / min_lat / lat0 / grid_size_m:
  `107.825432 / 26.504062 / 28.20379085118071 / 1000`
- SUMO x/y to lon/lat conversion: `PASS`
- projection dependency in `libsignal_bha`: `pyproj==3.6.1`
- mapping file: `data/behavior/changsha/intersection_grid_mapping.csv`
- mapped signal intersections: `16 / 16`
- mapping method: `exact_behavior_grid`
- nearest_available_behavior_grid used: `false`
- max distance_to_grid_m: `0.0`
- NOT_READY note present: `false`
- TECHNICAL_VALIDATION_ONLY note present: `false`
- selected simulation_start_time: `2022-02-07 07:15:00`
- configs filled:
  `configs/experiments_behavior_signal_changsha/4_dqn_behavior_state_changsha.yml`,
  `configs/experiments_behavior_signal_changsha/5_dqn_behavior_state_reward_changsha.yml`,
  `configs/experiments_behavior_signal_changsha/6_bha_ddqn_full_changsha.yml`,
  and matching `configs/tsc/exp_changsha_*` wrappers.
- readiness command:
  `D:\Anconda\envs\libsignal_bha\python.exe scripts\check_behavior_data_ready.py --city changsha --network changsha4x4`
- readiness result: **PASS**

Current permission to enter Stage 5D: **ALLOWED**, but formal training has not
been started in this stage.

### 5C-Changsha-Mapping 长沙行为网格与 16 交叉口映射结果

Behavior grid metadata:

- metadata path: `data/behavior/changsha/behavior_grid_metadata.json`
- source script:
  `references/driving_style_code/identify_changsha_driving_styles_v6.py`
- source CSV: `G:\私家车数据\processed\changsha_to_changsha_all_months.csv`
- `grid_size_m`: `1000`
- `time_bin_min`: `15`
- `min_lon`: `107.825432`
- `min_lat`: `26.504062`
- `lat0`: `28.203790851180596`
- `meters_per_deg_lon`: `98103.21961616374`
- `meters_per_deg_lat`: `110540.0`
- generation rule:
  `grid_x = floor(((lon - min_lon) * meters_per_deg_lon) / grid_size_m)`;
  `grid_y = floor(((lat - min_lat) * meters_per_deg_lat) / grid_size_m)`.

SUMO projection:

- net.xml: `data/raw_data/changsha4x4/changsha4x4.net.xml`
- `projParameter`: `+proj=utm +zone=49 +ellps=WGS84 +datum=WGS84 +units=m +no_defs`
- `origBoundary`: `113.076271,28.225466,113.120960,28.259562`
- `convBoundary`: `-89.26,-123.90,4466.04,3965.02`
- `netOffset`: `-703690.21,-3123930.12`
- `sumolib.convertXY2LonLat` status: `PASS`
- dependency added for projection conversion in `libsignal_bha`: `pyproj==3.6.1`
- all 16 signal intersections were converted from SUMO x/y to lon/lat.

Formal intersection-grid mapping:

- mapping path: `data/behavior/changsha/intersection_grid_mapping.csv`
- mapping report:
  `outputs/behavior_signal_summary/changsha4x4_intersection_grid_mapping_report.csv`
- mapped intersections:
  `J15, J16, J17, J18, J19, J20, J21, J23, J24, J25, J28, J3, J37, J4, J6, J7`
- mapping method: `exact_behavior_grid` for all 16 intersections.
- nearest available behavior grid fallback used: `false`
- max `distance_to_grid_m`: `0.0`
- mapping notes contain `NOT_READY`: `false`
- mapping notes contain `TECHNICAL_VALIDATION_ONLY`: `false`

Simulation start time:

- candidate report:
  `outputs/behavior_signal_summary/changsha_simulation_start_time_report.txt`
- candidate CSV:
  `outputs/behavior_signal_summary/changsha_simulation_start_time_candidates.csv`
- selected `simulation_start_time`: `2022-02-07 07:15:00`
- selection rule: working-day morning peak candidate in the 07:00-09:00 range,
  with an existing formal behavior `time_bin`.

Config fill:

- updated behavior experiment configs:
  - `configs/experiments_behavior_signal_changsha/4_dqn_behavior_state_changsha.yml`
  - `configs/experiments_behavior_signal_changsha/5_dqn_behavior_state_reward_changsha.yml`
  - `configs/experiments_behavior_signal_changsha/6_bha_ddqn_full_changsha.yml`
- updated run.py wrapper configs:
  - `configs/tsc/exp_changsha_4_dqn_behavior_state.yml`
  - `configs/tsc/exp_changsha_5_dqn_behavior_state_reward.yml`
  - `configs/tsc/exp_changsha_6_bha_ddqn_full.yml`
- baseline configs 1/2/3 remain behavior-data disabled.
- all formal Changsha configs keep `only_signal_control=true`.
- all formal Changsha configs keep `disable_route_guidance=true`.

Readiness after Mapping:

- command:
  `D:\Anconda\envs\libsignal_bha\python.exe scripts\check_behavior_data_ready.py --city changsha --network changsha4x4`
- result: **PASS**
- readiness report:
  `outputs/behavior_signal_summary/behavior_data_check_report.txt`
- current permission to enter Stage 5D: **ALLOWED**, subject to the user
  explicitly starting Stage 5D in a later instruction.

## 5C-Changsha-Formal Changsha 16-Intersection Preparation Status

Changsha4x4 network:

- network directory: `data/raw_data/changsha4x4`
- net.xml: `data/raw_data/changsha4x4/changsha4x4.net.xml`
- route file: `data/raw_data/changsha4x4/changsha4x4.rou.xml`
- sumocfg: `data/raw_data/changsha4x4/changsha4x4.sumocfg`
- LibSignal sim config: `configs/sim/changsha4x4.cfg`
- junction count: `92`
- signal intersection count: `16`
- coordinate boundary: `x=[-89.26,4466.04], y=[-123.9,3965.02]`

Signal intersection IDs:

`J15, J16, J17, J18, J19, J20, J21, J23, J24, J25, J28, J3, J37, J4, J6, J7`

Changsha driving behavior data:

- preferred raw input: `G:\私家车数据\processed\changsha_to_changsha_all_months.csv`
- fallback raw input: `E:\OneDrive\博士工作\2.论文\驾驶行为异质性\数据处理\数据\changsha_to_changsha_all_months_1.csv`
- dry-run sample rows: `10000`
- dry-run status: `READY_TO_RUN_FULL_IDENTIFICATION`
- missing required fields: none
- missing optional fields: `PeakTag`

Changsha driving-style script:

- generated script: `references/driving_style_code/identify_changsha_driving_styles_v6.py`
- template source: `identify_shanghai_driving_styles.py`
- `INPUT_CSV`: `G:\私家车数据\processed\changsha_to_changsha_all_months.csv`
- `OUTPUT_DIR`: `G:\私家车数据\processed\changsha_style_outputs_v6`
- `GRID_SIZE_M`: `1000`
- `TIME_BIN_MIN`: `15`

Dependency status for full identification:

- numpy: `1.23.5`
- pandas: `1.5.3`
- gym: `0.25.0`
- torch: `2.1.1+cpu`
- available: `sklearn`, `joblib`
- missing for full identification: `duckdb`, `pyarrow`, `hdbscan`, `ivis`, `matplotlib`

The full driving-style identification script was **not run** in this stage
because it is expected to be long-running and currently has missing optional
pipeline dependencies.

Noise handling:

- intended formal behavior file:
  `data/behavior/changsha/grid_time_style_distribution_wide_formal.csv`
- status: not generated yet because
  `G:\私家车数据\processed\changsha_style_outputs_v6\grid_time_style_distribution_wide.csv`
  does not exist yet.
- formal Noise strategy after wide file exists: preserve `noise_count` and
  `noise_share`, compute `valid_style_count = calm_count + neutral_count +
  aggressive_count`, and set the modeling fields `calm_share`, `neutral_share`,
  `aggressive_share` to the renormalized three-style proportions.

Intersection-grid mapping:

- current mapping path: `data/behavior/changsha/intersection_grid_mapping.csv`
- current mapping status: template only
- current mapping method: `template_only`
- current notes: `NOT_READY_BEHAVIOR_FILE_MISSING; NOT_READY_COORDINATE_SYSTEM_UNCONFIRMED`
- coordinate system confirmed: no
- formal mapping generated: no

Changsha experiment configs:

- config directory: `configs/experiments_behavior_signal_changsha`
- run.py wrapper configs: `configs/tsc/exp_changsha_*.yml`
- all configs keep `only_signal_control=true`
- all configs keep `disable_route_guidance=true`
- all configs default to `traci`
- behavior groups point to the intended Changsha formal behavior file and
  mapping file, but `simulation_start_time` is intentionally empty.

Current readiness check:

`D:\Anconda\envs\libsignal_bha\python.exe scripts\check_behavior_data_ready.py --city changsha --network changsha4x4`

Result: **FAIL / NOT READY**

Blocking items:

1. Full Changsha driving-style identification has not been run.
2. `data/behavior/changsha/grid_time_style_distribution_wide_formal.csv` does not exist.
3. `data/behavior/changsha/intersection_grid_mapping.csv` is a NOT READY template with empty `grid_x/grid_y`.
4. Changsha behavior-grid coordinate origin and SUMO coordinate consistency are not confirmed.
5. `simulation_start_time` is still empty in behavior experiment configs.

Current permission to enter Stage 5D: **NOT ALLOWED**.

### 5C-Data-3 Update After G Drive Path Was Provided

The behavior data location was corrected to:

- raw/processed root: `G:\私家车数据`
- processed root: `G:\私家车数据\processed`

Resolved script inputs and outputs:

| city | resolved INPUT_CSV | resolved OUTPUT_DIR | wide file exists |
|---|---|---|---|
| Zhengzhou | `G:\私家车数据\processed\zhengzhou_to_zhengzhou_all_months.csv` | `G:\私家车数据\processed\zhengzhou_style_outputs_v6` | true |
| Shanghai | `G:\私家车数据\processed\shanghai_to_shanghai_all_months.csv` | `G:\私家车数据\processed\shanghai_style_outputs_v6` | true |
| Chengdu | `G:\私家车数据\processed\chengdu_to_chengdu_all_months.csv` | `G:\私家车数据\processed\chengdu_style_outputs_v6` | true |

Wide file inspection:

| city | wide file | rows | time range | grid pairs | share columns | count columns | three-style share sum close-to-1 ratio |
|---|---|---:|---|---:|---|---|---:|
| Zhengzhou | `G:\私家车数据\processed\zhengzhou_style_outputs_v6\grid_time_style_distribution_wide.csv` | 6,755,139 | `2022-02-01 06:00:00+08:00` to `2023-10-31 15:00:00+08:00` | 7,736 | true | true | 0.3682 |
| Shanghai | `G:\私家车数据\processed\shanghai_style_outputs_v6\grid_time_style_distribution_wide.csv` | 8,859,737 | `2022-02-01 06:30:00+08:00` to `2024-06-01 18:30:00+08:00` | 7,807 | true | true | 0.5817 |
| Chengdu | `G:\私家车数据\processed\chengdu_style_outputs_v6\grid_time_style_distribution_wide.csv` | 12,876,828 | `2022-02-01 06:15:00+08:00` to `2024-05-27 19:15:00+08:00` | 13,300 | true | true | 0.4971 |

Important interpretation:

- The wide files contain `calm_share`, `neutral_share`, `aggressive_share`,
  `calm_count`, `neutral_count`, `aggressive_count`, and `total_trip_count`.
- They also contain `noise_count` and `noise_share`, so
  `calm_share + neutral_share + aggressive_share` is not always close to `1`.
- Before formal experiments, the project must choose a documented policy:
  either keep the three shares as exported with Noise excluded from the RL
  features, or generate a formal three-style-only version that renormalizes
  Calm/Neutral/Aggressive after excluding Noise.

Current status after the G drive correction:

- behavior distribution files: **FOUND**
- raw trajectory inputs: **FOUND**
- same-city SUMO network and formal `intersection_grid_mapping.csv`: **NOT READY**
- current `cologne1/sumo1x1` network: still **TECHNICAL_VALIDATION_ONLY**
- current permission to enter Stage 5D: **NOT ALLOWED**

### 5C-Changsha-RunStyle 长沙驾驶风格识别运行结果

Execution environment:

- python: `D:\Anconda\envs\libsignal_bha\python.exe`
- numpy: `1.23.5`
- pandas: `1.5.3`
- gym: `0.25.0`
- torch: `2.1.1+cpu`
- newly available dependencies: `duckdb`, `pyarrow`, `hdbscan`, `ivis`, `matplotlib`

Changsha full identification:

- script: `references/driving_style_code/identify_changsha_driving_styles_v6.py`
- input CSV: `G:\私家车数据\processed\changsha_to_changsha_all_months.csv`
- output dir: `G:\私家车数据\processed\changsha_style_outputs_v6`
- log: `outputs/behavior_signal_summary/changsha_style_identification_run.log`
- exit code: `0`
- generated wide file:
  `G:\私家车数据\processed\changsha_style_outputs_v6\grid_time_style_distribution_wide.csv`
- wide rows: `7,157,757`
- wide time range: `2022-02-01 07:15:00+08:00` to
  `2024-05-27 19:15:00+08:00`
- wide grid pairs: `11,392`
- four-style share check:
  `calm_share + neutral_share + aggressive_share + noise_share = 1`
  for all rows.
- three-style share check before Noise removal:
  `calm_share + neutral_share + aggressive_share` is close to `1` for
  `0.5760` of rows because `noise_share` is present.

Implementation note:

- The first full run reached IVIS output but became computationally impractical
  during HDBSCAN metric evaluation because `silhouette_score` on 300,000 rows
  is too expensive.
- The Changsha identification script now evaluates HDBSCAN quality metrics on a
  fixed random sample of `10,000` rows (`HDBSCAN_EVAL_SAMPLE_ROWS`) while keeping
  the 300,000-row training sample, HDBSCAN fitting, full-data inference, and
  output generation unchanged.
- The run completed successfully after this performance guard.
- The log contains an ignored shutdown-time `PermissionError` from ivis trying
  to remove a temporary `annoy.index`; all required output files were generated.

Generated output files:

- `trip_style_for_env_model.parquet`
- `grid_time_style_distribution_wide.csv`
- `grid_time_style_distribution_long.csv`
- `driver_style_profile.csv`
- `style_share_summary.csv`
- `cluster_profiles.csv`

Formal behavior mix:

- script: `scripts/prepare_formal_behavior_mix.py`
- output:
  `data/behavior/changsha/grid_time_style_distribution_wide_formal.csv`
- report:
  `outputs/behavior_signal_summary/changsha_formal_behavior_mix_report.txt`
- rows: `7,157,757`
- time range: `2022-02-01 07:15:00+08:00` to
  `2024-05-27 19:15:00+08:00`
- grid pairs: `11,392`
- `valid_style_count = calm_count + neutral_count + aggressive_count`
- `valid_style_count == 0` rows: `2,859,357`
- Noise handling: preserve `noise_count` and `noise_share`; store exported
  shares as `calm_share_raw`, `neutral_share_raw`, and
  `aggressive_share_raw`; set modeling fields `calm_share`,
  `neutral_share`, and `aggressive_share` to the renormalized three-style
  shares after excluding Noise.
- formal three-style share sum: min `1.000000`, max `1.000000`,
  close-to-1 ratio `1.000000`.

Readiness after RunStyle:

- `check_behavior_data_ready.py --city changsha --network changsha4x4` result:
  **FAIL / NOT READY**
- passed: changsha4x4 has 16 traffic-light intersections.
- passed: Changsha formal behavior mix exists and three-style shares sum to 1.
- still blocking:
  1. `simulation_start_time` remains empty in the three behavior experiment
     configs.
  2. `data/behavior/changsha/intersection_grid_mapping.csv` is still a
     NOT READY template with empty `grid_x/grid_y`.
  3. The coordinate relationship between changsha4x4 SUMO coordinates and the
     behavior-grid `grid_x/grid_y` is not confirmed.

Current permission to enter Stage 5D: **NOT ALLOWED**.

### 5C-Changsha-Mapping Final Status

This latest section supersedes the earlier NOT READY status from RunStyle.

- behavior_grid_metadata: `data/behavior/changsha/behavior_grid_metadata.json`
- min_lon / min_lat / lat0 / grid_size_m:
  `107.825432 / 26.504062 / 28.20379085118071 / 1000`
- SUMO x/y to lon/lat conversion: `PASS`
- projection dependency in `libsignal_bha`: `pyproj==3.6.1`
- mapping file: `data/behavior/changsha/intersection_grid_mapping.csv`
- mapped signal intersections: `16 / 16`
- mapping method: `exact_behavior_grid`
- nearest_available_behavior_grid used: `false`
- max distance_to_grid_m: `0.0`
- NOT_READY note present: `false`
- TECHNICAL_VALIDATION_ONLY note present: `false`
- selected simulation_start_time: `2022-02-07 07:15:00`
- configs filled:
  `configs/experiments_behavior_signal_changsha/4_dqn_behavior_state_changsha.yml`,
  `configs/experiments_behavior_signal_changsha/5_dqn_behavior_state_reward_changsha.yml`,
  `configs/experiments_behavior_signal_changsha/6_bha_ddqn_full_changsha.yml`,
  and matching `configs/tsc/exp_changsha_*` wrappers.
- readiness command:
  `D:\Anconda\envs\libsignal_bha\python.exe scripts\check_behavior_data_ready.py --city changsha --network changsha4x4`
- readiness result: **PASS**

Current permission to enter Stage 5D: **ALLOWED**, but formal training has not
been started in this stage.
