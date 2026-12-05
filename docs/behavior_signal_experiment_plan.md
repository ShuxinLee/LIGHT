# Behavior Heterogeneity Signal-Control Experiment Plan

## 1. 实验目的

验证“仅信号控制”条件下，驾驶行为异质性状态与行为风险奖励对路网交叉口信号控制效果的影响。所有实验固定 OD、route 和路径选择，智能体只控制交叉口信号相位。

## 2. 实验组

1. `1_fixedtime_signal_only`：固定配时基线，不使用行为数据。
2. `2_maxpressure_signal_only`：MaxPressure 基线，不使用行为数据。
3. `3_dqn_signal_only`：普通 DQN，仅信号控制。
4. `4_dqn_behavior_state`：普通 DQN，接入行为状态，不接入行为奖励。
5. `5_dqn_behavior_state_reward`：普通 DQN，接入行为状态和行为奖励。
6. `6_bha_ddqn_full`：BHA-DDQN，接入行为状态和行为奖励。

## 3. 消融逻辑

`3_dqn_signal_only` 与 `4_dqn_behavior_state` 对比行为状态贡献；`4_dqn_behavior_state` 与 `5_dqn_behavior_state_reward` 对比行为感知奖励贡献；`5_dqn_behavior_state_reward` 与 `6_bha_ddqn_full` 对比 BHA-DDQN 网络结构贡献。

## 4. 运行命令

默认使用 `traci`，不使用 `libsumo`：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_behavior_signal_experiments.ps1 -Seeds 42,43,44 -Network sumo1x1 -Interface traci
```

行为数据实验运行前需要填写配置中的两个路径：

- `style_distribution_file` 指向 `grid_time_style_distribution_wide.csv`
- `intersection_mapping_file` 指向 `intersection_grid_mapping.csv`

## 5. 输出目录

LibSignal 默认输出目录为：

```text
data_with_emv/output_data/tsc/sumo_<agent>/<network>/<prefix>/
```

批处理脚本使用独立 prefix：

```text
behavior_signal_<experiment_name>_seed<seed>
```

## 6. 结果汇总

```powershell
python scripts\collect_behavior_signal_results.py
```

输出：

```text
outputs/behavior_signal_summary/summary_by_seed.csv
outputs/behavior_signal_summary/summary_mean_std.csv
```

## 7. 注意事项

- 所有实验必须保持 `only_signal_control=true` 和 `disable_route_guidance=true`。
- 不允许在训练过程中执行 route guidance、reroute、traffic assignment、DSTA、Logit 分流或 EMV preemption。
- 行为数据路径可以暂时留空；缺失行为数据时使用默认均匀分布，不应导致基础方法崩溃。
- 当前默认使用 `traci`。`libsumo` 存在 SUMO 相位索引越界问题，留待后续阶段单独修复。

