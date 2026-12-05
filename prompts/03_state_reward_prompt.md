# 阶段 3 提示：拼接行为状态并扩展奖励

你正在修改本地 LibSignal 仓库。前置条件：only signal control 开关已存在，behavior provider 已能按交叉口和仿真时间返回行为向量。本阶段接入状态拼接并添加奖励配置，但不新增算法。

## 目标

1. 将驾驶行为向量拼接到每个交叉口 agent 的观测状态中。
2. 添加可配置奖励函数或奖励项。
3. 支持关闭行为状态做消融。
4. 跑通一次环境 `reset()` / `step()` smoke test。

## 执行要求

1. 不改变动作空间，动作仍只能是信号相位。
2. 不调用任何路径诱导、重路由、DSTA、Logit 或 dynamic assignment。
3. 行为状态开关建议：
   - `use_behavior_state: true/false`
   - `behavior_feature_dim: 5`
   - `behavior_data_path`
   - `intersection_grid_mapping_path`
4. 状态维度必须在日志中明确输出。
5. 行为文件缺失时，普通 DQN 必须仍能运行。
6. 奖励函数应可通过配置关闭或切回原始奖励。
7. 不虚构实验结果，只报告 smoke test 是否通过。

## 建议设计

状态：

```text
state_i(t) = concat(original_signal_state_i(t), behavior_vector_i(t))
```

奖励可先保守扩展，例如在原 `scheme_a` 基础上新增可配置项，但默认保持原奖励以减少风险。行为相关奖励如果没有充分依据，可先只预留配置和接口，不强行启用。

## 验收问题

1. 行为状态维度是多少？
2. 是否能关闭行为状态做消融？
3. 缺失行为 CSV 时是否回退成功？
4. `env.reset()` 和一次 `env.step()` 是否能通过？

## 输出格式

```text
完成内容：
修改文件：
新增文件：
测试命令：
测试结果：
仍需人工确认：
下一步建议：
```
