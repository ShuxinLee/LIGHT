# 阶段 2 提示：新增驾驶行为异质性数据接口

你正在修改本地 LibSignal 仓库。上一阶段已经或应当具备 only signal control 开关。本阶段只新增驾驶行为数据读取接口，不接入 RL 状态、不改奖励、不改算法。

## 输入数据

优先使用：

`grid_time_style_distribution_wide.csv`

该文件至少包含：

```text
grid_x, grid_y, time_bin, total_trip_count,
calm_count, neutral_count, aggressive_count,
calm_share, neutral_share, aggressive_share
```

如果仓库没有交叉口到网格映射，需要新增 `intersection_grid_mapping.csv` 或生成逻辑，将每个交叉口匹配到 `grid_x, grid_y`。

## 目标

新增一个 behavior provider，使外部模块可以按 `(intersection_id, simulation_time)` 查询驾驶行为结构。

## 执行要求

1. 新模块应有类型标注。
2. 所有路径从 YAML/JSON 配置读取，不硬编码绝对路径。
3. 缺失行为文件时基础 DQN 仍可运行。
4. 缺失某交叉口或某时段数据时降级为：
   - `[1/3, 1/3, 1/3, 0, 0]`，或
   - 配置指定的全局均值。
5. 行为分类结果只作为信号控制状态输入，不得解释为路径选择概率。
6. 本阶段只提供接口和单元测试，不修改 agent 状态拼接逻辑。

## 建议输出接口

行为向量建议为 5 维：

```text
[calm_share, neutral_share, aggressive_share, total_trip_count_norm, missing_flag]
```

其中 `missing_flag=1` 表示使用了 fallback。

## 测试建议

添加小型临时 CSV 或 fixture，测试：

1. 正常读取指定 grid/time_bin；
2. 缺失 time_bin fallback；
3. 缺失 mapping fallback；
4. 缺失行为 CSV 时 provider 不让基础训练崩溃。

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
