# 阶段 5 提示：批量实验与结果汇总

你正在修改本地 LibSignal 仓库。前置条件：only signal control、行为状态、BHA-DDQN 或 DDQN 扩展均已可运行。本阶段添加批量实验脚本和结果汇总脚本，不虚构实验结果。

## 目标

提供可复现实验命令，比较：

1. FixedTime
2. MaxPressure
3. DQN 或 DDQN
4. BHA-DDQN
5. 行为状态关闭消融

所有方法必须使用相同 OD、route 文件和仿真网络，训练过程中 route 文件保持不变。

## 执行要求

1. 新增或修改批量运行脚本，明确写出 task、agent、network、seed、输出目录。
2. 日志中记录：
   - only signal control 是否启用；
   - 行为状态是否启用；
   - 行为状态维度；
   - route 文件路径；
   - 禁用路径诱导的配置。
3. 汇总脚本只读取真实日志，不生成或补写不存在的结果。
4. 汇总指标建议包括：
   - average travel time
   - queue
   - delay
   - throughput
   - mean reward
   - seed
   - network
   - method
5. 保留原始 route/demand 文件，不复制修改为新需求。

## 验收问题

1. 是否能一条命令复现实验？
2. 是否能确认所有方法使用相同 route 文件？
3. 是否能生成汇总 CSV/XLSX？
4. 是否明确区分 BHA-DDQN 和普通 DDQN？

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
