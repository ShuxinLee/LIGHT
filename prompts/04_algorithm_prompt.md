# 阶段 4 提示：新增 BHA-DDQN 或扩展 DDQN

你正在修改本地 LibSignal 仓库。前置条件：only signal control 已启用，行为状态可选拼接已跑通。本阶段新增 BHA-DDQN 算法配置或在现有 DQN 基础上扩展为 DDQN。

## 目标

提供论文方法的核心算法入口：

```text
BHA-DDQN = DDQN + 行为异质性状态输入
```

普通 DDQN 与 BHA-DDQN 的唯一区别应是是否拼接行为状态，以及对应输入维度不同；动作空间、需求输入、route 文件、信号控制机制必须一致。

## 执行要求

1. 不改车辆路径。
2. 不使用驾驶行为分类结果做路径选择概率。
3. 新增配置建议：
   - `configs/tsc/bha_ddqn.yml`
   - 或 `model.name: bha_ddqn`
   - `use_behavior_state: true`
   - `only_signal_control: true`
4. 如实现 DDQN，目标值应使用 Double DQN 逻辑：

```text
a* = argmax_a Q_online(s', a)
y = r + gamma * Q_target(s', a*)
```

5. 需要保留普通 DQN/DDQN baseline，可关闭行为状态。
6. 添加短训练或最小训练循环测试，不报告未经验证的实验结论。

## 验收问题

1. BHA-DDQN 与普通 DDQN 的唯一区别是什么？
2. 动作空间是否仍只有信号相位？
3. 是否能关闭行为状态做消融？
4. 是否能复现实验命令？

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
