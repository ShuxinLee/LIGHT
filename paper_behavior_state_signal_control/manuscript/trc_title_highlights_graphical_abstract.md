# TR-C Title, Highlights, and Graphical Abstract Draft

## English Title Options

1. Behavior-State-Aware Reinforcement Learning for Urban Traffic Signal Control under Driving Behavior Heterogeneity
2. A Behavior-State-Augmented Reinforcement Learning Framework for Urban Traffic Signal Control under Driving Behavior Heterogeneity
3. Integrating Driving Behavior Heterogeneity into Reinforcement-Learning-Based Urban Traffic Signal Control

## 中文题目建议

1. 驾驶行为异质性状态增强的城市路网强化学习信号控制方法
2. 面向城市路网信号控制的驾驶行为异质性状态增强强化学习框架
3. 融合驾驶行为异质性的城市交通信号控制强化学习方法

## Highlights

- Driving behavior heterogeneity is encoded as signal-control states.
- A signal-control-only setting keeps OD and routes fixed.
- PPO/IPPO+BS improves traffic metrics over PPO/IPPO across seeds.
- DQN, PPO/IPPO, and PressLight are benchmarked on Changsha 4x4.
- Behavior-state augmentation is evaluated for urban network control.

## Graphical Abstract 文案

图示可采用从左到右的流程：外部驾驶行为识别模块将车辆出行划分为 Calm、Neutral 和 Aggressive 三类；行为分布按网格和时间片聚合，并通过交叉口-网格映射转化为交叉口行为状态；在固定 OD 和固定 route 的仅信号控制环境中，行为状态与交通状态共同输入强化学习信号控制智能体；最后用 average travel time、queue length、delay 和 throughput 对 PPO/IPPO、DQN 与 PressLight 类方法进行 benchmark。图中应明确标注：车辆路径不由智能体修改，动作空间仅为信号相位控制。

## Cover Letter Scope Fit Paragraph

This manuscript fits the scope of Transportation Research Part C: Emerging Technologies by studying how data-driven driving behavior heterogeneity can be integrated into urban traffic signal control. Rather than proposing a route guidance or dynamic traffic assignment method, the paper develops a signal-control-only framework in which OD demand and vehicle routes remain fixed while behavior-state information is incorporated into reinforcement-learning-based controllers. Using a Changsha 4x4 urban network, the study benchmarks PPO/IPPO, DQN, and PressLight variants to examine algorithm suitability and network-level operational impacts. The results highlight the potential of behavior-state augmentation for intelligent transportation systems while also reporting limitations related to behavior-data coverage and scenario transferability.
