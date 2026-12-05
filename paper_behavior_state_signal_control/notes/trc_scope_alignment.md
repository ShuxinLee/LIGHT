# TR-C Scope Alignment

## 1. 与 Transportation Research Part C 的契合点

Transportation Research Part C: Emerging Technologies 关注新兴信息技术、智能交通系统、仿真与决策方法在交通系统中的应用。本文的核心不是提出一个单一强化学习算法，而是将外部驾驶行为识别结果转化为可进入信号控制状态空间的行为状态，并在城市路网信号控制任务中验证该信息通道的作用。该定位与 TR-C 对 emerging technologies、data-driven traffic management 和 intelligent transportation systems 的关注一致。

本文的技术主线可以概括为：驾驶行为异质性数据 → 交叉口-时间行为状态 → 仅信号控制的强化学习环境 → 多类控制算法 benchmark → 城市路网运行指标评估。该链条强调交通系统状态感知能力，而不是车辆路径诱导或交通分配。

## 2. 为什么不应写成纯算法论文

实验结果表明，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1，但 DQN+BS 与其差距很小，PressLight 类方法也提供了重要的压力控制参照。因此，论文贡献不宜表述为某个算法取得压倒性优势，而应强调行为状态增强框架的可迁移接口、benchmarking 过程和算法适配性分析。

纯算法论文通常需要突出网络结构或优化目标的理论新颖性。本文更适合 TR-C 的原因在于：行为异质性作为交通系统新型感知信息进入控制闭环，且所有方法在固定 OD、固定 route 和仅信号相位动作空间下进行比较，能够更清晰地识别行为状态输入对控制系统的影响。

## 3. 需要强调的交通系统意义

- 行为状态增强提供了一种将微观驾驶风格信息接入路网信号控制的工程化路径。
- 仅信号控制设定避免将驾驶风格误解释为路径选择概率，保持需求输入和 route 文件一致。
- 评价重点应放在 average travel time、average queue length、average delay 和 throughput 等交通运行指标上。
- PPO/IPPO+BS 相对 PPO/IPPO base 的增益支持行为状态对策略学习有帮助，但该结论仍受单一路网、3 个 seeds 和行为覆盖率限制。
- DQN+BS 与 PPO/IPPO+BS 表现接近，说明行为状态增强并不依赖单一强化学习框架。

## 4. 需要弱化的内容

- 弱化 BHA-DDQN 作为当前主方法的叙事，因为冻结结果并不支持其作为最终主线。
- 弱化 reward 的跨算法排序作用，reward 可作为训练过程参考，而非主交通绩效排名依据。
- 弱化对所有城市路网、所有需求水平或所有算法类别的泛化表述。
- 弱化行为奖励项，因为最终主线未启用 behavior reward，且前期诊断显示其稳定性不足。

## 5. 摘要、引言和结论中的 TR-C 表述建议

摘要中应突出“data-driven behavior-state interface for urban traffic signal control”。引言中应说明现有 RL 信号控制主要依赖流量、队列、压力等交通状态，而对驾驶行为结构进入控制系统的讨论不足。结论中应谨慎表述：在 Changsha 4x4 案例与当前数据覆盖条件下，行为状态增强对 PPO/IPPO 表现出稳定增益，并在 DQN 框架下也形成强基线。

## 6. 审稿人可能关注的问题

- **Benchmarking**：为什么选择 PPO/IPPO、DQN、PressLight；如何保证训练预算一致；为什么 CoLight 未进入最终主表。
- **Transferability**：单一 Changsha 4x4 路网是否足够；未来是否需要更多城市、更多需求水平和更高覆盖率行为数据。
- **Open science**：是否能提供配置、脚本、行为状态构建流程和随机种子。
- **Data availability**：驾驶行为数据是否受隐私或授权限制；是否提供处理后聚合行为分布。
- **Simulation validity**：SUMO/libsumo 设置、固定 route 设定和仅信号控制边界是否清晰。
