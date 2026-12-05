# 驾驶行为异质性状态增强的城市路网强化学习信号控制方法：面向 Transportation Research Part C 的中文初稿

## 摘要

城市交通信号控制正在从依赖固定配时和局部交通流检测的传统范式，转向融合多源数据、仿真平台和强化学习决策的新兴智能交通技术体系。[CITATION_NEEDED: transportation research part c emerging technology] 然而，现有强化学习信号控制研究多以排队、延误、压力或车道车辆数作为状态输入，对驾驶行为异质性如何进入交通控制闭环关注不足。本文提出一种驾驶行为异质性状态增强的强化学习信号控制框架，将外部驾驶风格识别结果聚合为 Calm、Neutral 和 Aggressive 三类比例及行为熵，并通过交叉口-网格映射形成随时间变化的行为状态。为避免将驾驶风格误解释为路径选择概率，本文采用仅信号控制设定：车辆 OD、route 文件和路径选择在训练前确定，训练过程中保持固定，智能体动作空间仅包含信号相位控制。基于长沙 4×4 城市路网，本文对 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS 进行统一 benchmark。结果显示，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1；相对 PPO/IPPO base，PPO/IPPO+BS 在 3 个随机种子下均降低 average travel time、average queue length 和 average delay，平均改善率分别为 1.01%、10.02% 和 1.96%，throughput 在 2/3 个种子下提高。DQN+BS 与 PPO/IPPO+BS 表现接近，说明行为状态增强并不依赖单一强化学习框架。研究结果支持将驾驶行为异质性作为城市路网信号控制的状态增强信息，但相关结论仍受单一路网、3 个随机种子和行为数据覆盖率限制，需在更多城市路网和更高覆盖率数据下进一步验证。

**关键词：** 驾驶行为异质性；交通信号控制；强化学习；PPO/IPPO；行为状态增强；城市路网；智能交通系统

## 1 引言

城市交叉口信号控制直接影响路网运行效率、排队传播、延误累积和通行能力。随着网联车辆、轨迹数据、驾驶行为识别和微观交通仿真技术的发展，交通控制系统可以获得比传统流量检测更丰富的状态信息。[CITATION_NEEDED: traffic signal control reinforcement learning review] 对 Transportation Research Part C 所关注的新兴交通技术而言，一个关键问题是：这些行为和感知数据能否以可解释、可复现的方式进入交通控制决策，而不仅仅停留在离线行为分析层面。

现有强化学习信号控制通常将交叉口控制建模为序贯决策问题，状态多由车道车辆数、队列长度、等待时间、相位和压力等交通运行变量构成。[CITATION_NEEDED: traffic signal control reinforcement learning review] 这类状态能够反映当前交通拥堵程度，但难以刻画同一流量水平下由驾驶风格差异引起的排队消散、速度波动和延误变化。驾驶行为异质性研究表明，不同驾驶风格可能影响跟驰、加减速、停车和轨迹稳定性。[CITATION_NEEDED: traffic signal control behavior heterogeneity] 因此，将驾驶行为结构作为信号控制状态的一部分，有可能提高控制器对路网运行状态的辨识能力。

本文研究的问题不是交通诱导或车辆路径重分配。与 route guidance、reroute、dynamic assignment 或 OD redistribution 不同，本文将车辆 OD、route 文件和路径选择固定在训练前，训练过程中所有智能体只能选择交叉口信号相位。这样的设定能够隔离“行为状态增强”对信号控制的影响，避免将驾驶风格比例错误解释为路径选择概率，也保证不同算法在相同交通需求下进行比较。

本文的主要贡献包括：

1. 提出驾驶行为异质性状态增强的城市路网信号控制框架，将外部驾驶风格识别结果转化为交叉口-时间行为状态，并与传统交通状态拼接。
2. 构建仅信号控制的实验流程，旁路 route guidance、reroute 和 dynamic assignment，使所有候选方法使用相同 OD 与 route 输入。
3. 在长沙 4×4 路网中对 PPO/IPPO、DQN 和 PressLight 类方法进行 benchmark，分析行为状态增强在不同算法族中的适配性。
4. 给出谨慎的实验结论：PPO/IPPO+BS 综合主指标排名第 1，DQN+BS 是接近的强基线；行为状态对 PPO/IPPO 具有稳定增益，但结论仍需更多路网和更高行为覆盖率验证。

## 2 文献综述

交通信号控制方法包括固定配时、感应控制、压力控制和强化学习控制等类型。固定配时方法结构简单，但对需求波动适应有限；压力控制通过上下游压力差选择相位，是城市信号控制中的重要基线。[CITATION_NEEDED: PressLight paper] 强化学习方法进一步将信号控制建模为从状态到相位动作的策略学习问题，常见方法包括 DQN、PPO/IPPO、MAPPO、PressLight 和 graph-based 方法。[CITATION_NEEDED: traffic signal control reinforcement learning review]

驾驶行为异质性建模通常关注驾驶风格识别、风险偏好、加减速模式和轨迹特征。[CITATION_NEEDED: traffic signal control behavior heterogeneity] 这些行为差异可能影响交通流稳定性、排队消散和延误形成。与将行为信息用于路径诱导不同，本文仅将行为结构作为交叉口控制状态，从而保持信号控制任务边界清晰。

现有研究在行为信息与交通控制融合方面仍存在两个不足。第一，行为数据与交叉口控制状态之间的时空对齐机制尚不充分；第二，行为状态输入是否能在不同强化学习算法中带来一致收益仍缺少系统 benchmark。本文围绕这两个问题展开。

## 3 方法

### 3.1 仅信号控制问题定义

考虑由多个信号控制交叉口构成的城市路网。车辆 OD、route 文件和路径选择在训练前确定，训练过程中保持不变。对交叉口 $i$，智能体在决策时刻 $t$ 根据状态选择信号相位动作 $a_i^t$。本文动作空间仅包含信号相位控制，不包含车辆重路由、路径诱导、动态交通分配或 OD 重分配。

### 3.2 驾驶行为状态构建

外部驾驶行为识别模块将车辆出行划分为 Calm、Neutral 和 Aggressive 三类。对给定网格和时间片，三类比例记为 $p_{calm}$、$p_{neutral}$ 和 $p_{aggressive}$。行为状态向量定义为：

$$
b_i^t=[p_{calm},p_{neutral},p_{aggressive},H_i^t],
$$

其中行为熵为：

$$
H_i^t=-\sum_k p_k\log(p_k+\epsilon).
$$

若某一交叉口或时间片缺少行为数据，系统使用默认均匀分布兜底，避免训练因行为数据缺失而中断。

### 3.3 行为状态增强的控制状态

设传统交通状态为 $x_i^t$，行为状态增强后的输入为：

$$
s_i^t=[x_i^t,b_i^t].
$$

当 behavior_state 关闭时，状态退化为原始交通状态 $x_i^t$，用于消融比较。本文不改变奖励定义和动作空间。

### 3.4 PPO/IPPO 与行为状态增强

PPO/IPPO 将各交叉口视为独立策略学习主体，策略网络输出离散相位动作分布，价值网络估计状态价值。[CITATION_NEEDED: PPO original paper] PPO 的 clipped objective 可写为：

$$
L^{CLIP}(\theta)=\mathbb{E}\left[\min\left(r_t(\theta)A_t,\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t\right)\right].
$$

PPO/IPPO+BS 与 PPO/IPPO 的主要区别在于状态输入中加入行为状态 $b_i^t$。二者使用相同路网、相同 route、相同动作空间和相同评价指标，因此可以用于评估行为状态输入的增益。

## 4 实验设计

实验采用长沙 4×4 城市路网，包含 16 个信号控制交叉口。正式候选算法训练采用 WSL GPU 与 libsumo 接口，训练预算为 200 episodes，每个 episode 包含 3600 个仿真步，测试步长为 3600。随机种子为 42、43 和 44。行为数据使用 formal main subset，仿真起始时间为 2023-09-08 18:30:00。

对比方法包括 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS，见三线表 1。评价指标包括 average travel time、average queue length、average delay 和 throughput。前三者越低越好，throughput 越高越好。Reward 仅用于训练过程参考，不作为跨算法交通绩效排序依据。当前最终日志未提供可一致解析的 average waiting time 和 number of stops，因此二者不纳入主结果统计。

## 5 实验结果

三线表 2 给出了最终候选方法在 3 个随机种子下的主交通指标均值和标准差。PPO/IPPO+BS 在综合主指标排名中位列第 1；DQN+BS 排名第 2，且与 PPO/IPPO+BS 的差距较小；PressLight 作为压力型基线表现稳定；PressLight+BS 受 seed44 异常影响，均值和标准差均显示更高波动。该 seed 已保留在正式统计中，以反映方法稳定性风险。

三线表 3 比较了 PPO/IPPO+BS 与 PPO/IPPO base。PPO/IPPO+BS 在 3/3 seeds 下改善 average travel time、average queue length 和 average delay，平均改善率分别为 1.01%、10.02% 和 1.96%。Throughput 在 2/3 seeds 下改善，平均改善率为 0.46%。这些结果说明，在当前路网与行为数据覆盖条件下，行为状态输入对 PPO/IPPO 具有稳定正向作用。

三线表 4 比较了 PPO/IPPO+BS 与 DQN+BS。PPO/IPPO+BS 在 throughput 上 3/3 seeds 优于 DQN+BS，在 queue 上 2/3 seeds 更优；但在 delay 上 DQN+BS 平均值更低，travel time 的平均差距也很小。因此，本文不将 PPO/IPPO+BS 表述为对所有指标均占优，而将其定位为综合主指标排序最好的候选方法，同时承认 DQN+BS 是非常接近的强基线。

图 1（后续绘制）将展示驾驶行为数据进入信号控制系统的流程。图 2（后续绘制）将展示主要算法在四个交通指标上的均值与种子稳定性。

## 6 讨论

实验结果支持一个更适合 TR-C 的解释：行为状态增强为城市信号控制提供了新的状态感知通道，并可与不同强化学习算法结合。PPO/IPPO+BS 的稳定增益表明，行为异质性信息能够在策略梯度框架中提供有用补充；DQN+BS 的接近表现则说明该信息并不依赖单一算法实现。

同时，本文存在限制。第一，正式主实验仅覆盖长沙 4×4 路网，尚不能直接外推到所有城市路网。第二，formal main subset 的行为覆盖率有限，缺失交叉口-时间组合由默认行为分布兜底，这可能削弱行为状态优势。第三，本文未将行为奖励作为最终主线，因为前期诊断显示行为奖励稳定性不足。第四，PressLight+BS 的 seed44 异常提示行为状态与压力型方法的耦合仍需进一步分析。

## 7 结论

本文提出并验证了驾驶行为异质性状态增强的城市路网强化学习信号控制框架。该框架在固定 OD 和固定 route 的仅信号控制设定下，将外部驾驶风格识别结果转化为交叉口-时间行为状态，并与交通状态共同输入信号控制智能体。Changsha 4×4 案例表明，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1，相对 PPO/IPPO base 在 travel time、queue 和 delay 上表现出 3/3 seeds 的一致改善；DQN+BS 作为强基线表现接近。总体而言，本文结果支持将驾驶行为异质性作为交通信号控制状态增强信息，但仍需要更多路网、更高行为覆盖率和更系统的 transferability 分析来进一步验证。
