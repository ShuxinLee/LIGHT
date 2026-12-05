# 驾驶行为异质性状态增强的城市路网强化学习信号控制方法

**English title:** Behavior-State-Aware Reinforcement Learning for Urban Traffic Signal Control under Driving Behavior Heterogeneity

## 摘要

城市交通信号控制正在从固定配时、感应控制和局部压力控制，转向融合多源数据、微观仿真和强化学习决策的新型智能交通控制体系。[CITATION_NEEDED: transportation research part c emerging technology] 然而，现有强化学习信号控制研究多以车辆数、排队、压力、延误和相位等交通状态为核心输入，对驾驶行为异质性如何进入交通控制系统的讨论仍不充分。针对这一问题，本文提出一种驾驶行为异质性状态增强的强化学习信号控制框架。该框架将外部驾驶行为识别结果聚合为 Calm、Neutral 和 Aggressive 三类比例，并引入行为熵刻画风格分布离散程度，再通过交叉口-网格映射构建交叉口时间片行为状态。为隔离行为状态输入对信号控制的影响，本文采用仅信号控制设定，车辆 OD、route 文件和路径选择在训练前确定，训练过程中保持不变，智能体动作空间仅包含信号相位控制。基于长沙 4×4 路网和 WSL GPU + libsumo 仿真平台，本文先开展算法初筛，再对 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS 进行 200 episodes 正式对比。结果表明，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1。相对 PPO/IPPO base，PPO/IPPO+BS 在 3 个随机种子下均降低 average travel time、average queue length 和 average delay，平均改善率分别为 1.01%、10.02% 和 1.96%，throughput 在 2/3 个种子下提高。DQN+BS 与 PPO/IPPO+BS 的差距较小，说明行为状态增强不依赖单一强化学习框架。研究结果支持将驾驶行为异质性作为城市路网信号控制的状态增强信息，但相关结论仍受单一路网、3 个随机种子和行为数据覆盖率限制，需在更多路网和更高覆盖率行为数据下进一步验证。

**关键词：** 驾驶行为异质性；交通信号控制；强化学习；PPO/IPPO；行为状态增强；城市路网；智能交通系统

## 1 引言

### 1.1 研究背景

城市道路交叉口是路网运行效率和拥堵传播的关键控制节点。信号配时是否能够响应交通流时空变化，直接影响车辆行程时间、交叉口排队、延误积累和通行能力。随着城市机动车规模和出行需求持续增长，传统固定配时方案在需求波动、路网不均衡和多交叉口耦合条件下往往难以保持稳定运行效果。近年来，智能交通系统逐渐引入轨迹数据、网联车辆信息、微观交通仿真和强化学习控制等 emerging technologies，为城市交通控制提供了新的状态感知和决策优化工具。[CITATION_NEEDED: transportation research part c emerging technology]

深度强化学习信号控制将信号相位选择建模为序贯决策问题，通过智能体与仿真环境交互学习从状态到动作的映射。[CITATION_NEEDED: DRL traffic signal control review] 与固定配时相比，强化学习方法能够在训练中利用排队、相位、车辆数、压力或延误等状态信息，学习对动态交通需求更敏感的控制策略。已有研究中，DQN 类方法常用于离散相位选择，PPO/IPPO 类方法能够基于策略梯度优化随机策略，PressLight 和 MaxPressure 类方法则将交通压力思想与强化学习结合，形成具有交通工程解释性的压力型控制器。[CITATION_NEEDED: PressLight] 这些方法为自适应信号控制提供了重要基础。

然而，现有研究对交通状态的刻画仍主要集中在流量和排队结果本身。对于同样的流量输入，不同驾驶风格可能导致排队消散速度、加减速波动、停车行为和跟驰稳定性发生差异。若控制器仅观察车辆数或队列长度，则可能难以区分“由温和驾驶构成的稳定排队”和“由激进行为比例较高导致的波动排队”。这种差异并不一定改变车辆路径，却可能影响交叉口运行状态和信号控制响应。

### 1.2 驾驶行为异质性对信号控制的影响

驾驶行为异质性通常体现为驾驶员在速度选择、加减速、跟驰、转向、急刹和停车等方面的差异。[CITATION_NEEDED: driving behavior heterogeneity] 在微观交通层面，行为差异会影响车辆到达模式、队列消散、饱和流率和延误形成；在路网控制层面，这些变化会进一步作用于交叉口相位需求和局部拥堵传播。随着出行轨迹、车辆运行记录和驾驶风格识别方法的发展，研究者可以将驾驶行为特征聚合到网格、时间片或交叉口层面，为信号控制提供新的状态信息。

需要强调的是，本文不将驾驶行为分类结果解释为路径选择概率，也不利用其进行 route guidance 或 dynamic assignment。驾驶行为状态在本文中只表示给定区域和时间片内驾驶风格组成，用于增强信号控制智能体对交通运行状态的感知。车辆 OD、route 和路径选择在训练过程中保持固定，所有算法面对相同需求输入。因此，本文关注的是行为异质性对信号控制状态表示的贡献，而不是交通诱导或路径重分配。

### 1.3 现有研究不足

现有研究至少存在三方面不足。第一，多数强化学习信号控制方法使用的状态主要是交通运行结果变量，对驾驶行为结构缺少显式表达。第二，行为数据与交叉口控制状态之间存在时空对齐问题，外部行为识别结果需要通过网格、时间片和交叉口映射才能进入控制系统。第三，不同强化学习算法对行为状态增强的适配性尚不清楚。若只在单一算法上验证行为状态，难以判断增益来自行为信息本身，还是来自算法结构、训练稳定性或特定超参数。

此外，交通控制论文如果只强调某个深度学习网络结构，容易弱化交通系统层面的意义。面向 Transportation Research Part C，本文更关注数据驱动行为状态如何进入智能交通控制系统，以及这种状态增强在不同算法族中的 benchmark 表现。该定位要求同时报告有效性、稳定性、适配性和局限性，而不是将结论写成某一算法无条件领先。

### 1.4 本文研究内容与贡献

本文围绕“驾驶行为异质性状态增强的强化学习信号控制框架”展开。首先，构建行为数据接口，将驾驶行为识别结果聚合为 Calm、Neutral 和 Aggressive 三类比例及行为熵。其次，建立交叉口-网格映射与时间对齐机制，使行为状态可以在仿真时刻被查询并拼接到交叉口状态中。再次，在 LibSignal/SUMO 环境中保持仅信号控制设定，旁路 route guidance、reroute、dynamic assignment、Logit/DSTA 等路径诱导逻辑。最后，通过 50 episodes 算法初筛和 200 episodes 候选算法对比，评估 PPO/IPPO、DQN 和 PressLight 类方法对行为状态增强的适配性。

本文贡献包括四点。第一，提出行为异质性状态增强接口，将外部驾驶行为识别结果转化为交通信号控制可用状态。第二，在固定 OD 和固定 route 条件下构建仅信号控制实验流程，保证所有方法使用相同交通需求输入。第三，通过多算法 benchmark 说明行为状态增强在 PPO/IPPO 上具有稳定增益，同时 DQN+BS 构成接近的强基线。第四，报告 PressLight+BS 的 seed 敏感性和行为覆盖率限制，为后续研究提供稳健性分析线索。

## 2 文献综述

### 2.1 城市交通信号控制方法

城市交通信号控制方法可大致分为固定配时、感应控制、压力控制和学习型控制。固定配时方法实现简单、工程可解释性强，但在需求波动明显或路网耦合较强时适应性有限。感应控制可以根据检测器信息调整相位，但其规则通常需要人工设计，并且难以覆盖复杂多交叉口情形。MaxPressure 类方法通过比较上下游压力差选择相位，在交通工程理论中具有重要地位，并常被用作强化学习信号控制的强基线。[CITATION_NEEDED: PressLight]

压力型方法的优势在于可解释性和稳定性，但其状态表达仍主要围绕队列与压力变量展开。当驾驶行为差异影响队列消散和车辆到达过程时，单纯压力指标可能无法完整描述局部运行风险和控制需求。因此，在保持压力型基线的同时，引入可解释的行为状态增强，对于理解新型交通数据在信号控制中的作用具有意义。

### 2.2 深度强化学习信号控制

深度强化学习为自适应信号控制提供了从状态到动作的端到端学习框架。DQN 类方法通过 Q 值估计选择离散相位，适合动作空间有限的交叉口控制任务。PPO 类方法直接优化策略分布，能够在稳定性和探索之间取得折中。[CITATION_NEEDED: PPO original paper] 多智能体扩展进一步支持多交叉口协同或独立策略学习。PressLight 则将 pressure 思想与深度强化学习结合，使学习目标与交通工程指标保持联系。[CITATION_NEEDED: PressLight]

不过，不同算法对状态维度、样本效率、探索方式和奖励尺度的敏感性不同。若行为状态只在一种算法上测试，结论可能受算法结构影响。本文因此采用算法筛选逻辑：先在 50 episodes 初筛中比较多个候选算法，再对表现较好的 DQN+BS、PressLight、PressLight+BS 和 PPO/IPPO+BS 进行 200 episodes 正式对比，并补充 PPO/IPPO base 以检验行为状态对 PPO/IPPO 的增益。

### 2.3 驾驶行为异质性建模

驾驶行为异质性研究关注驾驶员在速度控制、加减速、急转、停车、能耗和风险偏好等方面的差异。[CITATION_NEEDED: driving behavior heterogeneity] 在交通流层面，这些差异可能影响跟驰间距、排队消散、换道扰动和延误变化。将驾驶行为聚合为 Calm、Neutral 和 Aggressive 三类，是将个体行为识别结果转化为控制系统可用状态的一种简化方式。

本文采用外部驾驶行为识别结果作为输入，不在信号控制训练中重新学习驾驶风格分类。这样做可以保持任务边界清晰：行为识别模块负责从轨迹或出行数据中提取风格分布，信号控制模块负责在固定 route 下利用行为状态选择信号相位。该分工有利于后续替换不同驾驶行为识别模型，也便于在数据授权受限时只共享聚合行为分布。

### 2.4 行为信息与交通控制融合

行为信息进入交通控制系统需要解决两个核心问题。第一是空间对齐，即如何将网格级行为分布映射到具体信号交叉口。第二是时间对齐，即如何根据仿真时刻查询对应时间片的行为结构。本文通过 `grid_time_style_distribution_wide.csv` 和 `intersection_grid_mapping.csv` 建立行为状态查询接口，使每个交叉口在仿真时刻获得行为比例和行为熵。

与交通诱导不同，本文不允许智能体修改车辆路径。行为状态只是状态输入，不是 route choice 概率，也不触发 reroute。该设定对于审稿人理解本文边界非常重要：本文评估的是信号相位控制在更丰富状态感知下的表现，而不是路径诱导与信号控制联合优化。

### 2.5 小结

综上，现有交通信号控制研究已经形成丰富的规则型、压力型和强化学习方法，但驾驶行为异质性作为控制状态的系统化接入仍较少。本文的研究空白在于：如何把驾驶行为识别结果转化为交叉口时间状态，并在统一实验预算和固定需求输入下检验其对不同算法族的作用。

## 3 方法

### 3.1 问题描述与总体框架

设城市路网由一组信号控制交叉口构成。对交叉口 $i$，智能体在决策时刻 $t$ 观察局部交通状态和可选行为状态，并选择信号相位动作 $a_i^t$。本文的动作空间仅包含信号相位控制，不包含 reroute、route guidance、dynamic assignment 或 OD redistribution。车辆需求、route 文件和路径选择在训练开始前确定，训练过程中保持不变。

总体框架包括五个阶段。第一，外部驾驶行为识别脚本从轨迹或出行数据中生成网格-时间驾驶风格分布。第二，行为接口读取三类风格比例和行为熵，并通过交叉口-网格映射提供仿真时刻查询。第三，强化学习控制器将行为状态与交通状态拼接，形成增强状态。第四，在 SUMO/libsumo 中开展训练和测试。第五，通过多算法 benchmark 和 seed 稳定性分析判断行为状态增强的有效性与适配性。

### 3.2 驾驶行为状态构建

外部行为识别模块将出行划分为 Calm、Neutral 和 Aggressive 三类。对交叉口 $i$ 所映射网格在时刻 $t$ 的三类比例，分别记为 $p_{i,c}^t$、$p_{i,n}^t$ 和 $p_{i,a}^t$。行为状态向量定义为公式 (1)。行为熵用于刻画驾驶风格分布离散程度，见公式 (2)。当某一交叉口或时间片缺少行为数据时，系统使用默认均匀分布兜底，而不是中断训练或编造缺失数据。

### 3.3 行为状态增强的交叉口状态表示

传统交通状态 $x_i^t$ 包括车道车辆数、队列、相位或其他已有观测特征。行为状态增强后，智能体输入为公式 (3)。当 behavior_state 关闭时，状态退化为原始交通状态，用于消融实验。需要强调的是，行为状态增强只改变 observation，不改变 action space 和 reward 公式。

### 3.4 行为状态增强 PPO/IPPO 信号控制方法

PPO/IPPO 将每个交叉口视为独立策略学习主体。Actor 网络输出离散相位动作分布，Critic 网络估计状态价值。PPO 通过概率比和 clipped objective 限制策略更新幅度，见公式 (4) 和公式 (5)。价值损失、熵奖励和总损失分别见公式 (6)、公式 (7) 和公式 (8)。PPO/IPPO+BS 与 PPO/IPPO base 的主要差异是状态输入是否包含行为状态，训练预算、仿真环境和动作空间保持一致。

### 3.5 对比算法与算法筛选逻辑

本文不直接假定某一种强化学习算法必然最适合行为状态增强。前期算法筛选包括 DQN、PPO/IPPO、MAPPO、PressLight 等候选方法，CoLight 因图邻接和依赖兼容问题暂缓。正式主候选选择基于 50 episodes 初筛和 200 episodes 候选对比结果。最终进入主表的方法包括 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS。BHA-DDQN 在前期实验中未表现出稳定优势，因此不作为当前论文主线。

### 3.6 训练流程与评价指标

训练流程采用固定 route 的仅信号控制环境。每个训练 episode 包含 3600 个仿真步，测试同样使用 3600 步。主评价指标包括 average travel time、average queue length、average delay 和 throughput。前三个指标越低越好，throughput 越高越好。Reward 只用于观察训练过程，不作为跨算法主排名依据。改善率对 lower-is-better 指标采用公式 (9)，对 throughput 采用公式 (10)。

## 4 实验设计

### 4.1 仿真环境与长沙 4×4 路网

实验基于长沙 4×4 抽象城市路网，共包含 16 个信号控制交叉口。该路网用于检验行为状态增强在多交叉口城市路网中的可行性。正式训练采用 WSL GPU 环境与 libsumo 接口，以降低 TraCI 通信开销并提高运行效率。所有实验均保持 `only_signal_control=true` 和 `disable_route_guidance=true`。

### 4.2 行为数据处理与交叉口映射

驾驶行为分布文件来自长沙驾驶风格识别结果，并经过 Noise 排除和三类比例归一化处理。正式主实验使用 `grid_time_style_distribution_changsha4x4_formal_main_subset.csv`，仿真起始时间为 2023-09-08 18:30:00。由于 formal main subset 覆盖率有限，缺失的交叉口-时间组合由 BehaviorProvider 的默认均匀分布兜底。该限制在结果讨论中单独说明。

### 4.3 对比算法与参数设置

对比算法包括 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS。其中 PPO/IPPO 是无行为状态的策略梯度基线，PPO/IPPO+BS 是本文最终主候选方法，DQN+BS 是强 value-based 基线，PressLight 和 PressLight+BS 用于压力型控制对照。所有 DRL 方法使用 200 episodes 训练预算，随机种子为 42、43 和 44。

### 4.4 实验分组与训练设置

本文实验采用分阶段设计。第一阶段完成 only-signal-control 环境、行为状态接口和训练 smoke test。第二阶段开展 50 episodes 算法初筛，用于排除尚不稳定或依赖不满足的候选方法。第三阶段对 top algorithms 进行 200 episodes 正式训练。第四阶段补充 PPO/IPPO base 与 PPO/IPPO+BS 成对比较，以隔离行为状态对 PPO/IPPO 的作用。该流程避免直接将单一算法写成主结论，也符合 TR-C 对 benchmarking 和稳健性分析的关注。

### 4.5 评价指标

主指标包括 average travel time、average queue length、average delay 和 throughput。Reward 用于训练曲线和收敛过程讨论，但不作为跨算法主排名。当前日志中 average waiting time 和 number of stops 不具备一致可解析字段，因此未纳入主结果。表格和图注中均明确指标方向，避免把不可用指标写成实验发现。

## 5 实验结果与分析

### 5.1 算法初筛结果

50 episodes 初筛用于识别可在当前环境中稳定运行且具有进一步比较价值的候选算法。DQN+BS、PPO/IPPO、PPO/IPPO+BS、MAPPO、MAPPO+BS、PressLight 和 PressLight+BS 完成 smoke 或初筛要求；CoLight 类方法因图邻接、依赖和行为状态维度兼容问题暂缓。初筛结果的意义不在于形成最终论文结论，而在于为 200 episodes 正式候选对比提供可复现筛选路径。

### 5.2 200ep 候选算法主结果

最终候选方法的主结果见三线表 2。PPO/IPPO+BS 的 average travel time 为 353.385 ± 0.454，average queue length 为 8.983 ± 0.101，throughput 为 8828.7 ± 6.7。DQN+BS 的对应指标为 353.475 ± 0.544、9.084 ± 0.075 和 8812.7 ± 6.4。二者差距较小，说明 DQN+BS 是需要认真对待的强基线。

PressLight 的压力型控制表现稳定，其 average delay 在主表中较低，但综合排名不超过 PPO/IPPO+BS 和 DQN+BS。PressLight+BS 的 seed44 表现异常导致均值和标准差波动较大。本文保留该 seed，不进行删除或重算，因为这种不稳定性本身是行为状态与压力型方法耦合风险的一部分。

### 5.3 PPO/IPPO 与 PPO/IPPO+BS 对比

PPO/IPPO+BS 相对 PPO/IPPO base 的比较见三线表 3。PPO/IPPO+BS 在 travel time、queue 和 delay 上均实现 3/3 seeds 改善，平均改善率分别为 1.01%、10.02% 和 1.96%。Throughput 在 2/3 seeds 下改善，平均改善率为 0.46%。这些结果支持行为状态对 PPO/IPPO 的稳定增益，但不能据此声称对所有算法和所有路网均稳定有效。

### 5.4 PPO/IPPO+BS 与 DQN+BS 稳健性对比

PPO/IPPO+BS 与 DQN+BS 的比较见三线表 4。PPO/IPPO+BS 在 queue 和 throughput 上具有一定优势，但 travel time 差距极小，delay 上 DQN+BS 的均值更低。具体而言，PPO/IPPO+BS 相对 DQN+BS 在 average queue length 上平均改善 1.10%，在 throughput 上平均改善 0.18%，但在 average delay 上为 -0.34%。因此，本文将 PPO/IPPO+BS 定位为综合主指标排名最好的候选方法，同时将 DQN+BS 视为表现接近的强基线。

### 5.5 PressLight+BS seed 敏感性分析

PressLight+BS 的结果显示，行为状态输入并不自动保证所有算法族均获得稳定增益。PressLight+BS 的 average travel time 为 358.864 ± 6.287，queue 为 12.113 ± 4.868，均显示更高波动。该现象可能与压力型状态、行为状态拼接和探索策略之间的耦合有关，也提示后续研究应进一步分析行为状态在不同算法结构中的作用方式。

### 5.6 训练收敛过程分析

训练曲线显示，各 DRL 方法在 200 episodes 内总体趋于稳定。Reward 曲线仅用于观察训练过程，因为不同算法的 reward 尺度和优化机制可能不同，不适合作为跨算法主排名依据。Queue 和 travel time 曲线更直接反映交通运行指标的变化。本文在图 6 至图 10 中展示训练 reward、queue、travel time、PPO/IPPO 与 PPO/IPPO+BS 的收敛对比，以及 seed 级指标分布。若 loss、actor_loss、critic_loss 或 entropy 未在日志中记录，则在 convergence summary 中标记为 `UNAVAILABLE_IN_LOG`，不进行补造。

### 5.7 结果讨论

整体来看，行为状态增强的主要证据来自两个方面。第一，PPO/IPPO+BS 相对 PPO/IPPO base 的多指标、跨 seed 改善说明行为状态能够为策略学习提供有用信息。第二，DQN+BS 的强表现说明行为状态增强不是 PPO/IPPO 独有机制，而是可被不同强化学习框架利用的状态扩展方式。与此同时，PressLight+BS 的 seed 敏感性和 formal main subset 覆盖率不足提醒我们，行为状态并非在所有算法和所有数据条件下都能直接带来稳健收益。

因此，本文结论应采用谨慎表述：行为状态增强在当前长沙 4×4 案例和冻结实验设置下对 PPO/IPPO 具有稳定增益，并形成了 DQN+BS 这一强基线；但其跨路网泛化能力、对压力型方法的适配方式以及高覆盖行为数据下的表现仍需后续研究。

## 6 结论

### 6.1 主要结论

本文提出了驾驶行为异质性状态增强的城市路网强化学习信号控制框架。该框架将外部驾驶行为识别结果转化为 Calm、Neutral 和 Aggressive 三类比例及行为熵，并通过交叉口-网格映射形成仿真时刻可查询的行为状态。在固定 OD、固定 route 和仅信号相位动作空间下，行为状态被作为 observation 的可选增强项接入强化学习信号控制器。

长沙 4×4 案例结果表明，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1。相对 PPO/IPPO base，PPO/IPPO+BS 在 travel time、queue 和 delay 上均实现 3/3 seeds 改善。DQN+BS 与 PPO/IPPO+BS 表现接近，是强基线。PressLight+BS 的 seed 敏感性说明行为状态与压力型方法的耦合仍需进一步研究。

### 6.2 理论与方法贡献

本文的贡献不在于说明某个算法在所有方法和指标上无条件占优，而在于提出并验证一条行为异质性数据进入交通信号控制系统的状态增强路径。该路径将驾驶行为识别、时空映射、仅信号控制环境和多算法 benchmark 连接起来，为智能交通系统中行为数据的控制应用提供了可复现框架。

### 6.3 局限性

本文仍存在局限。第一，正式实验只覆盖长沙 4×4 路网，尚不能无条件推广到所有城市路网。第二，formal main subset 的行为覆盖率有限，缺失网格-时间组合由默认均匀分布兜底，可能削弱行为状态优势。第三，当前主表只纳入 travel time、queue、delay 和 throughput，average waiting time 和 number of stops 因日志不可一致解析未纳入。第四，引用仍需通过 EndNote 逐条核验。

### 6.4 未来研究方向

未来研究可从四个方向扩展。第一，在更多城市路网和更高行为覆盖率数据下检验行为状态增强的 transferability。第二，研究行为状态与压力型、图神经网络型和多智能体 actor-critic 方法的适配机制。第三，完善行为数据共享、隐私保护和 open science 说明。第四，在不改变 route 的前提下探索更细粒度行为状态，如分方向、分车道或分相位行为结构，以进一步增强交通控制系统的状态感知能力。

## 参考文献

[CITATION_NEEDED: DRL traffic signal control review]
[CITATION_NEEDED: PPO original paper]
[CITATION_NEEDED: PressLight]
[CITATION_NEEDED: driving behavior heterogeneity]
[CITATION_NEEDED: SUMO microscopic simulation]
[CITATION_NEEDED: transportation research part c emerging technology]

## 附录

附录可包括算法筛选配置、行为数据覆盖率说明、训练日志字段、三线表 LaTeX 源和 EndNote 插入清单。
